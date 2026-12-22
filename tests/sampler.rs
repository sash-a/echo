use std::sync::Arc;
use std::thread;
use std::time::Duration;

use echo::insert::{Claimed, Committed};
use echo::rate_limiter::{RateLimiter, RatioLimiter, Unconstrained};
use echo::ring_buf::RingBuffer;
use echo::sampler::{default_headroom, Fifo, Prioritised, Sampler, Uniform};
use echo::staging::PingPongStaging;
use echo::sum_tree::SumTree;

// === Claimed ===

#[test]
fn test_claimed_caps_at_chunk_write_limit_and_allowance() {
    let claimed = Claimed::new(6, 4, 8);
    assert_eq!(claimed.ring_capacity(), 8);
    assert_eq!(claimed.claimed(), 0);
    assert_eq!(claimed.write_limit(), 6);

    // Capped at chunk boundary (4).
    assert_eq!(claimed.try_claim(10, &Unconstrained, None), Some((0, 4)));
    // Capped at rate limiter allowance (1).
    let rl_one = RatioLimiter::sample_to_insert_ratio(1.0, 1, 4.0); // max_diff = 5 => max_inserts = 5
    assert_eq!(claimed.try_claim(10, &rl_one, None), Some((4, 1)));
    // Capped at write_limit - claimed (1).
    assert_eq!(claimed.try_claim(10, &Unconstrained, None), Some((5, 1)));
    // Blocked once claimed == write_limit.
    assert_eq!(claimed.try_claim(1, &Unconstrained, None), None);
    // Blocked when allowance == 0 even if space exists.
    assert!(claimed.advance_write_limit(8));
    assert!(!claimed.advance_write_limit(6));
    assert_eq!(claimed.try_claim(1, &rl_one, None), None);
    assert_eq!(claimed.try_claim(5, &Unconstrained, None), Some((6, 2)));
}

#[test]
fn test_claimed_fetch_add_write_limit() {
    let claimed = Claimed::new(4, 2, 4);
    assert_eq!(claimed.fetch_add_write_limit(2), 4);
    assert_eq!(claimed.write_limit(), 6);
}

// === Committed ===

#[test]
fn test_committed_monotonic_wrap_around() {
    let committed = Committed::new(3, 6);
    assert_eq!(committed.head(), 0);

    // Lap 0: chunk 0 completes only on the third slot.
    assert_eq!(committed.commit(0, 1), None);
    assert_eq!(committed.commit(1, 1), None);
    assert_eq!(committed.commit(2, 1), Some((0, 3)));
    assert_eq!(committed.head(), 3);

    // Lap 0: chunk 1 completes in one batch commit.
    assert_eq!(committed.commit(3, 3), Some((3, 6)));
    assert_eq!(committed.head(), 6);

    // Lap 1: chunk 0 reuses counter without reset; target is now 6.
    assert_eq!(committed.commit(6, 2), None);
    assert_eq!(committed.commit(8, 1), Some((6, 9)));
    assert_eq!(committed.head(), 9);
}

#[test]
fn test_committed_out_of_order_chunks_advance_together() {
    let committed = Arc::new(Committed::new(2, 8));
    // Chunk 1 finishes before chunk 0: head stays at 0.
    assert_eq!(committed.commit(2, 2), None);
    assert_eq!(committed.head(), 0);

    // Chunk 0 finishes: head jumps past both chunk 0 and chunk 1.
    assert_eq!(committed.commit(0, 2), Some((0, 4)));
    assert_eq!(committed.head(), 4);
}

#[test]
fn test_committed_concurrent_out_of_order_writers() {
    let committed = Arc::new(Committed::new(3, 6));
    let c0 = committed.clone();
    let c1 = committed.clone();
    let c2 = committed.clone();

    let h2 = thread::spawn(move || c2.commit(2, 1));
    let h1 = thread::spawn(move || c1.commit(1, 1));
    thread::sleep(Duration::from_millis(10));
    let h0 = thread::spawn(move || c0.commit(0, 1));

    let results = [h0.join().unwrap(), h1.join().unwrap(), h2.join().unwrap()];
    let advances: Vec<_> = results.into_iter().flatten().collect();
    assert_eq!(advances, vec![(0, 3)]);
    assert_eq!(committed.head(), 3);
}

// === Fifo ===

#[test]
fn test_fifo_ready_sample_release_and_wrap() {
    let ring = RingBuffer::new(vec![4], 6);
    let claimed = Claimed::new(6, 3, 6);
    let committed = Committed::new(3, 6);
    let fifo = Fifo::new(3);

    assert_eq!(fifo.chunk_size(), 3);
    assert_eq!(fifo.headroom(), 0);
    assert!(!Fifo::HAS_PRIORITIES);
    assert!(fifo.live_size(&claimed, &committed) < 3);
    assert_eq!(fifo.live_size(&claimed, &committed), 0);
    assert!(!fifo.release_previous(&claimed));

    committed.commit(0, 3);
    assert!(fifo.live_size(&claimed, &committed) >= 3);
    assert_eq!(fifo.live_size(&claimed, &committed), 3);

    let (v0, wake0) = fifo.sample(&ring, &claimed, &committed);
    assert!(!wake0);
    assert_eq!(v0.count, 3);
    assert_eq!(v0.arrays[0], ring.range_ptr(0, 0, 3));
    assert!(v0.keys.is_none());
    assert!(v0.probabilities.is_none());
    assert!(v0.priorities.is_none());
    assert_eq!(fifo.live_size(&claimed, &committed), 0);

    // Releasing batch 0 raises write_limit by batch_size.
    assert!(fifo.release_previous(&claimed));
    assert_eq!(claimed.write_limit(), 9);
    assert!(!fifo.release_previous(&claimed));

    committed.commit(3, 3);
    let (v1, _) = fifo.sample(&ring, &claimed, &committed);
    assert_eq!(v1.arrays[0], ring.range_ptr(0, 3, 3));
    assert!(fifo.release_previous(&claimed));

    committed.commit(6, 3);
    let (v2, _) = fifo.sample(&ring, &claimed, &committed);
    assert_eq!(v2.arrays[0], ring.range_ptr(0, 0, 3));
}

#[test]
fn test_unconstrained_is_zst_and_permissive() {
    assert_eq!(std::mem::size_of::<Unconstrained>(), 0);
    let rl = Unconstrained;
    assert_eq!(rl.insert_allowance(0), usize::MAX);
    assert!(rl.can_sample(0, 0));
    assert!(!rl.on_sample(4));
}

// === PingPongStaging ===

#[test]
fn test_ping_pong_staging_alternates_banks_and_gathers_array_major() {
    let ring = RingBuffer::new(vec![2, 3], 4);
    for slot in 0u8..4 {
        unsafe {
            std::ptr::copy_nonoverlapping([slot, slot + 10].as_ptr(), ring.slot_mut(slot as usize, 0), 2);
            std::ptr::copy_nonoverlapping(
                [slot + 100, slot + 110, slot + 120].as_ptr(),
                ring.slot_mut(slot as usize, 1),
                3,
            );
        }
    }

    let staging = PingPongStaging::new(vec![2, 3], 2);

    let first = staging.gather(&ring, &[3, 1]);
    assert_eq!(first.len(), 2);
    assert_eq!(first[0].1, 4);
    assert_eq!(first[1].1, 6);
    let f0 = unsafe { std::slice::from_raw_parts(first[0].0 as *const u8, first[0].1) };
    let f1 = unsafe { std::slice::from_raw_parts(first[1].0 as *const u8, first[1].1) };
    assert_eq!(f0, &[3, 13, 1, 11]);
    assert_eq!(f1, &[103, 113, 123, 101, 111, 121]);

    // Second gather uses the other bank, leaving the first bank intact.
    let second = staging.gather(&ring, &[0, 2]);
    assert_ne!(second[0].0, first[0].0);
    assert_ne!(second[1].0, first[1].0);
    let s0 = unsafe { std::slice::from_raw_parts(second[0].0 as *const u8, second[0].1) };
    let s1 = unsafe { std::slice::from_raw_parts(second[1].0 as *const u8, second[1].1) };
    assert_eq!(s0, &[0, 10, 2, 12]);
    assert_eq!(s1, &[100, 110, 120, 102, 112, 122]);
    assert_eq!(f0, &[3, 13, 1, 11]);

    // Third gather wraps back to the first bank.
    let third = staging.gather(&ring, &[2, 0]);
    assert_eq!(third[0].0, first[0].0);
    assert_eq!(third[1].0, first[1].0);
}

// === Uniform ===

#[test]
fn test_uniform_without_replacement_determinism_and_sort_indices() {
    let capacity = 16;
    let batch_size = 8;
    let chunk_size = 4;
    let headroom = default_headroom(chunk_size, batch_size, None).unwrap();
    let ring_cap = capacity + headroom;
    assert_eq!(headroom, 8);
    assert_eq!(default_headroom(3, 4, None), Some(6));
    assert_eq!(default_headroom(64, 32, None), Some(64));

    let ring = RingBuffer::new(vec![4], ring_cap);
    for pos in 0..capacity {
        let bytes = (pos as u32).to_le_bytes();
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ring.slot_mut(pos, 0), 4) };
    }
    let claimed = Claimed::new(capacity, chunk_size, ring_cap);
    let committed = Committed::new(chunk_size, ring_cap);
    for chunk in 0..(capacity / chunk_size) {
        committed.commit(chunk * chunk_size, chunk_size);
    }

    let u1 = Uniform::new(vec![4], batch_size, capacity, chunk_size, headroom, false, Some(42));
    let u2 = Uniform::new(vec![4], batch_size, capacity, chunk_size, headroom, false, Some(42));
    let u_sorted = Uniform::new(vec![4], batch_size, capacity, chunk_size, headroom, true, Some(42));

    let (v1, wake1) = u1.sample(&ring, &claimed, &committed);
    let (v2, _) = u2.sample(&ring, &claimed, &committed);
    assert!(wake1);
    assert!(!u1.release_previous(&claimed));
    assert_eq!(claimed.write_limit(), capacity + headroom);

    let k1 = v1.keys.as_ref().unwrap();
    let k2 = v2.keys.as_ref().unwrap();
    assert_eq!(k1, k2, "same seed must produce identical draws");
    let mut unique = k1.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), batch_size, "draws must be without replacement");
    assert_ne!(k1, &unique, "default sort_indices=false should be shuffled");

    let probs = v1.probabilities.as_ref().unwrap();
    assert_eq!(probs.len(), batch_size);
    assert!(probs.iter().all(|&p| (p - 1.0 / 16.0).abs() < 1e-12));
    assert!(v1.priorities.is_none());

    // Payload bytes must match drawn keys.
    let bytes = unsafe { std::slice::from_raw_parts(v1.arrays[0].0 as *const u8, v1.arrays[0].1) };
    let vals: Vec<u64> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()) as u64)
        .collect();
    assert_eq!(&vals, k1);

    let (vs, _) = u_sorted.sample(&ring, &claimed, &committed);
    let ks = vs.keys.as_ref().unwrap();
    let mut ks_sorted = ks.clone();
    ks_sorted.sort_unstable();
    assert_eq!(ks, &ks_sorted, "sort_indices=true must be ascending");
}

#[test]
fn test_uniform_safe_start_headroom_and_write_limit_wrap() {
    let capacity = 8;
    let batch_size = 2;
    let chunk_size = 2;
    let headroom = default_headroom(chunk_size, batch_size, None).unwrap();
    let ring_cap = capacity + headroom;
    assert_eq!(headroom, 2);
    assert_eq!(ring_cap, 10);

    let ring = RingBuffer::new(vec![4], ring_cap);
    let claimed = Claimed::new(capacity, chunk_size, ring_cap);
    let committed = Committed::new(chunk_size, ring_cap);
    let uniform = Uniform::new(vec![4], batch_size, capacity, chunk_size, headroom, true, Some(7));

    assert!(uniform.live_size(&claimed, &committed) < batch_size);
    assert_eq!(uniform.live_size(&claimed, &committed), 0);

    // Fill logical capacity [0..8).
    for pos in 0..8 {
        let bytes = (pos as u32).to_le_bytes();
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ring.slot_mut(pos % ring_cap, 0), 4) };
    }
    for chunk in 0..4 {
        committed.commit(chunk * 2, 2);
    }
    assert!(uniform.live_size(&claimed, &committed) >= batch_size);
    assert_eq!(uniform.live_size(&claimed, &committed), 8);

    // First sample advances write_limit from 8 to max(8 + 2, 8) = 10.
    let (v0, wake0) = uniform.sample(&ring, &claimed, &committed);
    assert!(wake0);
    assert_eq!(claimed.write_limit(), 10);
    assert!(v0.keys.unwrap().iter().all(|&k| k < 8));

    // Repeating sample at unchanged head does not advance write_limit again.
    let (_v0b, wake0b) = uniform.sample(&ring, &claimed, &committed);
    assert!(!wake0b);

    // Write next chunk [8..10) into headroom slots, wrapping next sample's safe_start to 2.
    for pos in 8..10 {
        let bytes = (pos as u32).to_le_bytes();
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ring.slot_mut(pos % ring_cap, 0), 4) };
    }
    committed.commit(8, 2);
    assert_eq!(uniform.live_size(&claimed, &committed), 8);

    let (v1, wake1) = uniform.sample(&ring, &claimed, &committed);
    assert!(wake1);
    assert_eq!(claimed.write_limit(), 12);
    assert_eq!(uniform.live_size(&claimed, &committed), 8);
    assert!(v1.keys.unwrap().iter().all(|&k| (2..10).contains(&k)));
}

// === SumTree ===

#[test]
fn test_sum_tree_set_total_prefix_and_zero_leaves() {
    // Non-power-of-two ring capacity exercises padding leaves.
    let mut tree = SumTree::new(5);
    assert_eq!(tree.total(), 0.0);
    assert_eq!(tree.sample_prefix(0.0), None);

    tree.set(0, 0.0);
    tree.set(1, 2.0);
    tree.set(2, 0.0);
    tree.set(3, 3.0);
    tree.set(4, 5.0);
    assert!((tree.total() - 10.0).abs() < 1e-12);

    assert_eq!(tree.sample_prefix(0.0), Some(1));
    assert_eq!(tree.sample_prefix(1.999), Some(1));
    assert_eq!(tree.sample_prefix(2.0), Some(3));
    assert_eq!(tree.sample_prefix(4.999), Some(3));
    assert_eq!(tree.sample_prefix(5.0), Some(4));
    assert_eq!(tree.sample_prefix(9.999), Some(4));

    // Zeroing all positive leaves brings total back to 0.0 and returns None.
    tree.set(1, 0.0);
    tree.set(3, 0.0);
    tree.set(4, 0.0);
    assert_eq!(tree.total(), 0.0);
    assert_eq!(tree.sample_prefix(0.0), None);
}

#[test]
fn test_sum_tree_rebuild_and_cancellation_stability() {
    let mut tree = SumTree::new(4);
    tree.set(0, 1e16);
    tree.set(1, 1.0);
    tree.set(0, 0.0);
    // Pairwise parent sums avoid subtraction drift leaving a phantom zero root.
    assert!((tree.total() - 1.0).abs() < 1e-12);
    assert_eq!(tree.sample_prefix(0.5), Some(1));

    // Explicit rebuild keeps exact total across many mutations (> rebuild_every).
    for i in 0..1200 {
        let slot = i % 4;
        tree.set(slot, ((i % 7) + 1) as f64);
    }
    let before = tree.total();
    tree.rebuild();
    assert!((tree.total() - before).abs() < 1e-12);
}

// === Prioritised ===

fn write_u32_slot(ring: &RingBuffer, slot: usize, val: u32) {
    let bytes = val.to_le_bytes();
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ring.slot_mut(slot, 0), 4) };
}

#[test]
fn test_prioritised_proportions_metadata_determinism_and_sort_indices() {
    let capacity = 8;
    let batch_size = 4;
    let chunk_size = 2;
    let headroom = default_headroom(chunk_size, batch_size, None).unwrap();
    let ring_cap = capacity + headroom;
    let ring = RingBuffer::new(vec![4], ring_cap);
    let claimed = Claimed::new(capacity, chunk_size, ring_cap);
    let committed = Committed::new(chunk_size, ring_cap);

    let alpha = 0.7;
    let prios: [f64; 8] = [1.0, 2.0, 4.0, 8.0, 1.0, 1.0, 1.0, 1.0];
    let p = Prioritised::new(vec![4], batch_size, capacity, chunk_size, headroom, alpha, false, Some(42));
    assert!(Prioritised::HAS_PRIORITIES);
    assert!(Fifo::new(batch_size)
        .update_priorities(vec![0], vec![1.0])
        .is_err());

    for (pos, &pr) in prios.iter().enumerate() {
        write_u32_slot(&ring, pos % ring_cap, pos as u32);
        p.write_initial_priority(pos % ring_cap, Some(pr));
    }
    for chunk in 0..(capacity / chunk_size) {
        committed.commit(chunk * chunk_size, chunk_size);
    }

    let weights: Vec<f64> = prios.iter().map(|&x| x.powf(alpha)).collect();
    let total_w: f64 = weights.iter().sum();

    let (view, wake) = p.sample(&ring, &claimed, &committed);
    assert!(wake);
    assert_eq!(view.count, batch_size);
    let keys = view.keys.as_ref().unwrap();
    let probs = view.probabilities.as_ref().unwrap();
    let raw_p = view.priorities.as_ref().unwrap();

    // Without-replacement uniqueness + order-independent base probabilities.
    let mut unique = keys.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), batch_size);
    for i in 0..batch_size {
        let k = keys[i] as usize;
        assert!((probs[i] - weights[k] / total_w).abs() < 1e-12);
        assert!((raw_p[i] - prios[k]).abs() < 1e-12);
    }

    // Payload bytes must match drawn keys.
    let bytes = unsafe { std::slice::from_raw_parts(view.arrays[0].0 as *const u8, view.arrays[0].1) };
    let vals: Vec<u64> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()) as u64)
        .collect();
    assert_eq!(&vals, keys);

    // Determinism with same seed + sort_indices ascending order.
    let p_same = Prioritised::new(vec![4], batch_size, capacity, chunk_size, headroom, alpha, false, Some(42));
    let p_sort = Prioritised::new(vec![4], batch_size, capacity, chunk_size, headroom, alpha, true, Some(42));
    for (pos, &pr) in prios.iter().enumerate() {
        p_same.write_initial_priority(pos % ring_cap, Some(pr));
        p_sort.write_initial_priority(pos % ring_cap, Some(pr));
    }
    let (v_same, _) = p_same.sample(&ring, &claimed, &committed);
    assert_eq!(v_same.keys.as_ref().unwrap(), keys);
    let (v_sort, _) = p_sort.sample(&ring, &claimed, &committed);
    let ks = v_sort.keys.as_ref().unwrap();
    let mut ks_sorted = ks.clone();
    ks_sorted.sort_unstable();
    assert_eq!(ks, &ks_sorted);
}

#[test]
fn test_prioritised_alpha_zero_excludes_zero_priority_and_handles_fallback() {
    let capacity = 8;
    let batch_size = 4;
    let chunk_size = 2;
    let headroom = 4;
    let ring_cap = capacity + headroom;
    let ring = RingBuffer::new(vec![4], ring_cap);
    let claimed = Claimed::new(capacity, chunk_size, ring_cap);
    let committed = Committed::new(chunk_size, ring_cap);

    // 4 positive slots (0..4) and 4 zero-weight slots (4..8) with alpha = 0.0.
    let p = Prioritised::new(vec![4], batch_size, capacity, chunk_size, headroom, 0.0, false, Some(9));
    for pos in 0..capacity {
        write_u32_slot(&ring, pos % ring_cap, pos as u32);
        let pr = if pos < 4 { 1.0 + pos as f64 } else { 0.0 };
        p.write_initial_priority(pos % ring_cap, Some(pr));
    }
    for chunk in 0..(capacity / chunk_size) {
        committed.commit(chunk * chunk_size, chunk_size);
    }

    // With alpha = 0.0, 0.0 priority MUST still map to weight 0.0 (never 0.0^0.0 = 1.0).
    for _ in 0..20 {
        let (v, _) = p.sample(&ring, &claimed, &committed);
        let keys = v.keys.unwrap();
        let probs = v.probabilities.unwrap();
        assert!(keys.iter().all(|&k| k < 4), "zero-priority items must be excluded");
        assert!(probs.iter().all(|&prob| (prob - 0.25).abs() < 1e-12));
    }

    // Drop to only 2 positive slots: remaining 2 come uniformly from unselected zero slots.
    p.update_priorities(vec![0, 1], vec![0.0, 0.0]).unwrap();
    let (mixed, _) = p.sample(&ring, &claimed, &committed);
    let keys = mixed.keys.unwrap();
    let probs = mixed.probabilities.unwrap();
    let mut unique = keys.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), batch_size);
    assert!(keys.contains(&2) && keys.contains(&3));
    for i in 0..batch_size {
        if keys[i] == 2 || keys[i] == 3 {
            assert!((probs[i] - 0.5).abs() < 1e-12);
        } else {
            assert_eq!(probs[i], 0.0);
        }
    }

    // All-zero fallback: uniform without replacement with prob = 1.0 / live.
    p.update_priorities(vec![2, 3], vec![0.0, 0.0]).unwrap();
    let (all_zero, _) = p.sample(&ring, &claimed, &committed);
    let zkeys = all_zero.keys.unwrap();
    let zprobs = all_zero.probabilities.unwrap();
    let mut zuniq = zkeys.clone();
    zuniq.sort_unstable();
    zuniq.dedup();
    assert_eq!(zuniq.len(), batch_size);
    assert!(zprobs.iter().all(|&prob| (prob - 1.0 / 8.0).abs() < 1e-12));
}

#[test]
fn test_prioritised_update_drained_before_new_default_and_ignores_stale_keys() {
    let capacity = 8;
    let batch_size = 2;
    let chunk_size = 2;
    let headroom = 2;
    let ring_cap = capacity + headroom;
    let ring = RingBuffer::new(vec![4], ring_cap);
    let claimed = Claimed::new(capacity, chunk_size, ring_cap);
    let committed = Committed::new(chunk_size, ring_cap);

    let p = Prioritised::new(vec![4], batch_size, capacity, chunk_size, headroom, 1.0, true, Some(5));

    // Batch 0..8: omitted priorities default to initial max_priority = 1.0.
    for pos in 0..8 {
        write_u32_slot(&ring, pos % ring_cap, pos as u32);
        p.write_initial_priority(pos % ring_cap, None);
    }
    for chunk in 0..4 {
        committed.commit(chunk * 2, 2);
    }
    let (v0, _) = p.sample(&ring, &claimed, &committed);
    assert!(v0.priorities.unwrap().iter().all(|&x| (x - 1.0).abs() < 1e-12));

    // Queue updates before committing 8..10 so they inherit 9.0, not 1.0.
    // Evicted keys 0 and 1 must be silently ignored (not raise max_priority to 99.0).
    p.update_priorities(vec![0, 1, 2], vec![99.0, 99.0, 9.0]).unwrap();
    for pos in 8..10 {
        write_u32_slot(&ring, pos % ring_cap, pos as u32);
        p.write_initial_priority(pos % ring_cap, None);
    }
    committed.commit(8, 2);

    // Trigger sync and sample until keys 2, 8, and 9 are all observed.
    let mut seen_high = std::collections::HashSet::new();
    for _ in 0..30 {
        let (v1, _) = p.sample(&ring, &claimed, &committed);
        let keys = v1.keys.unwrap();
        let prios = v1.priorities.unwrap();
        assert!(keys.iter().all(|&k| (2..10).contains(&k)));
        for (&k, &pr) in keys.iter().zip(prios.iter()) {
            if k == 2 || k == 8 || k == 9 {
                assert!((pr - 9.0).abs() < 1e-12, "key {k} got priority {pr}, expected 9.0");
                seen_high.insert(k);
            } else {
                assert!((pr - 1.0).abs() < 1e-12, "key {k} got priority {pr}, expected 1.0");
            }
        }
        if seen_high.len() == 3 {
            break;
        }
    }
    assert_eq!(seen_high.len(), 3, "expected to observe keys 2, 8, and 9");

    // Invalid update_priorities calls are rejected cleanly.
    assert!(p.update_priorities(vec![2], vec![1.0, 2.0]).is_err());
    assert!(p.update_priorities(vec![2], vec![-0.1]).is_err());
    assert!(p.update_priorities(vec![2], vec![f64::NAN]).is_err());
    assert!(p.update_priorities(vec![2], vec![f64::INFINITY]).is_err());
}

#[test]
fn test_prioritised_extreme_priorities_clamp_and_stay_finite() {
    let capacity = 4;
    let batch_size = 2;
    let chunk_size = 2;
    let headroom = 2;
    let ring_cap = capacity + headroom;
    let ring = RingBuffer::new(vec![4], ring_cap);
    let claimed = Claimed::new(capacity, chunk_size, ring_cap);
    let committed = Committed::new(chunk_size, ring_cap);

    let p = Prioritised::new(vec![4], batch_size, capacity, chunk_size, headroom, 1.0, false, Some(1));
    let prios = [1e308, 1e308, 1.0, 1.0];
    for (pos, &pr) in prios.iter().enumerate() {
        write_u32_slot(&ring, pos % ring_cap, pos as u32);
        p.write_initial_priority(pos % ring_cap, Some(pr));
    }
    committed.commit(0, 2);
    committed.commit(2, 2);

    let (view, _) = p.sample(&ring, &claimed, &committed);
    let keys = view.keys.unwrap();
    let probs = view.probabilities.unwrap();
    assert!(keys.contains(&0) && keys.contains(&1));
    assert!(probs.iter().all(|&prob| prob.is_finite() && (prob - 0.5).abs() < 1e-12));
}
