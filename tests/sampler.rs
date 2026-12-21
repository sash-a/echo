use std::sync::Arc;
use std::thread;
use std::time::Duration;

use echo::rate_limiter::{RateLimiter, Unconstrained};
use echo::ring_buf::RingBuffer;
use echo::sampler::{default_uniform_headroom, Fifo, Sampler, Uniform};
use echo::staging::PingPongStaging;
use echo::store::{Claimed, Committed};

// === Claimed ===

#[test]
fn test_claimed_caps_at_chunk_write_limit_and_allowance() {
    let claimed = Claimed::new(6, 4, 8);
    assert_eq!(claimed.chunk_size(), 4);
    assert_eq!(claimed.ring_capacity(), 8);
    assert_eq!(claimed.claimed(), 0);
    assert_eq!(claimed.write_limit(), 6);

    // Capped at chunk boundary (4).
    assert_eq!(claimed.try_claim(10, usize::MAX, None), Some((0, 4)));
    // Capped at allowance (1).
    assert_eq!(claimed.try_claim(10, 1, None), Some((4, 1)));
    // Capped at write_limit - claimed (1).
    assert_eq!(claimed.try_claim(10, usize::MAX, None), Some((5, 1)));
    // Blocked once claimed == write_limit.
    assert_eq!(claimed.try_claim(1, usize::MAX, None), None);
    // Blocked when allowance == 0 even if space exists.
    assert!(claimed.advance_write_limit(8));
    assert!(!claimed.advance_write_limit(6));
    assert_eq!(claimed.try_claim(1, 0, None), None);
    assert_eq!(claimed.try_claim(5, usize::MAX, None), Some((6, 2)));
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
    assert!(!fifo.has_priorities());
    assert!(!fifo.is_ready(&claimed, &committed));
    assert_eq!(fifo.live_size(&claimed, &committed), 0);
    assert!(!fifo.release_previous(&claimed));

    committed.commit(0, 3);
    assert!(fifo.is_ready(&claimed, &committed));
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
    let headroom = default_uniform_headroom(chunk_size, batch_size);
    let ring_cap = capacity + headroom;
    assert_eq!(headroom, 8);
    assert_eq!(default_uniform_headroom(3, 4), 6);
    assert_eq!(default_uniform_headroom(64, 32), 64);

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
    let headroom = default_uniform_headroom(chunk_size, batch_size);
    let ring_cap = capacity + headroom;
    assert_eq!(headroom, 2);
    assert_eq!(ring_cap, 10);

    let ring = RingBuffer::new(vec![4], ring_cap);
    let claimed = Claimed::new(capacity, chunk_size, ring_cap);
    let committed = Committed::new(chunk_size, ring_cap);
    let uniform = Uniform::new(vec![4], batch_size, capacity, chunk_size, headroom, true, Some(7));

    assert!(!uniform.is_ready(&claimed, &committed));
    assert_eq!(uniform.live_size(&claimed, &committed), 0);

    // Fill logical capacity [0..8).
    for pos in 0..8 {
        let bytes = (pos as u32).to_le_bytes();
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ring.slot_mut(pos % ring_cap, 0), 4) };
    }
    for chunk in 0..4 {
        committed.commit(chunk * 2, 2);
    }
    assert!(uniform.is_ready(&claimed, &committed));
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
