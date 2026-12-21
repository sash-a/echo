use std::sync::Arc;
use std::thread;
use std::time::Duration;

use echo::rate_limiter::{RateLimiter, Unconstrained};
use echo::ring_buf::RingBuffer;
use echo::sampler::{Fifo, Sampler};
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
