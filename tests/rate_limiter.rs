use std::sync::Arc;
use std::thread;
use std::time::Duration;

use echo::array_spec::ArraySpec;
use echo::rate_limiter::{RateLimiter, RatioLimiter};
use echo::sampler::{default_headroom_for_ratio, default_uniform_headroom, Fifo, Uniform};
use echo::store::Store;

fn make_uniform_store<L: RateLimiter>(
    capacity: usize,
    batch_size: usize,
    chunk_size: usize,
    rate_limiter: L,
) -> Store<Uniform, L> {
    let headroom = default_uniform_headroom(chunk_size, batch_size);
    let specs = vec![ArraySpec::new(vec![4], 1)];
    let sampler = Uniform::new(
        vec![4],
        batch_size,
        capacity,
        chunk_size,
        headroom,
        true,
        Some(42),
    );
    Store::new(specs, batch_size, capacity, sampler, rate_limiter, None)
}

#[tokio::test(flavor = "multi_thread")]
async fn test_min_size_gates_sampling_and_never_blocks_inserts() {
    let rl = RatioLimiter::min_size(8);
    assert_eq!(rl.insert_allowance(0), usize::MAX);
    assert_eq!(rl.insert_allowance(1_000_000), usize::MAX);
    assert!(!rl.can_sample(7, 7));
    assert!(rl.can_sample(8, 8));
    assert!(!rl.on_sample(4));

    let store = make_uniform_store(16, 4, 4, rl);
    for i in 0u32..4 {
        store.insert(&[&i.to_le_bytes()[..]], None, None).await;
    }
    assert!(store.try_sample().is_none());

    for i in 4u32..8 {
        store.insert(&[&i.to_le_bytes()[..]], None, None).await;
    }
    let view = store.try_sample().expect("min_size reached");
    assert_eq!(view.count, 4);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_min_size_wakes_blocked_consumer_when_threshold_crossed() {
    let store = Arc::new(make_uniform_store(16, 4, 4, RatioLimiter::min_size(8)));
    for i in 0u32..4 {
        store.insert(&[&i.to_le_bytes()[..]], None, None).await;
    }

    let s = store.clone();
    let consumer = thread::spawn(move || s.sample());
    thread::sleep(Duration::from_millis(30));
    assert!(!consumer.is_finished());

    for i in 4u32..8 {
        store.insert(&[&i.to_le_bytes()[..]], None, None).await;
    }
    let view = consumer.join().unwrap().expect("consumer should wake");
    assert_eq!(view.count, 4);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_min_size_on_fifo_and_shutdown_unblocks() {
    let specs = vec![ArraySpec::new(vec![4], 1)];
    let store = Arc::new(Store::new(
        specs,
        4,
        12,
        Fifo::new(4),
        RatioLimiter::min_size(8),
        None,
    ));

    for i in 0u32..4 {
        store.insert(&[&i.to_le_bytes()[..]], None, None).await;
    }
    assert!(store.try_sample().is_none());

    let s = store.clone();
    let consumer = thread::spawn(move || s.sample());
    thread::sleep(Duration::from_millis(30));
    assert!(!consumer.is_finished());

    store.shutdown();
    assert!(consumer.join().unwrap().is_none());
}

#[test]
fn test_sample_to_insert_ratio_bounds_and_fp_rounding() {
    // center = 0.0, error_buffer = 0.3 => max_diff = 0.3.
    // In IEEE-754, 3.0 * 0.1 > 0.3, so max_inserts must step back to 2.
    let rl = RatioLimiter::sample_to_insert_ratio(0.1, 0, 0.3);
    assert_eq!(rl.insert_allowance(0), 2);
    assert_eq!(rl.insert_allowance(2), 0);
    assert_eq!(rl.insert_allowance(5), 0);

    // center = 10 * 0.1 = 1.0, error_buffer = 0.3 => min_diff = 0.7, max_diff = 1.3.
    let rl2 = RatioLimiter::sample_to_insert_ratio(0.1, 10, 0.3);
    assert!(!rl2.can_sample(10, 6));
    assert!(rl2.can_sample(10, 7));

    let allow0 = rl2.insert_allowance(0);
    assert!((allow0 as f64) * 0.1 <= 1.0 + 0.3);

    // Sampling 1 item allows more inserts and raises the can_sample threshold.
    assert!(rl2.on_sample(1));
    let allow1 = rl2.insert_allowance(allow0);
    assert!(allow1 > 0);
    assert!(((allow0 + allow1) as f64) * 0.1 - 1.0 <= 1.0 + 0.3);
    assert!(!rl2.can_sample(10, 16));
    assert!(rl2.can_sample(10, 17));
}

#[tokio::test(flavor = "multi_thread")]
async fn test_sample_to_insert_ratio_blocks_producers_and_consumer_bidirectionally() {
    // spi = 1.0, min_size = 8, error_buffer = 4.0 => min_diff = 4.0, max_diff = 12.0.
    let rl = RatioLimiter::sample_to_insert_ratio(1.0, 8, 4.0);
    let store = Arc::new(make_uniform_store(24, 4, 4, rl));

    // Actors can insert up to max_diff = 12 before being blocked (well below capacity 24).
    for i in 0u32..12 {
        store.insert(&[&i.to_le_bytes()[..]], None, None).await;
    }

    let s = store.clone();
    let producer = tokio::spawn(async move {
        s.insert(&[&12u32.to_le_bytes()[..]], None, None).await;
    });
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(!producer.is_finished(), "producer should block at max_diff");

    // First sample draws 4: samples=4, max_inserts=16 => producer unblocks.
    assert!(store.sample().is_some());
    producer.await.unwrap();

    // Second sample draws 4: diff = 13 - 4 = 9 >= 4 (allowed).
    assert!(store.sample().is_some());
    // Third sample draws 4: diff = 13 - 8 = 5 >= 4 (allowed), then diff drops to 1 < 4.
    assert!(store.sample().is_some());

    let s = store.clone();
    let consumer = thread::spawn(move || s.sample());
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(!consumer.is_finished(), "consumer should block below min_diff");

    // Insert 3 more (total 16): diff = 16 - 12 = 4 >= min_diff => consumer wakes.
    for i in 13u32..16 {
        store.insert(&[&i.to_le_bytes()[..]], None, None).await;
    }
    assert!(consumer.join().unwrap().is_some());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_concurrent_insert_batch_never_overshoots_max_diff() {
    // spi = 1.0, min_size = 8, error_buffer = 4.0 => max_diff = 12.0.
    // Ring capacity is 32 so only RatioLimiter caps inserts at 12.
    let rl = RatioLimiter::sample_to_insert_ratio(1.0, 8, 4.0);
    let store = Arc::new(make_uniform_store(32, 4, 4, rl));

    let mut handles = Vec::new();
    for _ in 0..8 {
        let s = store.clone();
        handles.push(tokio::spawn(async move {
            let item = [0xABu8; 4];
            let batch: Vec<&[u8]> = vec![&item; 4];
            s.insert(&batch, None, None).await;
        }));
    }

    tokio::time::sleep(Duration::from_millis(50)).await;
    // Exactly 12 slots may be live/committed; remaining tasks must be parked.
    assert_eq!(store.size(), 12);

    store.shutdown();
    for h in handles {
        h.await.unwrap();
    }
    assert_eq!(store.size(), 12);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_sample_to_insert_ratio_shutdown_unblocks_producer_and_consumer() {
    let rl = RatioLimiter::sample_to_insert_ratio(1.0, 8, 4.0);
    let store = Arc::new(make_uniform_store(24, 4, 4, rl));

    // Fill to max_diff = 12.
    for i in 0u32..12 {
        store.insert(&[&i.to_le_bytes()[..]], None, None).await;
    }

    // Spawn producer blocked on RatioLimiter (ring still has room up to 24).
    let s_prod = store.clone();
    let producer = tokio::spawn(async move {
        s_prod.insert(&[&99u32.to_le_bytes()[..]], None, None).await;
    });

    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(!producer.is_finished());
    store.shutdown();
    producer.await.unwrap();

    // Now test consumer blocked below min_diff.
    let rl2 = RatioLimiter::sample_to_insert_ratio(1.0, 8, 4.0);
    let store2 = Arc::new(make_uniform_store(24, 4, 4, rl2));
    for i in 0u32..8 {
        store2.insert(&[&i.to_le_bytes()[..]], None, None).await;
    }
    assert!(store2.sample().is_some()); // samples=4, diff=4
    assert!(store2.sample().is_some()); // samples=8, diff=0 < 4

    let s_cons = store2.clone();
    let consumer = thread::spawn(move || s_cons.sample());
    thread::sleep(Duration::from_millis(30));
    assert!(!consumer.is_finished());
    store2.shutdown();
    assert!(consumer.join().unwrap().is_none());
}

#[test]
fn test_default_headroom_for_ratio() {
    // Low spi: ceil(4 / 0.25) = 16, already a multiple of chunk_size 4.
    assert_eq!(default_headroom_for_ratio(4, 4, 0.25), Some(16));
    // Non-divisible chunk_size: ceil(4 / 0.25) = 16 -> rounds up to 18.
    assert_eq!(default_headroom_for_ratio(3, 4, 0.25), Some(18));
    // High spi: falls back to max(chunk_size, batch_size) rounded up to chunk_size.
    assert_eq!(default_headroom_for_ratio(4, 4, 8.0), Some(4));
    assert_eq!(default_headroom_for_ratio(3, 4, 8.0), Some(6));
    // Invalid or overflowing spi returns None rather than panicking/wrapping.
    assert_eq!(default_headroom_for_ratio(4, 4, 0.0), None);
    assert_eq!(default_headroom_for_ratio(4, 4, f64::NAN), None);
    assert_eq!(default_headroom_for_ratio(4, 4, 1e-300), None);
}
