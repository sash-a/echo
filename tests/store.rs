use std::sync::Arc;
use std::thread;
use std::time::Duration;

use echo::array_spec::ArraySpec;
use echo::metrics::Metrics;
use echo::rate_limiter::{RatioLimiter, Unconstrained};
use echo::sampler::{default_headroom, Fifo, Prioritised, Uniform};
use echo::store::Store;

fn make_store(batch_size: usize, num_batches: usize) -> Store<Fifo, Unconstrained> {
    let specs = vec![ArraySpec::new(vec![2], 1)]; // 2 bytes per sample
    let capacity = batch_size * num_batches;
    Store::new(
        specs,
        batch_size,
        capacity,
        Fifo::new(batch_size),
        Unconstrained,
        None,
    )
}

fn read_data(view: &echo::store::ConsumerView) -> Vec<u8> {
    assert_eq!(view.arrays.len(), 1);
    let (ptr, len) = view.arrays[0];
    unsafe { std::slice::from_raw_parts(ptr as *const u8, len).to_vec() }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_insert_and_sample_basic() {
    let store = make_store(2, 2);
    store.insert(&[&[0xAA, 0xBB][..]], None, None).await;
    store.insert(&[&[0xCC, 0xDD][..]], None, None).await;

    let view = store.try_sample().expect("should have a batch");
    assert_eq!(view.count, 2);
    assert_eq!(read_data(&view), vec![0xAA, 0xBB, 0xCC, 0xDD]);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_multi_array() {
    let specs = vec![ArraySpec::new(vec![2], 1), ArraySpec::new(vec![3], 1)];
    let capacity = 4;
    let store = Store::new(
        specs,
        2,
        capacity,
        Fifo::new(2),
        Unconstrained,
        None,
    );

    store.insert(&[&[0x01, 0x02, 0x10, 0x20, 0x30][..]], None, None).await;
    store.insert(&[&[0x03, 0x04, 0x40, 0x50, 0x60][..]], None, None).await;

    let view = store.try_sample().unwrap();
    assert_eq!(view.count, 2);

    let d0 = unsafe { std::slice::from_raw_parts(view.arrays[0].0 as *const u8, view.arrays[0].1) };
    let d1 = unsafe { std::slice::from_raw_parts(view.arrays[1].0 as *const u8, view.arrays[1].1) };
    assert_eq!(d0, &[0x01, 0x02, 0x03, 0x04]);
    assert_eq!(d1, &[0x10, 0x20, 0x30, 0x40, 0x50, 0x60]);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_pool_cycling() {
    let store = make_store(2, 3);

    store.insert(&[&[0x01, 0x02][..]], None, None).await;
    store.insert(&[&[0x03, 0x04][..]], None, None).await;
    let v1 = store.try_sample().unwrap();
    assert_eq!(read_data(&v1), vec![0x01, 0x02, 0x03, 0x04]);

    store.insert(&[&[0x05, 0x06][..]], None, None).await;
    store.insert(&[&[0x07, 0x08][..]], None, None).await;
    let v2 = store.try_sample().unwrap();
    assert_eq!(read_data(&v2), vec![0x05, 0x06, 0x07, 0x08]);

    store.insert(&[&[0x09, 0x0A][..]], None, None).await;
    store.insert(&[&[0x0B, 0x0C][..]], None, None).await;
    let v3 = store.try_sample().unwrap();
    assert_eq!(read_data(&v3), vec![0x09, 0x0A, 0x0B, 0x0C]);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_try_sample_not_enough() {
    let store = make_store(4, 2);
    store.insert(&[&[0x01, 0x02][..]], None, None).await;
    store.insert(&[&[0x03, 0x04][..]], None, None).await;
    assert!(store.try_sample().is_none());
}

#[tokio::test(flavor = "multi_thread")]
async fn test_try_sample_releases_previous() {
    let store = make_store(2, 2); // capacity=4

    store.insert(&[&[0x01, 0x02][..]], None, None).await;
    store.insert(&[&[0x03, 0x04][..]], None, None).await;
    let _v1 = store.try_sample().unwrap();

    store.insert(&[&[0x05, 0x06][..]], None, None).await;
    store.insert(&[&[0x07, 0x08][..]], None, None).await;

    // Ring is full (4 used). try_sample releases previous batch first.
    let v2 = store.try_sample().unwrap();
    assert_eq!(read_data(&v2), vec![0x05, 0x06, 0x07, 0x08]);

    // After releasing v1's slots, we can insert again.
    store.insert(&[&[0x09, 0x0A][..]], None, None).await;
    assert!(store.try_sample().is_none()); // only 1, need 2

    store.insert(&[&[0x0B, 0x0C][..]], None, None).await;
    assert!(store.try_sample().is_some());
}

#[test]
fn test_shutdown_returns_none() {
    let store = Arc::new(make_store(2, 2));
    let s = store.clone();
    let handle = thread::spawn(move || s.sample());

    thread::sleep(Duration::from_millis(50));
    store.shutdown();

    assert!(handle.join().unwrap().is_none());
}

#[tokio::test(flavor = "multi_thread")]
async fn test_backpressure() {
    let store = Arc::new(make_store(2, 2)); // capacity=4

    store.insert(&[&[0x01, 0x02][..]], None, None).await;
    store.insert(&[&[0x02, 0x03][..]], None, None).await;
    store.insert(&[&[0x03, 0x04][..]], None, None).await;
    store.insert(&[&[0x04, 0x05][..]], None, None).await;
    // Ring full.

    let inserted = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let ins = inserted.clone();
    let s = store.clone();
    let handle = tokio::spawn(async move {
        s.insert(&[&[0xFF, 0xFE][..]], None, None).await;
        ins.store(true, std::sync::atomic::Ordering::Release);
    });

    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!inserted.load(std::sync::atomic::Ordering::Acquire));

    // sample() releases previous batch's slots on next call.
    let _v1 = store.sample().unwrap(); // consumes batch, marks has_previous
    let _v2 = store.sample().unwrap(); // releases batch 1, consumes batch 2

    handle.await.unwrap();
    assert!(inserted.load(std::sync::atomic::Ordering::Acquire));
}

#[test]
#[should_panic(expected = "capacity (2) must be >= 2 * chunk_size (4)")]
fn test_capacity_minimum() {
    make_store(2, 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_store_size_tracks_commits_and_samples() {
    let store = make_store(2, 2);
    assert_eq!(store.size(), 0, "empty store");

    store.insert(&[&[0xAA, 0xBB][..]], None, None).await;
    store.insert(&[&[0xCC, 0xDD][..]], None, None).await;
    assert_eq!(store.size(), 2, "2 inserted, none sampled");

    let _view = store.try_sample().expect("batch ready");
    assert_eq!(store.size(), 0, "batch sampled → queue empty");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_many_batches_sequential() {
    let store = make_store(2, 3);
    for batch_idx in 0u8..10 {
        let a = batch_idx * 2;
        let b = batch_idx * 2 + 1;
        store.insert(&[&[a, 0][..]], None, None).await;
        store.insert(&[&[b, 0][..]], None, None).await;
        let view = store.sample().unwrap();
        let data = read_data(&view);
        assert_eq!(data[0], a);
        assert_eq!(data[2], b);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_insert_batch_splits_across_batch_boundary() {
    // batch_size=4, num_batches=3, capacity=12. Inserting 10 samples in one
    // call forces 3 reservations: 4+4+2.
    let store = Arc::new(make_store(4, 3));
    let metrics = Metrics::new(1);

    // Each sample is one pytree — 2 bytes. Tag byte 0 = index; byte 1 = 0xEE.
    let samples: Vec<Vec<u8>> = (0u8..10).map(|i| vec![i, 0xEE]).collect();
    let refs: Vec<&[u8]> = samples.iter().map(|v| v.as_slice()).collect();

    store.insert(&refs, None, Some(metrics.drainer(0))).await;

    // Drainer-path samples are counted, so we can assert the exact count.
    assert_eq!(metrics.samples_inserted_total(), 10);

    // Pull batch 0 (samples 0..4) and batch 1 (samples 4..8). Batch 2
    // (only 2 of 4 slots filled) is not ready yet.
    let v0 = store.try_sample().expect("batch 0 ready");
    assert_eq!(v0.count, 4);
    assert_eq!(read_data(&v0), vec![0, 0xEE, 1, 0xEE, 2, 0xEE, 3, 0xEE]);

    let v1 = store.try_sample().expect("batch 1 ready");
    assert_eq!(v1.count, 4);
    assert_eq!(read_data(&v1), vec![4, 0xEE, 5, 0xEE, 6, 0xEE, 7, 0xEE]);

    assert!(store.try_sample().is_none(), "batch 2 only half full");
}

#[test]
fn test_insert_batch_concurrent_preserves_count_and_integrity() {
    // Concurrent drainers must neither lose nor duplicate samples.
    // batch=4, num_batches=6, capacity=24; 4 threads × 4 samples = 16 (no backpressure).
    // The goal is CAS contention on the reservation loop, not backpressure.
    const THREADS: u8 = 4;
    const PER_THREAD: u8 = 4;
    const TOTAL: usize = (THREADS as usize) * (PER_THREAD as usize);

    let store = Arc::new(make_store(4, 6));
    let metrics = Metrics::new(THREADS as usize);

    let mut handles = Vec::new();
    for t in 0..THREADS {
        let store = store.clone();
        let metrics = metrics.clone();
        handles.push(thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(async move {
                // Each thread submits PER_THREAD samples in a single call
                // so the reservation-CAS path is exercised under contention.
                let samples: Vec<Vec<u8>> = (0..PER_THREAD).map(|i| vec![t, i]).collect();
                let refs: Vec<&[u8]> = samples.iter().map(|v| v.as_slice()).collect();
                store.insert(&refs, None, Some(metrics.drainer(t as usize))).await;
            });
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    // Each drainer reports its own samples_inserted; aggregate must equal total.
    assert_eq!(metrics.samples_inserted_total(), TOTAL as u64);

    // Pull every committed sample and rebuild the multiset. Regardless of
    // arrival order, we must see each (thread, index) pair exactly once.
    let mut seen: Vec<(u8, u8)> = Vec::with_capacity(TOTAL);
    for _ in 0..(TOTAL / 4) {
        let v = store.sample().expect("batch ready");
        let data = read_data(&v);
        for chunk in data.chunks(2) {
            seen.push((chunk[0], chunk[1]));
        }
    }

    seen.sort();
    let mut expected: Vec<(u8, u8)> = (0..THREADS)
        .flat_map(|t| (0..PER_THREAD).map(move |i| (t, i)))
        .collect();
    expected.sort();
    assert_eq!(seen, expected, "no loss, no duplication, no corruption");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_concurrent_insert_data_integrity() {
    let store = Arc::new(make_store(4, 3)); // batch=4, capacity=12

    let s = store.clone();
    let writers = tokio::spawn(async move {
        let mut handles = vec![];
        for i in 0u8..12 {
            let s = s.clone();
            handles.push(tokio::spawn(async move {
                let sample = [i, i + 100];
                s.insert(&[sample.as_slice()], None, None).await;
            }));
        }
        for h in handles {
            h.await.unwrap();
        }
    });

    let consumer_store = store.clone();
    let all_values = tokio::task::spawn_blocking(move || {
        let mut vals = vec![];
        for _ in 0..3 {
            let view = consumer_store.sample().unwrap();
            let data = read_data(&view);
            for chunk in data.chunks(2) {
                vals.push((chunk[0], chunk[1]));
            }
        }
        vals
    })
    .await
    .unwrap();

    writers.await.unwrap();

    let mut all_values = all_values;
    all_values.sort();
    let expected: Vec<(u8, u8)> = (0u8..12).map(|i| (i, i + 100)).collect();
    assert_eq!(all_values, expected);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_shutdown_unblocks_submit() {
    let store = Arc::new(make_store(2, 2)); // capacity=4
    for _ in 0..4 {
        store.insert(&[&[1, 2][..]], None, None).await;
    }

    let s = store.clone();
    let handle = tokio::spawn(async move {
        s.insert(&[&[9, 9][..]], None, None).await;
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    store.shutdown();
    handle.await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn test_shutdown_unblocks_async_insert() {
    let store = Arc::new(make_store(2, 2)); // capacity=4
    for _ in 0..4 {
        store.insert(&[&[1, 2][..]], None, None).await;
    }

    let s1 = store.clone();
    let t1 = tokio::spawn(async move { s1.insert(&[&[3, 4][..]], None, None).await });
    let s2 = store.clone();
    let t2 = tokio::spawn(async move {
        let sample = [5u8, 6u8];
        s2.insert(&[sample.as_slice()], None, None).await;
    });

    tokio::time::sleep(Duration::from_millis(50)).await;
    store.shutdown();

    tokio::time::timeout(Duration::from_secs(2), t1)
        .await
        .expect("insert did not unblock on shutdown")
        .unwrap();
    tokio::time::timeout(Duration::from_secs(2), t2)
        .await
        .expect("insert did not unblock on shutdown")
        .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn test_insert_empty_slice_is_noop() {
    let store = make_store(2, 2);
    store.insert(&[], None, None).await;
    store.insert(&[], Some(&[]), None).await;
    assert_eq!(store.size(), 0);
    assert!(store.try_sample().is_none());
}

#[tokio::test(flavor = "multi_thread")]
async fn test_insert_priorities_on_prioritised_and_ignored_on_fifo() {
    let fifo = make_store(2, 2);
    let p_vals = [Some(5.0), Some(10.0)];
    fifo.insert(&[&[1u8, 2][..], &[3u8, 4][..]], Some(&p_vals), None).await;
    let fifo_view = fifo.try_sample().expect("fifo batch ready");
    assert!(fifo_view.priorities.is_none());
    assert_eq!(read_data(&fifo_view), vec![1, 2, 3, 4]);

    // Split a 2-item insert across chunk boundary (done = 0 then done = 1),
    // then commit the 4th item so all 4 are sampled without replacement.
    let specs = vec![ArraySpec::new(vec![4], 1)];
    let sampler = Prioritised::new(vec![4], 4, 8, 2, 4, 1.0, false, Some(7));
    let prio_store = Store::new(specs, 4, 8, sampler, Unconstrained, None);
    prio_store.insert(&[&10u32.to_le_bytes()[..]], Some(&[Some(3.0)]), None).await;
    prio_store
        .insert(
            &[&20u32.to_le_bytes()[..], &30u32.to_le_bytes()[..]],
            Some(&[Some(7.0), Some(11.0)]),
            None,
        )
        .await;
    prio_store.insert(&[&40u32.to_le_bytes()[..]], Some(&[Some(13.0)]), None).await;
    let mut prios = prio_store
        .try_sample()
        .expect("prioritised batch ready")
        .priorities
        .expect("must have priorities");
    prios.sort_by(|a, b| a.total_cmp(b));
    assert_eq!(prios, vec![3.0, 7.0, 11.0, 13.0]);

    // Insert a 2-item batch into an empty chunk (n == 2, exercising i == 1).
    let specs2 = vec![ArraySpec::new(vec![4], 1)];
    let sampler2 = Prioritised::new(vec![4], 2, 4, 2, 2, 1.0, false, Some(11));
    let prio_store2 = Store::new(specs2, 2, 4, sampler2, Unconstrained, None);
    prio_store2
        .insert(
            &[&50u32.to_le_bytes()[..], &60u32.to_le_bytes()[..]],
            Some(&[Some(17.0), Some(19.0)]),
            None,
        )
        .await;
    let mut prios2 = prio_store2
        .try_sample()
        .expect("2-item batch ready")
        .priorities
        .expect("must have priorities");
    prios2.sort_by(|a, b| a.total_cmp(b));
    assert_eq!(prios2, vec![17.0, 19.0]);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_submit_parks_on_rate_limiter_and_wakes_on_sample_or_shutdown() {
    let specs = vec![ArraySpec::new(vec![4], 1)];
    let sampler = Uniform::new(vec![4], 4, 16, 4, 4, true, Some(1));
    let rl = RatioLimiter::sample_to_insert_ratio(1.0, 4, 4.0); // max_diff = 8
    let store = Arc::new(Store::new(specs, 4, 16, sampler, rl, None));

    for i in 0u32..8 {
        store.insert(&[&i.to_le_bytes()[..]], None, None).await;
    }

    let s = store.clone();
    let blocked = tokio::spawn(async move {
        s.insert(&[&8u32.to_le_bytes()[..]], None, None).await;
    });
    tokio::time::sleep(Duration::from_millis(40)).await;
    assert!(!blocked.is_finished(), "insert should park at max_diff");

    assert!(store.sample().is_some());
    blocked.await.unwrap();

    // Fill back up to new max_diff (12), then confirm shutdown unblocks insert.
    for i in 9u32..12 {
        store.insert(&[&i.to_le_bytes()[..]], None, None).await;
    }
    let s2 = store.clone();
    let blocked_shutdown = tokio::spawn(async move {
        s2.insert(&[&12u32.to_le_bytes()[..]], None, None).await;
    });
    tokio::time::sleep(Duration::from_millis(40)).await;
    assert!(!blocked_shutdown.is_finished());
    store.shutdown();
    blocked_shutdown.await.unwrap();
}

// === Uniform Store & Stress Tests ===

fn make_uniform_store(
    capacity: usize,
    batch_size: usize,
    chunk_size: usize,
    seed: Option<u64>,
) -> Store<Uniform, Unconstrained> {
    let specs = vec![ArraySpec::new(vec![16], 1), ArraySpec::new(vec![8], 1)];
    let slot_bytes: Vec<usize> = specs.iter().map(ArraySpec::num_bytes).collect();
    let headroom = default_headroom(chunk_size, batch_size, None).unwrap();
    let sampler = Uniform::new(
        slot_bytes,
        batch_size,
        capacity,
        chunk_size,
        headroom,
        false,
        seed,
    );
    Store::new(specs, batch_size, capacity, sampler, Unconstrained, None)
}

fn encode_tagged(seq: u64) -> ([u8; 16], [u8; 8]) {
    let mut a = [0u8; 16];
    a[..8].copy_from_slice(&seq.to_le_bytes());
    a[8..].copy_from_slice(&(!seq).to_le_bytes());
    let mut b = [0u8; 8];
    b.copy_from_slice(&(seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)).to_le_bytes());
    (a, b)
}

fn verify_tagged_view(view: &echo::store::ConsumerView, expected_batch_size: usize) {
    assert_eq!(view.count, expected_batch_size);
    let a = unsafe { std::slice::from_raw_parts(view.arrays[0].0 as *const u8, view.arrays[0].1) };
    let b = unsafe { std::slice::from_raw_parts(view.arrays[1].0 as *const u8, view.arrays[1].1) };
    let keys = view.keys.as_ref().expect("uniform view must have keys");
    let probs = view
        .probabilities
        .as_ref()
        .expect("uniform view must have probabilities");
    assert!(view.priorities.is_none());
    assert_eq!(keys.len(), expected_batch_size);
    assert_eq!(probs.len(), expected_batch_size);

    let mut unique = keys.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), expected_batch_size, "batch keys must be distinct");

    for i in 0..expected_batch_size {
        let a_slice = &a[i * 16..(i + 1) * 16];
        let b_slice = &b[i * 8..(i + 1) * 8];
        let seq = u64::from_le_bytes(a_slice[..8].try_into().unwrap());
        let inv = u64::from_le_bytes(a_slice[8..].try_into().unwrap());
        let chk = u64::from_le_bytes(b_slice.try_into().unwrap());
        assert_eq!(inv, !seq, "torn read detected in array 0");
        assert_eq!(
            chk,
            seq.wrapping_mul(0x9E37_79B9_7F4A_7C15),
            "torn read detected across arrays"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_uniform_blocks_at_capacity_then_advances_across_headroom() {
    let store = Arc::new(make_uniform_store(8, 2, 2, Some(1))); // headroom=2, R=10

    for i in 0u64..8 {
        let (a, b) = encode_tagged(i);
        let mut combined = [0u8; 24];
        combined[..16].copy_from_slice(&a);
        combined[16..].copy_from_slice(&b);
        store.insert(&[&combined[..]], None, None).await;
    }
    assert_eq!(store.size(), 8);

    // 9th insert must block until sample() advances write_limit.
    let s = store.clone();
    let blocked = tokio::spawn(async move {
        let (a, b) = encode_tagged(8);
        let mut combined = [0u8; 24];
        combined[..16].copy_from_slice(&a);
        combined[16..].copy_from_slice(&b);
        s.insert(&[&combined[..]], None, None).await;
    });
    tokio::time::sleep(Duration::from_millis(40)).await;
    assert!(!blocked.is_finished(), "producer should block at capacity");

    let v0 = store.try_sample().expect("batch ready");
    verify_tagged_view(&v0, 2);
    assert_eq!(store.size(), 8);

    tokio::time::timeout(Duration::from_secs(2), blocked)
        .await
        .expect("producer should wake after sample() advances write_limit")
        .unwrap();

    // Inserting 10th fills the headroom chunk [8..10).
    let (a9, b9) = encode_tagged(9);
    let mut combined9 = [0u8; 24];
    combined9[..16].copy_from_slice(&a9);
    combined9[16..].copy_from_slice(&b9);
    store.insert(&[&combined9[..]], None, None).await;
    assert_eq!(store.size(), 8);

    // 11th insert must block at headroom limit until the next sample() advances write_limit.
    let s2 = store.clone();
    let blocked_headroom = tokio::spawn(async move {
        let (a, b) = encode_tagged(10);
        let mut combined = [0u8; 24];
        combined[..16].copy_from_slice(&a);
        combined[16..].copy_from_slice(&b);
        s2.insert(&[&combined[..]], None, None).await;
    });
    tokio::time::sleep(Duration::from_millis(40)).await;
    assert!(
        !blocked_headroom.is_finished(),
        "producer should block when headroom is full"
    );

    let v1 = store.try_sample().expect("second batch ready");
    verify_tagged_view(&v1, 2);
    assert!(v1.keys.unwrap().iter().all(|&k| (2..10).contains(&k)));

    tokio::time::timeout(Duration::from_secs(2), blocked_headroom)
        .await
        .expect("producer should wake after second sample() advances write_limit")
        .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_uniform_multithreaded_stress_wrap_and_shutdown() {
    let capacity = 32;
    let batch_size = 8;
    let chunk_size = 4; // headroom=8, R=40
    let store = Arc::new(make_uniform_store(capacity, batch_size, chunk_size, Some(99)));
    let next_seq = Arc::new(std::sync::atomic::AtomicU64::new(0));

    let mut producers = Vec::new();
    for _ in 0..6 {
        let s = store.clone();
        let seq = next_seq.clone();
        producers.push(tokio::spawn(async move {
            loop {
                if s.is_shutdown() {
                    break;
                }
                let id = seq.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let (a, b) = encode_tagged(id);
                let mut combined = [0u8; 24];
                combined[..16].copy_from_slice(&a);
                combined[16..].copy_from_slice(&b);
                s.insert(&[&combined[..]], None, None).await;
            }
        }));
    }

    // Consume many batches across multiple wraps of R = 40.
    let consumer_store = store.clone();
    let consumer = thread::spawn(move || {
        let mut max_key_seen = 0u64;
        for _ in 0..200 {
            let view = consumer_store.sample().expect("sample before shutdown");
            verify_tagged_view(&view, batch_size);
            let keys = view.keys.unwrap();
            let min_key = *keys.iter().min().unwrap();
            let max_key = *keys.iter().max().unwrap();
            let safe_start_lb = max_key_seen.saturating_add(1).saturating_sub(capacity as u64);
            assert!(
                min_key >= safe_start_lb,
                "key {min_key} fell below lower bound {safe_start_lb} (max_seen={max_key_seen})"
            );
            max_key_seen = max_key_seen.max(max_key);
            assert!(consumer_store.size() <= capacity);
        }
    });

    tokio::task::spawn_blocking(move || consumer.join().unwrap())
        .await
        .unwrap();

    store.shutdown();
    for p in producers {
        tokio::time::timeout(Duration::from_secs(2), p)
            .await
            .expect("producer did not shut down cleanly")
            .unwrap();
    }
    assert!(store.sample().is_none());
}

// === Prioritised Store & Stress Tests ===

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_prioritised_multithreaded_stress_updates_wrap_and_shutdown() {
    let capacity = 32;
    let batch_size = 8;
    let chunk_size = 4; // headroom=8, R=40
    let specs = vec![ArraySpec::new(vec![16], 1), ArraySpec::new(vec![8], 1)];
    let slot_bytes: Vec<usize> = specs.iter().map(ArraySpec::num_bytes).collect();
    let headroom = default_headroom(chunk_size, batch_size, None).unwrap();
    let sampler = Prioritised::new(
        slot_bytes,
        batch_size,
        capacity,
        chunk_size,
        headroom,
        0.6,
        false,
        Some(123),
    );
    let store = Arc::new(Store::new(specs, batch_size, capacity, sampler, Unconstrained, None));
    assert!(store.has_priorities());

    let next_seq = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let mut producers = Vec::new();
    for t in 0..4u64 {
        let s = store.clone();
        let seq = next_seq.clone();
        producers.push(tokio::spawn(async move {
            loop {
                if s.is_shutdown() {
                    break;
                }
                let id = seq.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let (a, b) = encode_tagged(id);
                let prio = if (id + t) % 5 == 0 {
                    Some(0.0)
                } else if id % 7 == 0 {
                    Some(4.0)
                } else {
                    None
                };
                let mut combined = [0u8; 24];
                combined[..16].copy_from_slice(&a);
                combined[16..].copy_from_slice(&b);
                s.insert(&[&combined[..]], Some(&[prio]), None).await;
            }
        }));
    }

    // Background thread pushes priority updates (including intentionally stale keys).
    let updater_store = store.clone();
    let updater = thread::spawn(move || {
        let mut step = 0u64;
        while !updater_store.is_shutdown() {
            let stale_keys = vec![step.saturating_sub(100), step.saturating_sub(50)];
            let _ = updater_store.update_priorities(stale_keys, vec![2.5, 0.5]);
            step += 1;
            thread::yield_now();
        }
    });

    let consumer_store = store.clone();
    let consumer = thread::spawn(move || {
        for _ in 0..200 {
            let view = consumer_store.sample().expect("sample before shutdown");
            assert_eq!(view.count, batch_size);
            let a = unsafe {
                std::slice::from_raw_parts(view.arrays[0].0 as *const u8, view.arrays[0].1)
            };
            let b = unsafe {
                std::slice::from_raw_parts(view.arrays[1].0 as *const u8, view.arrays[1].1)
            };
            let keys = view.keys.as_ref().expect("prioritised view must have keys");
            let probs = view
                .probabilities
                .as_ref()
                .expect("prioritised view must have probabilities");
            let prios = view
                .priorities
                .as_ref()
                .expect("prioritised view must have priorities");
            assert_eq!(keys.len(), batch_size);
            assert_eq!(probs.len(), batch_size);
            assert_eq!(prios.len(), batch_size);
            let mut unique = keys.clone();
            unique.sort_unstable();
            unique.dedup();
            assert_eq!(unique.len(), batch_size, "batch keys must be distinct");

            for i in 0..batch_size {
                let a_slice = &a[i * 16..(i + 1) * 16];
                let b_slice = &b[i * 8..(i + 1) * 8];
                let seq = u64::from_le_bytes(a_slice[..8].try_into().unwrap());
                let inv = u64::from_le_bytes(a_slice[8..].try_into().unwrap());
                let chk = u64::from_le_bytes(b_slice.try_into().unwrap());
                assert_eq!(inv, !seq, "torn read in array 0");
                assert_eq!(chk, seq.wrapping_mul(0x9E37_79B9_7F4A_7C15), "torn read in array 1");
                assert!(probs[i].is_finite() && probs[i] >= 0.0);
                assert!(prios[i].is_finite() && prios[i] >= 0.0);
            }

            let new_prios: Vec<f64> = (0..batch_size)
                .map(|i| ((i as f64) + 1.0) * 0.5)
                .collect();
            consumer_store
                .update_priorities(keys.clone(), new_prios)
                .unwrap();
            assert!(consumer_store.size() <= capacity);
        }
    });

    tokio::task::spawn_blocking(move || consumer.join().unwrap())
        .await
        .unwrap();

    store.shutdown();
    updater.join().unwrap();
    for p in producers {
        tokio::time::timeout(Duration::from_secs(2), p)
            .await
            .expect("producer did not shut down cleanly")
            .unwrap();
    }
    assert!(store.sample().is_none());
}
