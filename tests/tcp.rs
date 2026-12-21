//! Tests for the TCP transport: wire-format handshake, sample ingestion via
//! real sockets, multi-connection handling, and lifecycle.

use std::sync::Arc;
use std::time::{Duration, Instant};

use echo::array_spec::ArraySpec;
use echo::ingress::DrainerPool;
use echo::metrics::Metrics;
use echo::rate_limiter::Unconstrained;
use echo::sampler::{Fifo, Prioritised, Uniform};
use echo::store::{ConsumerView, Store};
use echo::transport::tcp::{encode_handshake, TcpTransport, PROTOCOL_MAGIC, PROTOCOL_VERSION};
use echo::transport::Transport;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// Bind to port 0, read the OS-assigned port, drop the listener. There's a
/// small TOCTOU window before the transport rebinds, but it's the standard
/// pattern for end-to-end socket tests.
fn pick_free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    port
}

fn make_pool(
    specs: &[ArraySpec],
    batch_size: usize,
    num_batches: usize,
) -> (Arc<Store<Fifo, Unconstrained>>, Arc<DrainerPool>) {
    let capacity = batch_size * num_batches;
    let store = Arc::new(Store::new(
        specs.to_vec(),
        batch_size,
        capacity,
        Fifo::new(batch_size),
        Unconstrained,
        None,
    ));
    let metrics = Metrics::new(1);
    let pool = Arc::new(DrainerPool::new(store.clone(), 1, 16, metrics));
    (store, pool)
}

fn make_prioritised_pool(
    specs: &[ArraySpec],
    batch_size: usize,
    capacity: usize,
    chunk_size: usize,
) -> (Arc<Store<Prioritised, Unconstrained>>, Arc<DrainerPool>) {
    let slot_bytes: Vec<usize> = specs.iter().map(ArraySpec::num_bytes).collect();
    let sampler = Prioritised::new(slot_bytes, batch_size, capacity, chunk_size, chunk_size, 1.0, false, Some(7));
    let store = Arc::new(Store::new(
        specs.to_vec(),
        batch_size,
        capacity,
        sampler,
        Unconstrained,
        None,
    ));
    let metrics = Metrics::new(1);
    let pool = Arc::new(DrainerPool::new(store.clone(), 1, 16, metrics));
    (store, pool)
}

fn make_uniform_pool(
    specs: &[ArraySpec],
    batch_size: usize,
    capacity: usize,
    chunk_size: usize,
) -> (Arc<Store<Uniform, Unconstrained>>, Arc<DrainerPool>) {
    let slot_bytes: Vec<usize> = specs.iter().map(ArraySpec::num_bytes).collect();
    let sampler = Uniform::new(slot_bytes, batch_size, capacity, chunk_size, chunk_size, false, Some(7));
    let store = Arc::new(Store::new(
        specs.to_vec(),
        batch_size,
        capacity,
        sampler,
        Unconstrained,
        None,
    ));
    let metrics = Metrics::new(1);
    let pool = Arc::new(DrainerPool::new(store.clone(), 1, 16, metrics));
    (store, pool)
}

async fn connect_with_retry(port: u16) -> TcpStream {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match TcpStream::connect(("127.0.0.1", port)).await {
            Ok(s) => return s,
            Err(_) if Instant::now() < deadline => {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            Err(e) => panic!("connect to 127.0.0.1:{port} failed: {e}"),
        }
    }
}

async fn read_exact(stream: &mut TcpStream, n: usize) -> Vec<u8> {
    let mut buf = vec![0u8; n];
    stream.read_exact(&mut buf).await.unwrap();
    buf
}

async fn wait_for_batch<S: echo::sampler::Sampler>(
    store: &Store<S, Unconstrained>,
    deadline: Duration,
) -> Option<ConsumerView> {
    let start = Instant::now();
    while start.elapsed() < deadline {
        if let Some(v) = store.try_sample() {
            return Some(v);
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    None
}

fn read_view(view: &ConsumerView) -> Vec<u8> {
    let (ptr, len) = view.arrays[0];
    unsafe { std::slice::from_raw_parts(ptr as *const u8, len).to_vec() }
}

/// Both `TcpTransport` and `DrainerPool` own `tokio::runtime::Runtime`s.
/// Dropping a runtime from inside an async context panics — and that applies
/// even to `TcpTransport::shutdown`, which sets `state = None` and so drops
/// the inner runtime. Always tear both down through this helper.
async fn cleanup(transport: TcpTransport, pool: Arc<DrainerPool>) {
    tokio::task::spawn_blocking(move || {
        transport.shutdown();
        drop(transport);
        drop(pool);
    })
    .await
    .unwrap();
}

// ---------------------------------------------------------------------------
// End-to-end: TcpTransport over a real socket.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn test_server_sends_handshake_on_connect() {
    let specs = vec![ArraySpec::new(vec![4], 1)];
    let (_store, pool) = make_pool(&specs, 4, 2);
    let port = pick_free_port();
    let transport = TcpTransport::new(1, pool.clone(), specs.clone(), port, false);
    transport.start().unwrap();

    let mut stream = connect_with_retry(port).await;
    let expected = encode_handshake(&specs, false);
    let got = read_exact(&mut stream, expected.len()).await;
    assert_eq!(PROTOCOL_VERSION, 2);
    assert_eq!(&got[..4], &PROTOCOL_MAGIC);
    assert_eq!(got[4], 2);
    assert_eq!(got[5], 0);
    assert_eq!(
        got, expected,
        "handshake bytes should match encode_handshake"
    );

    drop(stream);
    pool.shutdown();
    cleanup(transport, pool).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn test_server_receives_sample_and_acks() {
    let payload = 4usize;
    let specs = vec![ArraySpec::new(vec![payload], 1)];
    let (store, pool) = make_pool(&specs, 4, 2);
    let port = pick_free_port();
    let transport = TcpTransport::new(1, pool.clone(), specs.clone(), port, false);
    transport.start().unwrap();

    let mut stream = connect_with_retry(port).await;
    let hs = encode_handshake(&specs, false);
    let _ = read_exact(&mut stream, hs.len()).await;

    // Send one batch worth of samples; expect a single-byte ack per sample.
    for i in 0u8..4 {
        let sample = vec![i, i.wrapping_add(1), i.wrapping_add(2), i.wrapping_add(3)];
        stream.write_all(&sample).await.unwrap();
        let ack = read_exact(&mut stream, 1).await;
        assert_eq!(ack, vec![0x01], "server should ack every sample with 0x01");
    }
    stream.shutdown().await.unwrap();

    let view = wait_for_batch(&store, Duration::from_secs(5))
        .await
        .expect("batch should land within 5s");
    assert_eq!(view.count, 4);
    let bytes = read_view(&view);
    let expected: Vec<u8> = (0u8..4)
        .flat_map(|i| vec![i, i.wrapping_add(1), i.wrapping_add(2), i.wrapping_add(3)])
        .collect();
    assert_eq!(bytes, expected);
    drop(view);

    pool.shutdown();
    cleanup(transport, pool).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn test_server_handles_concurrent_connections() {
    let payload = 2usize;
    let specs = vec![ArraySpec::new(vec![payload], 1)];
    let batch_size = 4;
    let (store, pool) = make_pool(&specs, batch_size, 4);
    let port = pick_free_port();
    let transport = TcpTransport::new(2, pool.clone(), specs.clone(), port, false);
    transport.start().unwrap();

    let num_clients: u8 = 4;
    let samples_per_client: u8 = 2;
    let total = (num_clients as usize) * (samples_per_client as usize);

    let mut handles = Vec::new();
    for client in 0..num_clients {
        let specs = specs.clone();
        handles.push(tokio::spawn(async move {
            let mut stream = connect_with_retry(port).await;
            let hs = encode_handshake(&specs, false);
            let _ = read_exact(&mut stream, hs.len()).await;
            for i in 0..samples_per_client {
                let sample = vec![client, i];
                stream.write_all(&sample).await.unwrap();
                let _ack = read_exact(&mut stream, 1).await;
            }
            stream.shutdown().await.unwrap();
        }));
    }
    for h in handles {
        h.await.unwrap();
    }

    // Drain every committed batch and verify the multiset of (client, i)
    // matches what each client sent. Order isn't observable across clients.
    let mut seen: Vec<(u8, u8)> = Vec::with_capacity(total);
    let deadline = Instant::now() + Duration::from_secs(5);
    while seen.len() < total && Instant::now() < deadline {
        if let Some(v) = store.try_sample() {
            let bytes = read_view(&v);
            for chunk in bytes.chunks(payload) {
                seen.push((chunk[0], chunk[1]));
            }
        } else {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }
    seen.sort();
    let mut expected: Vec<(u8, u8)> = (0..num_clients)
        .flat_map(|c| (0..samples_per_client).map(move |i| (c, i)))
        .collect();
    expected.sort();
    assert_eq!(seen, expected, "every sample from every client should land");

    pool.shutdown();
    cleanup(transport, pool).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn test_server_double_start_fails() {
    let specs = vec![ArraySpec::new(vec![4], 1)];
    let (_store, pool) = make_pool(&specs, 4, 2);
    let port = pick_free_port();
    let transport = TcpTransport::new(1, pool.clone(), specs, port, false);
    transport.start().unwrap();
    assert!(
        transport.start().is_err(),
        "second start should fail while the first is still running",
    );
    pool.shutdown();
    cleanup(transport, pool).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn test_server_clean_disconnect_between_frames() {
    // Client receives the handshake and disconnects without sending a
    // sample. The server's `read_exact` returns UnexpectedEof, which is
    // mapped to Ok(()) — a clean shutdown, not an error. Verified
    // indirectly: a follow-up connection still completes the handshake.
    let specs = vec![ArraySpec::new(vec![4], 1)];
    let (_store, pool) = make_pool(&specs, 4, 2);
    let port = pick_free_port();
    let transport = TcpTransport::new(1, pool.clone(), specs.clone(), port, false);
    transport.start().unwrap();

    let mut s1 = connect_with_retry(port).await;
    let hs = encode_handshake(&specs, false);
    let _ = read_exact(&mut s1, hs.len()).await;
    drop(s1);

    let mut s2 = connect_with_retry(port).await;
    let got = read_exact(&mut s2, hs.len()).await;
    assert_eq!(
        got, hs,
        "server still accepting after a clean mid-frame disconnect"
    );

    drop(s2);
    pool.shutdown();
    cleanup(transport, pool).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn test_port_reports_the_os_assigned_bind() {
    let specs = vec![ArraySpec::new(vec![4], 1)];
    let (_store, pool) = make_pool(&specs, 4, 2);
    let transport = TcpTransport::new(1, pool.clone(), specs.clone(), 0, false);
    assert_eq!(transport.port(), None, "nothing is bound before start");

    transport.start().unwrap();
    let port = transport.port().expect("a started transport has a port");
    assert_ne!(
        port, 0,
        "port 0 asks for an assignment, it is never the answer"
    );

    // The number is only worth anything if that's where connections land.
    let mut stream = connect_with_retry(port).await;
    let expected = encode_handshake(&specs, false);
    assert_eq!(read_exact(&mut stream, expected.len()).await, expected);

    drop(stream);
    pool.shutdown();
    cleanup(transport, pool).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn test_uniform_handshake_and_zero_extra_wire_bytes() {
    let specs = vec![ArraySpec::new(vec![4], 1)];
    let (store, pool) = make_uniform_pool(&specs, 2, 4, 2);
    let port = pick_free_port();
    let transport = TcpTransport::new(1, pool.clone(), specs.clone(), port, store.has_priorities());
    transport.start().unwrap();

    let mut stream = connect_with_retry(port).await;
    let hs = encode_handshake(&specs, false);
    let got = read_exact(&mut stream, hs.len()).await;
    assert_eq!(got, hs);
    assert_eq!(got[5], 0);

    for i in 0u8..2 {
        stream.write_all(&[i, i + 1, i + 2, i + 3]).await.unwrap();
        let ack = read_exact(&mut stream, 1).await;
        assert_eq!(ack, vec![0x01]);
    }
    stream.shutdown().await.unwrap();

    let view = wait_for_batch(&store, Duration::from_secs(5))
        .await
        .expect("uniform batch should land");
    assert_eq!(view.count, 2);
    assert!(view.priorities.is_none());

    pool.shutdown();
    cleanup(transport, pool).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn test_prioritised_handshake_and_byte_by_byte_priority_frames() {
    let specs = vec![ArraySpec::new(vec![4], 1)];
    let (store, pool) = make_prioritised_pool(&specs, 3, 6, 3);
    let port = pick_free_port();
    let transport = TcpTransport::new(1, pool.clone(), specs.clone(), port, store.has_priorities());
    transport.start().unwrap();

    let mut stream = connect_with_retry(port).await;
    let hs = encode_handshake(&specs, true);
    let got = read_exact(&mut stream, hs.len()).await;
    assert_eq!(got, hs);
    assert_eq!(got[4], 2);
    assert_eq!(got[5], 1);

    // Send 3 frames one byte at a time: explicit 5.0, explicit 2.5, and NaN -> max_priority (5.0).
    let frames: [(u8, f64); 3] = [(10, 5.0), (20, 2.5), (30, f64::NAN)];
    for (tag, prio) in frames {
        let mut frame = vec![tag, 0, 0, 0];
        frame.extend_from_slice(&prio.to_le_bytes());
        for &b in &frame {
            stream.write_all(&[b]).await.unwrap();
        }
        let ack = read_exact(&mut stream, 1).await;
        assert_eq!(ack, vec![0x01]);
    }
    stream.shutdown().await.unwrap();

    let view = wait_for_batch(&store, Duration::from_secs(5))
        .await
        .expect("prioritised batch should land");
    let bytes = read_view(&view);
    let prios = view.priorities.expect("priorities populated");
    let mut pairs: Vec<(u8, f64)> = bytes
        .chunks(4)
        .zip(prios)
        .map(|(chunk, p)| (chunk[0], p))
        .collect();
    pairs.sort_by_key(|&(tag, _)| tag);
    assert_eq!(pairs, vec![(10, 5.0), (20, 2.5), (30, 5.0)]);

    pool.shutdown();
    cleanup(transport, pool).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn test_prioritised_rejects_invalid_wire_priorities() {
    let specs = vec![ArraySpec::new(vec![4], 1)];
    let (store, pool) = make_prioritised_pool(&specs, 2, 4, 2);
    let port = pick_free_port();
    let transport = TcpTransport::new(1, pool.clone(), specs.clone(), port, true);
    transport.start().unwrap();
    let hs = encode_handshake(&specs, true);

    for bad_prio in [-1.0_f64, f64::INFINITY, f64::NEG_INFINITY] {
        let mut stream = connect_with_retry(port).await;
        let _ = read_exact(&mut stream, hs.len()).await;
        let mut frame = vec![0xEE, 0, 0, 0];
        frame.extend_from_slice(&bad_prio.to_le_bytes());
        stream.write_all(&frame).await.unwrap();

        let mut ack = [0u8; 1];
        let res = stream.read(&mut ack).await.unwrap();
        assert_eq!(res, 0, "server should close without ack on {bad_prio}");
    }

    // Valid frames on a fresh connection prove invalid ones never entered the store.
    let mut stream = connect_with_retry(port).await;
    let _ = read_exact(&mut stream, hs.len()).await;
    for (tag, prio) in [(1u8, 3.0_f64), (2u8, 4.0_f64)] {
        let mut frame = vec![tag, 0, 0, 0];
        frame.extend_from_slice(&prio.to_le_bytes());
        stream.write_all(&frame).await.unwrap();
        assert_eq!(read_exact(&mut stream, 1).await, vec![0x01]);
    }
    stream.shutdown().await.unwrap();

    let view = wait_for_batch(&store, Duration::from_secs(5))
        .await
        .expect("valid batch should land");
    let bytes = read_view(&view);
    let mut tags: Vec<u8> = bytes.chunks(4).map(|c| c[0]).collect();
    tags.sort();
    assert_eq!(tags, vec![1, 2]);
    assert_eq!(store.size(), 2);

    pool.shutdown();
    cleanup(transport, pool).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn test_prioritised_truncated_priority_trailer_not_inserted() {
    let specs = vec![ArraySpec::new(vec![4], 1)];
    let (store, pool) = make_prioritised_pool(&specs, 2, 4, 2);
    let port = pick_free_port();
    let transport = TcpTransport::new(1, pool.clone(), specs.clone(), port, true);
    transport.start().unwrap();
    let hs = encode_handshake(&specs, true);

    let mut bad = connect_with_retry(port).await;
    let _ = read_exact(&mut bad, hs.len()).await;
    // Full payload + only 3 bytes of the 8-byte priority trailer.
    bad.write_all(&[0xFF, 0, 0, 0, 1, 2, 3]).await.unwrap();
    bad.shutdown().await.unwrap();
    let mut ack = [0u8; 1];
    assert_eq!(bad.read(&mut ack).await.unwrap(), 0);

    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(store.size(), 0);

    pool.shutdown();
    cleanup(transport, pool).await;
}
