# Transport

`src/transport/` is the server-side network layer. echo ships one
implementation, `tcp.rs`, behind the `Transport` trait in `mod.rs`. Custom
transports (gRPC, RDMA, shared memory, …) implement `start`, `shutdown`, and
`port`, pushing received bytes into a `DrainerPool` sender.

## Trait shape

`Transport` is intentionally thin (`start`, `shutdown`, `port`). Each
implementation owns its own tokio runtime and accept loop; `Store` does not
know which transport is attached.

## Handshake (TCP v2)

On connection accept, `encode_handshake(specs, has_priority)` sends:

```text
[4 bytes]  magic: b"ECHO"
[1 byte]   PROTOCOL_VERSION: 2
[1 byte]   has_priority: 0 (Fifo / Uniform) or 1 (Prioritised)
[u32 LE]   num_arrays
  per array:
    [u32 LE] dtype_size
    [u32 LE] ndim
    [u32 LE × ndim] shape
```

The client validates magic, version, `has_priority` (must be `0` or `1`), and
every array shape/dtype size, closing the socket on mismatch.

## Frame format

- **`has_priority == 0` (`Fifo` / `Uniform`):** zero per-sample framing —
  just `payload_size` raw bytes per sample, where
  `payload_size = sum(prod(shape) * dtype_size)`.
- **`has_priority == 1` (`Prioritised`):** `payload_size` raw bytes followed by
  an 8-byte little-endian `f64` priority. `f64::NAN` encodes `priority=None`
  (server fills `max_priority`). Negative or non-finite non-`NaN` wire values
  return a connection error.

After reading the frame, the server calls `sender.push(buf).await` (or
`sender.push_with_priority(buf, priority).await`), which carries the optional
`f64` inside `TransportQueueItem` through `DrainerPool` into
`Store::insert_batch_with_priorities`.

## Ack pacing

After pushing a sample onto the connection's SPSC queue, the server replies
with a 1-byte ack (`0x01`). The client's `BoundedSemaphore` (capped at
`max_inflight_msgs`) blocks `send()` until an ack arrives.

Because the ack fires on **push to SPSC** rather than commit to `RingBuffer`,
end-to-end backpressure is the chain of SPSC depth + `write_limit` /
`RateLimiter` + consumer rate.
