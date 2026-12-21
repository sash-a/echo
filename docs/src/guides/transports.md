# Transports

echo ships a single server-side transport (TCP) and a matching `TcpClient`.
The Rust `Transport` trait is the extension point for custom transports
(gRPC, RDMA, shared memory, …): implement `start`/`shutdown`/`port`, push
received payloads into a `DrainerPool` sender, and the ingress / store /
sampler path is unchanged.

## TCP v2 protocol

On connect, the server sends a one-time handshake:

- 4-byte magic `ECHO`
- 1-byte protocol version (`2`)
- 1-byte `has_priority` flag (`0` for `Fifo` / `Uniform`, `1` for `Prioritised`)
- Array spec (leaf count, dtype sizes, shapes)

After the handshake:

- **`has_priority == 0` (`Fifo` / `Uniform`):** raw concatenated sample bytes
  only — zero extra bytes per frame. Passing `priority=...` (other than `None`)
  to `TcpClient.send` raises `ValueError`.
- **`has_priority == 1` (`Prioritised`):** raw sample bytes followed by an
  8-byte little-endian `f64` priority. Passing `priority=None` encodes `NaN`,
  telling the server to assign its current `max_priority` (starting at `1.0`).
  Negative, non-finite (other than `None`), and boolean priorities raise
  `ValueError`.

For every received sample, the server pushes it into the connection's SPSC
queue and replies with a 1-byte ack (`0x01`).

## Constructor parameters

`TcpTransport` takes:

- `port`: bind port on the server side. Pass `0` to let the OS assign one.
- `num_threads` (default 8): worker threads used to accept connections and push
  into SPSC queues.

`TcpClient` takes `max_inflight_msgs` (default 32), which caps un-acked sends
via a `BoundedSemaphore`.

## Finding the port

`Server.start()` binds before it returns, so `Server.port` reports where the
transport actually landed:

```python
server = Server(example, batch_size=32, transport=TcpTransport(port=0))
server.start()
print(server.port)  # e.g. 42201 — publish this to your clients
```

## Backpressure model

Client sends → server pushes to the connection's SPSC queue → drainer pops →
drainer claims and commits to `RingBuffer`. The SPSC queue is a
`crossbeam::ArrayQueue` sized by `producer_queue_size` (default 8).

1. **Server-side:** if the SPSC queue is full, push parks on a `Notify` and
   increments `push_blocked_count`.
2. **Client-side:** `BoundedSemaphore` caps un-acked sends in flight; `send()`
   blocks until an ack returns.

Sustained `push_blocked_count` growth means drainers cannot keep up (or the
store is blocking on `write_limit` / a `RateLimiter`). See
[Reading metrics](metrics.md).

## Graceful shutdown

`TcpClient.send` raises `ConnectionClosedError` (a subclass of
`ConnectionError`) when the server has disconnected.
