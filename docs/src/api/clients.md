# Clients

echo ships one client, `TcpClient`, paired with the built-in
`TcpTransport`. On connect, `TcpClient` negotiates the TCP v2 handshake
(`has_priority` flag); `send(..., priority=...)` appends an 8-byte LE `f64`
priority on `Prioritised` servers and raises `ValueError` on `Fifo` / `Uniform`
servers. See [Transports](../guides/transports.md).

If you plug a custom transport (gRPC, RDMA, …) into the Rust `Transport`
trait, you'll write a matching client to go with it.

## TcpClient

::: echo.tcp_client.TcpClient

::: echo.tcp_client.ConnectionClosedError
