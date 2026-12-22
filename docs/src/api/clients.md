# Clients

echo ships one client, `TcpClient`, paired with the built-in
`TcpTransport`. On connect, it negotiates the TCP v2 handshake (`has_priority`);
`send(..., priority=...)` appends an 8-byte LE `f64` on `Prioritised` servers.
If you plug a custom transport (gRPC, RDMA, …) into the
Rust `Transport` trait, you'll write a matching client to go with it.

## TcpClient

::: echo.tcp_client.TcpClient

::: echo.tcp_client.ConnectionClosedError
