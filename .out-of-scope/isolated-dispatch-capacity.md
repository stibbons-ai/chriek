# Isolated dispatch capacity for `chriek api`

`chriek api` runs push dispatch as a background task on the same request threadpool that serves polls and submissions. It does not get a dedicated dispatch pool, queue, or worker process.

## Why this is out of scope

The contention only shows up when the worker endpoint is synchronous and slow: each dispatch holds a pool thread until the worker answers or `CHRIEK_DISPATCH_TIMEOUT_SECONDS` passes. The README already documents this. It also gives the fix that needs no code: use a provider that acknowledges promptly (`Prefer: respond-async` or a durable queue), so a dispatch holds its thread for milliseconds.

A separate dispatch capacity would add a second concurrency budget to size and configure. It would also bring its own shutdown and backpressure semantics, and a new way to strand `queued` jobs, all for a load pattern nobody has reported. ADR 0001 chose plain push dispatch for its simplicity. Revisit this only with a measured case of poll or submit latency caused by slow dispatch that an async-acknowledging provider can't solve.

## Prior requests

- #46 — A2-15 "evaluate isolating API dispatch capacity from request handlers under slow delivery"
