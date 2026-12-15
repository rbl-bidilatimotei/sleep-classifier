# Bounded client recovery validation

Date: 2026-12-15

The complete explicit synthetic CI selection passes 1,129 tests without failures, errors, or skips.
It includes 112 new client tests. Ruff and whitespace checks pass.
See [verification.json](verification.json) for source hashes and scope.

Observed policy checks:

- Negotiated owned delivery failures use at most one exact-byte retry
- Original and retry bytes, headers, sequence, and origin match
- Repeated confirmed local ordinals return no records and make no request
- Lost or invalid start acknowledgements never enable recovery
- Every observed non-200 status stops recovery, including interrupted or malformed error bodies
- Invalid identity, metadata, media type, encoding, or byte limits stop without retry
- Original deadlines do not reset; delayed bodies are stopped between chunks
- Explicit cancellation has one attempt and uses only the acknowledged next sequence
- Concurrent local operations reject without a second mutation
- Failure or interruption invalidates the generation without speculative cleanup
- Application references to owner credentials and input bytes are dropped on terminal outcomes

Nine synthetic CPU integration cases combine actual routers, receipts, runner, and client.
They lose a sensor, prediction-emitting progress, or finish reply after acceptance.
Each boundary uses a transport exception, partial body, and malformed JSON case.
Every case makes 77 HTTP requests for 76 source events, with only 76 runner calls.
The client releases two predictions, one skipped epoch, and matching terminal integrity exactly as direct execution.
Repeated confirmed calls add neither records nor requests.
Only random-weight CPU fixtures are loaded. The client observer is forbidden from loading weights or verifying its own runtime.

This is synthetic client/server evidence. It is not a frozen-model operator audit or a real-network fault measurement.
No fixed model, dataset, final-test observation, training, GPU, external service, or Docker operation is used.
The old replay clients, configurations, report formats, and server implementation remain unchanged.
The raw transport adds an exact-byte metadata method; its legacy request API remains single-send.
The local JUnit file is `artifacts/client-recovery-2026-12-15/synthetic-tests.xml`.

See the [client guide](../../bounded-client-recovery.md) for reproduction, deadline limits, and consumer-delivery semantics.
Next: prepare fresh operator evidence with matching source-runtime packaging and explicit recovery counters.
