# Queue-full and pending-cancellation test

## Intent

Verify bounded admission and cancellation of a pending request together, using a deterministic fake model rather than the pinned model or HTTP.

## Approach

Add one focused test to `tests/test_worker.py`. A blocking fake model holds request one in its first forward. With `queue_capacity=1`, request two waits pending and request three is rejected with `AdmissionError` whose `code == "queue_full"`. Cancel request two before releasing request one, then assert its stream ends in `cancelled`, has no `prefill_started`, and the fake model records only request one's two forwards (prefill and its one-token generation step). Release request one and close the worker to avoid leaked threads or blocked forwards.

The existing API test already covers HTTP 429 mapping. The existing worker tests cover rejection and early cancellation separately; this test covers their interaction without changing production behavior or adding abstractions.

## Verification

Run the new test before production changes to establish its behavior, then run the worker/API tests and the full suite. Report failures rather than weakening assertions.
