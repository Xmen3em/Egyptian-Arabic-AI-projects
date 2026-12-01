# Queue-full and pending-cancellation test Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove that the third request is rejected with `queue_full` and a cancelled pending request never enters decode.

**Architecture:** Extend the existing deterministic worker tests, reusing `BlockingWorkerModel` to hold the active request. Drive `GenerationWorker` directly and assert admission error identity, terminal event order, and fake-model call counts. No production changes are planned.

**Tech Stack:** Python 3.12, pytest, threading events, existing worker test doubles.

**Spec:** `docs/superpowers/specs/2026-12-01-queue-full-and-pending-cancellation-test-design.md`

## Global Constraints

Use a fake model and a single worker with `queue_capacity=1`. Always release the blocking model and close the worker, including when assertions fail. Do not weaken existing assertions or use sleeps for synchronization.

## Review Focus

- The queue-full error must expose `code="queue_full"` rather than matching only its message.
- A pending request must emit `cancelled` without `prefill_started`.
- No fake-model forward may be attributed to the cancelled request.
- Worker shutdown must not hang or leave a second request running.

---

### Task 1: Combined admission and cancellation regression test

**Files:**
- Modify: `tests/test_worker.py`
- Test: `tests/test_worker.py`

**Interfaces:**
- Consumes: `worker(model, capacity=1)`, `request(request_id)`, `BlockingWorkerModel.started/release`, `GenerationWorker.cancel(request_id)`, and `AdmissionError.code`.
- Produces: `test_full_queue_rejects_third_request_and_cancelled_pending_request_skips_decode`.

- [ ] **Step 1: Write the test**

Import `AdmissionError`. Block request `one` at its first model call, submit `two`, and assert `three` raises `AdmissionError` with `queue_full`. Assert no model call has completed. Cancel `two`, assert its events are exactly `accepted` then `cancelled`, and start a bounded pending-queue drain. Release `one` and close in `finally`; join the drainer there so the still-blocked first request cannot deadlock the test. Assert the exact two request-one forward shapes (prefill and its one-token generation step), no `prefill_started` for `two`, and `two.started_at is None`.

- [ ] **Step 2: Run the focused test**

Run: `.venv/Scripts/python.exe -m pytest tests/test_worker.py::test_full_queue_rejects_third_request_and_cancelled_pending_request_skips_decode -q`
Expected: PASS if the current implementation already satisfies the contract. Since this is characterization rather than a production fix, do not introduce a production failure solely to create a red-green cycle.

- [ ] **Step 3: Verify no regressions**

Run: `.venv/Scripts/python.exe -m pytest tests/test_worker.py tests/test_api.py -q` followed by `.venv/Scripts/python.exe -m pytest -q`.
Expected: all tests pass. Report any failure by name.

- [ ] **Step 4: Leave the change uncommitted**

Show the focused diff and status. Commit only if separately requested.
