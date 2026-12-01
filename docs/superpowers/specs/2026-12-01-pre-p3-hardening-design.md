# Pre-P3 Serving Hardening Design

**Status:** Approved by the project owner on 2026-12-01. Execution is six ordered local commits, one per step.

## Intent

Make the existing local Egyptian Arabic ticket service single-sourced, traceable, measurable, and robust before P3. Establish a concurrency-1 CPU reference without claiming a speedup. Scaffold one-row scheduler state and cache retirement without implementing real batching.

## Goals and non-goals

Goals are the six steps in the supplied pre-P3 request: runtime caps and packaged prompt identity; explicit prompt wording and finite-output constrained decoding; opt-in logit collection and precise timing/environment definitions; the specified repeated benchmark; a behavior-preserving single-row step scheduler; and admission, stream, cancellation, deadline, logging, and configuration robustness.

Non-goals: actual static or continuous batching, multiple simultaneously decoding rows, quantization, LoRA or Multi-LoRA, dependencies or lockfile changes, model revision/policy-label/dataset changes, quality or production-readiness claims, historical-result regeneration, pushes, or publication. Existing files under `artifacts/public/` are immutable evidence; all new evidence has new versioned names.

## Approach

The owner selected the prescribed six-step sequence. Alternatives were rejected: restructuring the scheduler before fixing identity and timing would mix behavioral and structural evidence; folding robustness into every step would obscure the cause of regressions; and reducing the benchmark matrix would contradict the requested baseline.

Each step uses focused regression tests, then the full `.venv/Scripts/python -m pytest -q` suite and these three validators:

```powershell
.venv/Scripts/python -m evaluation.validate_policy data/policy_cases.json
.venv/Scripts/python -m evaluation.validate_dataset data/development-v1.draft.json --manifest artifacts/public/development-manifest-v1.json
.venv/Scripts/python -m evaluation.validate_contract configs/evaluation-v1.yaml
```

Record every actual command and result in `docs/evidence.md`; a failure is recorded and fixed before that step's commit. Use the locked virtual environment and no new dependency. Commit locally with the required attribution, never push. The approved design and execution plan are included in Step 1 rather than creating a seventh commit.

## Step 1 — Runtime and packaged prompt identity

`configs/runtime-v1.yaml` exclusively defines `max_prompt_tokens=768`, `max_output_tokens=64`, and `max_input_characters=500`. `TriageRequest` and `DecodeConfig` retain only type/positivity constraints, not a competing upper cap. The loaded runtime validates request limits; runtime configuration is loaded once per app/worker startup. Character-length rejection must occur before tokenization, with the configured value rather than a duplicated literal.

Create `src/egy_ticket_serving/prompts.py`. Move the two system strings, strict JSON parsers, review decision/output models, and prompt rendering there; `evaluation` imports those public definitions. Few-shot message construction follows `run_prompt_baselines.build_prompt_messages` exactly: examples from reviewed train `dev_train_001` through `dev_train_004`, in order, followed by `Classify this ticket:` and the input. Selection, train-only and review-status checks remain in evaluation's dataset-specific helpers; packaged prompt code receives already selected demonstrations.

Runtime selects `prompt_candidate: zero_shot | few_shot` and loads the reviewed dataset and fixed demonstration IDs only for few-shot startup. `/v1/versions` reports the selected candidate, separate routing/urgency system SHA-256 values, parser version `review-reason-v2`, policy version, runtime caps, attention implementation, Torch thread/version, and Transformers version. `completed` includes candidate, the active task's system SHA-256, parser version, and policy version.

Measure each task's rendered few-shot prompt length with the pinned tokenizer using the four fixed demonstrations and the canonical 500-character ticket used for the runtime cap check, explaining that fixture. Also record a representative development-ticket prompt length; do not claim a fixed few-shot length independent of ticket content. Update current documentation that describes the old 256-token runtime limit; do not rewrite historical evidence to imply old runs used 768.

## Step 2 — Explicit finite output constraints

Replace the ambiguous phrase "empty string" with an explicit JSON `""` requirement and the four exact nonempty reasons. Include one compact valid routing example and one compact valid urgency example in the respective system prompts. Recompute both SHA-256 pins and all prompt-identity tests/docs. Preserve `review-reason-v2` as the parser version because the strict parser does not change; preserve the frozen API policy and labels.

Create `engine/constraints.py` without dependencies. From the existing `RoutingLabel`, `UrgencyLabel`, and `ReviewReason` enums, enumerate only consistent outputs: each label with `needs_review=false` and `review_reason=""`, or `true` and exactly one nonempty reason. Canonical serialization is UTF-8 JSON, `ensure_ascii=False`, compact separators, stable task-key/`needs_review`/`review_reason` order. Tokenize each candidate with `add_special_tokens=False`; build a prefix trie of token IDs. At each step, allow trie children, and allow either pinned EOS only when a candidate is complete. When no candidate was selected in the prefill forward (for example a same-step immediate EOS boundary), verify the documented zero-token behavior explicitly; do not assume all candidate selections come from a decode forward. Mask disallowed scores to negative infinity on device without CPU logit copies. Expose the same optional processor on `decode_cached`; adapt it to Transformers `generate` for the prompt comparison without adding a dependency. Fail startup on empty/dead-end vocabulary coverage or any canonical output exceeding the active output cap.

Worker construction builds one constraint per task at startup when `constrained_decoding: true`; the checked-in runtime explicitly enables it for all serving. Existing worker tests deliberately construct unconstrained test workers (or use a compatible stub) without changing their behavioral assertions; Step 5 preserves their existing behavior and separately proves real-model one-row parity. The measured maximum canonical output is 19 tokens; 24 permits every candidate plus EOS. Step 1's runtime maximum is 64, and Step 2 intentionally replaces that same runtime setting with 24 for both tasks. The API retains a request cap within that runtime maximum; it is not a separate 64-token allowance. The constrained processor is authoritative and guarantees a nonempty child set until a complete candidate; no valid candidate continuation is ever discarded. If an invalid continuation nevertheless occurs, raise a controlled constraint error and terminal error rather than relabeling a partial candidate as valid. Unconstrained output may still complete with `valid_json=false`.

Extend `evaluation/run_prompt_baselines.py` in place with an explicit constrained-mode flag/config path; its existing default historical comparison behavior remains reproducible under new output paths. Run the 20-case smoke and the fixed 80-record prompt comparison only into new versioned artifacts (`smoke-v2.jsonl`, `prompt-validation-v2.json`, and `prompt-validation-v2.jsonl`). Report the preserved baseline valid count and the new actual valid count, separately for zero/few-shot and routing/urgency, plus raw-output/parse failures. Do not present this as a task-quality claim.

## Step 3 — Measurement contract

Add `collect_logits: bool=False` to `decode_cached`; `TokenStep.logits` is populated only when true. The parity runner explicitly passes true; the serving path uses false. Preserve the full-context oracle and its tests.

Time prefill only around the actual prompt-forward call, excluding input validation, cache construction, position tensors, and post-forward extraction. `queue_seconds = started_at - accepted_at` at prefill and completion. The worker owns request-level timing: `total_seconds` spans acceptance through the terminal event, including queueing, not merely decoding, and `ttft_seconds` spans acceptance through the first visible sampled token. `DecodeTrace.ttft_seconds` and `total_decode_seconds` remain explicitly decode-relative for parity/cache-mechanics evidence; the stream must not copy them as request timing. Define the zero-visible-token/EOS stream case as null. Document these four request clocks and the distinct trace clocks in `docs/generation-results.md`.

Add `attn_implementation: eager` and a positive `torch_num_threads` to runtime and prompt configuration. Apply `torch.set_num_threads` before model operations in every model-running entry point. Load model/tokenizer through packaged configuration/preflight helpers instead of server imports from `evaluation`. Record both settings in the new `artifacts/public/environment-v1.json` snapshot; preserve the original `environment.json`. `/v1/versions` reads the actual loaded implementation and thread/version values. Align evaluation and serving attention and thread settings; document that previously preserved numbers used a different library default.

## Step 4 — Baseline benchmark

Implement `evaluation/run_benchmark.py` against the unchanged `configs/workloads-v1.yaml` grid: prompt lengths 32/128/256, output budgets 8/32/64, concurrency 1/2/4/8, five repetitions. Each parent invocation performs only one requested `(prompt_length, output_budget, concurrency)` configuration, and the parent launcher starts a separate child process per configuration (36 processes, five repetitions each); a parent that tries to claim the entire matrix in one process fails the configuration gate. Each child loads a real local worker/model and uses an in-process client with thread-based concurrent submission. Run all 36 cells, starting with concurrency 1 so the P3 reference exists if a later cell is interrupted. Completion means every cell has all five repetitions and is included in the aggregate; no elapsed-time-based shortcut is permitted. Cold start is measured separately; warmup/repetition order alternates deterministically, with the order recorded. Synchronous queued requests must finish before the next repetition; the existing single active slot means concurrency is offered load, not parallel generation.

Use reproducible synthetic token-based user turns of the requested lengths; include rendered chat/tokenizer overhead in the accounting and never exceed the 768-token cap. Record both requested user-turn tokens and actual rendered prompt tokens. Alternate `(prompt_length, output_budget)` ordering across repetitions within each child, and reverse it on odd repetitions; concurrency remains fixed for that process. Record request ID, actual prompt tokens, generated tokens, queue/prefill/TTFT/total wall seconds, and stop reason. Aggregate count, p50/p95/p99, generated tokens/s, completed requests/s, RSS, thread count, model/config/prompt/parser hashes, errors, and the exact method definitions. Requests/s is over measured offered-load elapsed time; tokens/s is aggregate generated tokens divided by that same elapsed time, with the definition stated. No inference speedup is calculated.

Write new `artifacts/public/benchmark-raw-v1.jsonl` and `artifacts/public/benchmark-aggregate-v1.json` (with separately named cold-start evidence if needed), and `docs/benchmark-results.md`. Label all results single-machine CPU observations, **not a speedup claim**. Concurrency 1 is P3's before reference; do not compare P3 performance in this pass. If the requested full matrix is not run to completion, record the pass as blocked rather than silently shortening it.

## Step 5 — One-row scheduler scaffold

Add `engine/batch.py` with `BatchState`: shared `DynamicCache`, per-row request ID/logical length/occupancy, and `max_batch_tokens`. The worker moves from one `_decode` owning a request to explicit admission, prefill of new rows, one forward per scheduler step, per-row sampling/emission, and retirement/compaction. With `max_batch_rows=1`, admission cannot overlap active generation; it is a state-machine refactor, not batching.

Use `select_cache_rows` for retirement/compaction, including the remaining-row case; do not manipulate private cache tensors. Preserve exact six-case token sequences/stop reasons and SSE ordering. Existing `tests/test_worker.py`, `test_api.py`, and `test_api_streaming.py` remain unchanged; new tests cover the scheduler.

`RuntimeConfig.active_slots` becomes an integer 1..4, with `max_batch_rows=1` and `max_batch_tokens` explicitly bounding this pass. The checked-in value remains 1; values above 1 are schema-valid future capacity declarations only, and startup explicitly rejects `active_slots > max_batch_rows` in this pass rather than silently enabling multiple rows. Readiness exposes queue depth, active requests, and max batch tokens. `max_batch_tokens` counts actual rendered prompt tokens plus requested output budget across admitted active and queued requests (so queueing cannot overcommit the future context window); reject an addition that exceeds it with `context_budget_exceeded`, while `queue_full` remains distinct. A single overlong prompt still reports `prompt_too_long` first. Set the runtime budget to permit the documented queue while testing a small-budget rejection fixture. No multi-row execution is enabled.

## Step 6 — Robustness

Move admission-code HTTP status mapping beside `AdmissionError`, keyed by the code literal, with a 500 fallback property. Cancellation of an unknown/terminal ID returns 404 with `{"error":{"code":"unknown_request","message":...}}`, not FastAPI's `detail` shape.

Bound each request event queue. Policy: a bounded nonblocking producer that reaches its timeout cancels the request and emits terminal `error_code=client_too_slow` when possible; closure/cancellation must never leave a producer blocked. Keep terminal events available to a slow reader, make close idempotent, and preserve reader cleanup and exactly-one-terminal semantics. Document queue capacity and timeout in runtime configuration and tests.

Add a positive runtime `deadline_seconds`; check it while pending, immediately before prefill, and between forwards. Terminal error is `deadline_exceeded`, with request timing and no partial valid JSON. The worker's blocking event iterator uses a heartbeat wait timeout and yields the literal `: heartbeat\n\n` comment only while `started_at is None`; `app.py` passes comment strings through unchanged and encodes actual StreamEvents normally. Heartbeats stop when prefill starts, do not invent StreamEvents, and do not change token sequence numbers. Check cancellation immediately before and inside prefill boundaries, before and after the longest forward; never interrupt PyTorch unsafely from another thread.

`submit()` starts/revalidates the worker before publishing request state or rolls back all published state on failure; no pending entry survives a worker-stopped failure. At terminal completion/cancellation/error emit one structured log record with request ID, task, candidate, queue/prefill/decode seconds, generated tokens, stop reason, and error code; never prompt text. `prompt_logging` remains false.

`create_app(worker, runtime_path, prompts_path)` and `load_runtime_worker(runtime_path, prompts_path=None)` accept explicit paths, validate the runtime once, and pass its immutable object/values into the worker and app. Only `main()` supplies source-checkout defaults computed from `Path(__file__).resolve().parents[3]`; missing paths fail with a clear `FileNotFoundError` naming the path. Packaged runtime does not import evaluation code. A bounded ASGI body-reading dependency/middleware buffers at most 8192 bytes, rejects the next byte without parsing JSON/Pydantic, and returns HTTP 413 with `error.code=payload_too_large`; chunked bodies are bounded too. This does not replace the configured character/token caps.

## Builder discretion

Test names, focused fixtures, internal helper structure, queue sizing within documented bounds, benchmark aggregation implementation, and exact prose layout are builder choices. Preserve public API/event field meanings except for the requested additions. Do not weaken existing assertions merely to accommodate a refactor; where a stated old cap intentionally changes, update the expectation and document why. Real-model checks use the pinned local snapshot and no remote code.
