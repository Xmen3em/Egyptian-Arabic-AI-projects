# Pre-P3 Serving Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the existing single-request service single-sourced, constrained, measurable, and robust, and establish its pre-P3 CPU baseline without implementing real batching.

**Architecture:** A packaged prompt/config layer supplies immutable identity and runtime bounds to a model-owning worker. Finite-output token constraints serve canonical JSON; a one-row batch state machine reuses the existing KV cache and emits the existing SSE contract. Evaluation processes measure real model execution; all historical artifacts remain untouched.

**Tech Stack:** Python 3.12, Pydantic v2, PyTorch 2.15.0, Transformers 5.24.1, FastAPI/Uvicorn, PyYAML, pytest/httpx; existing hash-locked dependencies only.

**Spec:** `docs/superpowers/specs/2026-12-01-pre-p3-hardening-design.md`

## Global Constraints

- No dependency additions, removals, or upgrades; do not edit `requirements-*.lock`. Use only the existing `.venv` and pinned model revision `7ae557604adf67be50417f59c2c2f167def9a775`.
- Never modify an existing file under `artifacts/public/`; never regenerate historical evidence. New evidence uses new versioned filenames.
- Do not change reviewed policy labels, `data/policy_cases.json`, or `data/development-v1.draft.json`.
- Implement Tasks 1–6 in order, one local commit each, with all four verification commands green immediately before each commit. Record the exact commands and actual output in `docs/evidence.md` in that step.
- No real static/continuous batching, quantization, LoRA, Multi-LoRA, push, publication, or speedup claim.
- Branch: local `pre-p3/serving-hardening`, already created from `1954919`. Include the approved design and this plan in Task 1's commit; no seventh planning commit.
- Use the exact virtual-environment commands below rather than an unverified global interpreter. The `python -m ...` spellings in the owner request are recorded as their `.venv/Scripts/python -m ...` equivalents.
- Use focused test-first cycles inside each task, but commit only once at the end of that task. Existing worker/API/streaming tests are not edited in Task 5; earlier intentional contract changes must preserve their behavior.

## File map

- `contracts/api.py`: runtime contract, request shape, admission/status mapping, and SSE schema only.
- `prompts.py`: packaged system prompts, prompt messages/rendering, strict parsing, and prompt identity constants.
- `runtime.py` (new): runtime/prompt YAML loading, reviewed demonstration selection, packaged model preflight/loading, and version metadata. No `evaluation` imports from the package.
- `engine/constraints.py`: canonical finite-output enumeration, tokenizer prefix trie, and `PrefixConstraintProcessor`.
- `engine/generation.py`: general decode config and decode-only traces.
- `engine/cached.py`: prefill-forward-only timing, optional logit collection, cancellation boundaries, and optional token constraints.
- `engine/batch.py`: single-row scheduler/cache state; no scheduler or API logic elsewhere.
- `server/worker.py`: admission, request clocks, one-row state-machine orchestration, bounded stream state, and structured terminal logging.
- `server/app.py`: explicit-path app construction, bounded request bodies, HTTP error envelope, and SSE transport.
- `evaluation/*`: pinned model comparisons and benchmark entry points; these import packaged runtime/prompt code, never the reverse.
- `tests/test_constraints.py`, `test_runtime_config.py`, `test_benchmark.py`, `test_batch.py`, `test_robustness.py`: new focused tests. Modify existing tests only for intentional new fields/caps/defaults; do not weaken assertions.

## Review Focus

1. **Constrained tokenization mismatches decoded text:** a token can be legal alone but combine with neighbors into different text. Test canonical output with the real tokenizer, round-trip every candidate, EOS-only-at-leaf, budget exhaustion, and adversarial logits in Task 2 Step 1.
2. **A slow or disconnected reader must not deadlock a model worker:** test bounded queue timeout, terminal error delivery, close while full, cancellation, and cleanup in Task 6 Step 1.
3. **Benchmark concurrency must not be reported as parallel generation:** assert one model-owning thread, all requested process-isolated cells/repetitions, actual offered-load elapsed denominators, and no speedup metric in Task 4 Step 1.
4. **Deadline/cancellation can race completion:** test queued expiry, immediately before prefill, during/after a blocked prefill, between forwards, and terminal-event precedence in Task 6 Step 1.
5. **Few-shot can silently exceed its cap or select an unreviewed record:** test rendered 500-character prompt measurement, exact ordered train IDs, review/split rejection, configured character limit before tokenization, and prompt-too-long rejection in Task 1 Step 1.

---

### Task 1: One runtime/prompt source of truth

**Files:**
- Create: `src/egy_ticket_serving/prompts.py`, `src/egy_ticket_serving/runtime.py`, `tests/test_runtime_config.py`.
- Modify: `configs/runtime-v1.yaml`, `configs/generation-parity-v1.yaml`, `configs/smoke-v1.yaml`, `contracts/api.py`, `engine/generation.py`, `server/app.py`, `server/worker.py`, `evaluation/smoke.py`, `evaluation/run_prompt_baselines.py`, `evaluation/check_generation_parity.py`, related tests and current docs.

**Interfaces:**
- Produces `RuntimeConfig`: `max_input_characters=500`, `max_output_tokens=64`, `max_prompt_tokens=768`, `prompt_candidate: Literal["zero_shot","few_shot"]`, `constrained_decoding: bool=False` (explicitly enabled in Task 2).
- Produces `render_prompt(tokenizer, task, text, demonstrations=())`, `build_prompt_messages(record, task, demonstrations, use_demonstrations)`, `ROUTING_SYSTEM`, `URGENCY_SYSTEM`, `PARSER_VERSION="review-reason-v2"`, `parse_routing`, `parse_urgency`, `RoutingOutput`, `UrgencyOutput`.
- Produces `load_runtime_worker(runtime_path: Path, prompts_path: Path) -> GenerationWorker` and `create_app(worker: GenerationWorker, runtime_path: Path, prompts_path: Path) -> FastAPI`; both accept explicit paths, and the app consumes the worker's already loaded runtime rather than reading the YAML again.
- `StreamEvent.completed` adds `prompt_candidate`, `prompt_sha256`, `parser_version`, `policy_version`; `/v1/versions` additionally reports both task SHA-256 values, both runtime caps, `attn_implementation`, `torch_num_threads`, `torch_version`, and `transformers_version`.
- `DecodeConfig.max_new_tokens` has `ge=1` but no hardcoded upper cap; `TriageRequest.max_output_tokens` likewise relies on the runtime maximum.

- [ ] **Step 1: Write failing identity, cap, and packaging tests**

In `tests/test_runtime_config.py`, load `configs/runtime-v1.yaml` and assert the three caps and candidate. Assert `GenerationParityConfig.max_prompt_tokens == 768`, a request of 65 tokens is accepted by the schema but rejected against a smaller test runtime, a configured 10-character request is rejected before the tokenizer is called, and 769 rendered prompt tokens yield `AdmissionError(code="prompt_too_long")`. Assert a package-only import (`python -I` with `src` and repo root for test inputs) does not import `evaluation` from `egy_ticket_serving.runtime`, `prompts`, `worker`, or `app`.

Assert exact `dev_train_001..004` few-shot selection, task-specific user turn equality with the old evaluation construction, and rejection of validation/draft demonstrations. Assert `completed` identity fields and all required versions fields. Assert a synthetic 500-character ticket's actual rendered few-shot length is measured and printed by a reusable measurement helper, not assumed to be constant.

- [ ] **Step 2: Run focused tests and verify failures**

Run `.venv/Scripts/python -m pytest tests/test_runtime_config.py tests/test_api.py tests/test_prompt_baselines.py -q`.
Expected: failures for missing runtime/prompt APIs, 768 cap, candidate selection, and identity fields; do not edit unrelated tests to hide them.

- [ ] **Step 3: Implement packaged prompts and runtime loading**

Move prompt definitions/rendering/parsers/models to `prompts.py`; leave `evaluation.smoke` importing and re-exporting them so existing smoke/prompt pins continue to resolve. Move the few-shot message construction without changing its text layout. Demonstration selection checks exactly the four reviewed train IDs against the unchanged reviewed dataset and active manifest.

Put YAML/model preflight/file-verification helpers in `runtime.py`; preserve full SHA-256 checks, local-only loading, `trust_remote_code=False`, CPU FP32, and fixed model ID/revision. Load runtime once and keep immutable config/identity on the worker. Pass explicit prompt/runtime paths in app/tests/CLI; in this task the CLI may resolve its source-root defaults, while app/library calls require paths. Remove the worker's `evaluation.smoke` import.

- [ ] **Step 4: Enforce configured bounds and trace identity**

Apply runtime character bounds before tokenization and prompt bounds after rendering. Validate output budget against the runtime in `submit` (or before `submit` in app) with the existing 422 `invalid_request` envelope. Keep positive-only generic Pydantic constraints. Use runtime for parity/smoke cap configuration so the three files agree at 768.

Report active candidate and task-specific system SHA-256 in completion metadata; versions returns separate `routing_system_sha256` and `urgency_system_sha256` (and a documented `prompt_sha256` object or active task identity without ambiguity). Include `parser_version=review-reason-v2`, runtime policy, max prompt/output, actual model attention implementation, and actual Torch thread/version plus Transformers version. Add no prompt text to logs or version metadata.

- [ ] **Step 5: Measure prompt length and document current behavior**

Run the pinned tokenizer measurement helper for routing and urgency with four demonstrations and a 500-character synthetic ticket, and a named representative development ticket. Record the actual token counts and fixture definition in `docs/generation-results.md` and the measured-max note in `docs/evidence.md`. Update README/current generation/streaming docs that state a current 256 runtime cap; retain historical evidence labels unchanged.

- [ ] **Step 6: Run the full gate, record results, and commit Task 1**

Run, in order, and capture the complete exit result:

```powershell
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m evaluation.validate_policy data/policy_cases.json
.venv/Scripts/python -m evaluation.validate_dataset data/development-v1.draft.json --manifest artifacts/public/development-manifest-v1.json
.venv/Scripts/python -m evaluation.validate_contract configs/evaluation-v1.yaml
```

Record all actual counts/results and the few-shot measurement in `docs/evidence.md`. Verify `git diff --name-only` contains no `artifacts/public/` file and no lockfile. Commit `feat: single-source runtime caps and prompt identity` with the required Co-Authored-By trailer.

### Task 2: Canonical JSON constrained decoding

**Files:**
- Create: `src/egy_ticket_serving/engine/constraints.py`, `tests/test_constraints.py`, new Step-2 public artifacts.
- Modify: `prompts.py`, `configs/prompts-v1.yaml`, `configs/runtime-v1.yaml`, `engine/cached.py`, `server/worker.py`, `evaluation/smoke.py`, `evaluation/run_prompt_baselines.py`, parity/prompt tests, `docs/baseline-results.md`, `docs/evidence.md`.

**Interfaces:**
- Produces `canonical_outputs(task: Literal["routing","urgency"]) -> list[str]`: compact JSON, stable key order, `ensure_ascii=False`, 25 routing and 15 urgency candidates.
- Produces `PrefixConstraintProcessor(tokenizer, task, eos_token_ids=(151645,151643))`, callable as `(input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor`; it tracks each row independently and supports the installed `LogitsProcessor` calling convention without depending on private Transformers internals.
- `decode_cached(..., collect_logits=False, logits_processor: Callable | None=None)` applies the processor before greedy selection, allows either EOS only at a complete leaf, and preserves visible-token EOS exclusion.
- Checked-in `constrained_decoding: true` and `max_output_tokens: 24`; maximum measured candidate length is 19 tokens, so 20 is the proven minimum including one EOS selection and 24 is the configured headroom.

- [ ] **Step 1: Write failing trie and prompt tests**

Enumerate every route/urgency × `needs_review` × consistent reason; reject false+nonempty and true+empty. Assert exactly 25/15 unique canonical strings and stable parse round trips. With the real pinned tokenizer, assert all 40 sequences decode exactly, the longest is 19 tokens, and every legal continuation keeps a valid prefix. With stub logits, assert arbitrary token 0 is disallowed at root, EOS is disallowed before a leaf and allowed at a leaf, scores remain on their input device, and two rows track independent prefixes. Assert unconstrained decoding retains prior behavior and constrained decoding forces the complete expected candidate under adversarial logits. Assert a too-small budget raises a controlled error rather than producing a completed valid response.

Assert prompt wording says JSON `""` for false, exactly the four reasons otherwise, and has one valid example per task; recompute SHA-256 expected values from the actual strings, not copied guesses. Verify the literal phrase `empty string` is gone and every identity check uses the packaged strings.

- [ ] **Step 2: Run focused tests and verify failures**

Run `.venv/Scripts/python -m pytest tests/test_constraints.py tests/test_cached_generation.py tests/test_prompt_baselines.py -q`.
Expected: missing constraint implementation and stale SHA/prompt assertions fail.

- [ ] **Step 3: Implement prompt corrections and token trie**

Replace only system-prompt wording, with one compact valid routing and urgency example respectively; keep model/policy/data unchanged. Recompute both SHA-256 values and update tests/docs/current identity errors. Keep parser version `review-reason-v2`.

Implement a node dictionary with `children: dict[int,node]` and `terminal: bool`. Tokenize each canonical candidate without special tokens and insert its IDs. On each call derive each row's already generated suffix from its configured prompt length, reject unknown/out-of-range rows, walk the trie, and set all disallowed scores to `torch.finfo(scores.dtype).min` in-place or with a same-device boolean mask; permit EOS only at a terminal node. Include a documented reset/new-request path for Transformers processor reuse. Never copy serving logits to CPU. If a corrupted prefix has no continuation, raise `ConstraintError` and surface a terminal error, never a valid completion.

- [ ] **Step 4: Wire cached decoding and real evaluation**

Apply the optional processor to the prefill logits and each one-token forward, before argmax/EOS. `TokenStep.logits` is still collected in this task as before; Task 3 changes its collection default. The worker constructs a constraint per task once at startup and passes a per-request tracker into its single request. Preserve existing unconstrained unit fixtures while the checked-in runtime is constrained.

Add an explicit constrained option to smoke and `run_prompt_baselines.py`; adapt the same processor to Transformers `generate`, setting 24 new tokens for constrained comparison and recording the flag. Do not modify the original comparison script's historical artifact or frozen datasets. Confirm every completed constrained output parses and has a valid enum reason.

- [ ] **Step 5: Run new real-model evidence and document counts**

Run the 20-case smoke to `artifacts/public/smoke-v2.jsonl`; run the 80-record prompt comparison to `artifacts/public/prompt-validation-v2.json` and `artifacts/public/prompt-validation-v2.jsonl`. Use the same reviewed data/candidate definitions with the new constrained flag and pinned environment. Inspect and summarize before/after `valid_json`: preserved baseline 21/80, plus actual new totals and per-candidate/task counts. Keep quality findings distinct from syntactic validity. If any completed stream has an out-of-enum reason, the task is not done.

- [ ] **Step 6: Full gate, evidence, and one commit**

Run the four commands from Task 1 Step 6. Record their exact results, real-model commands/results, artifact names, tokenizer maximum 19, runtime cap 24, and valid-count comparison. Verify no historical artifact changed. Commit `feat: constrain ticket outputs to canonical JSON` with the required trailer.

### Task 3: Exact timing and environment pinning

**Files:**
- Create: `artifacts/public/environment-v1.json`, new `artifacts/public/generation-parity-v5.json` (only after runner update), `tests/test_timing.py` if separation from cached tests helps.
- Modify: `configs/runtime-v1.yaml`, `configs/prompts-v1.yaml`, `runtime.py`, `engine/cached.py`, `server/worker.py`, `evaluation/check_generation_parity.py`, `evaluation/smoke.py`, `evaluation/run_prompt_baselines.py`, `evaluation/environment.py`, relevant tests, `docs/generation-results.md`, `docs/environment.md`, `docs/evidence.md`.

**Interfaces:**
- `decode_cached(..., collect_logits: bool=False)` sets `TokenStep.logits=None` unless true; parity always passes true.
- `prefill_seconds` covers only the actual prompt forward. `CacheState` construction/validation/positions and output extraction are outside it.
- `StreamEvent.queue_seconds = started_at - accepted_at`; stream `ttft_seconds = first visible token - accepted_at`; stream `total_seconds = terminal timestamp - accepted_at`; EOS with zero visible tokens gives null stream TTFT.
- `DecodeTrace.ttft_seconds` and `total_decode_seconds` remain decode-relative and are named/documented as such.
- Runtime/prompt config both declare `attn_implementation: eager` and the same positive `torch_num_threads`; all model-running entry points apply `torch.set_num_threads()` before model operations.

- [ ] **Step 1: Write failing timing/environment tests**

Instrument model calls and monkeypatched monotonic time so validation/cache allocation/position construction have measurable delays but do not enter `prefill_seconds`; only the forward does. Assert a serving decode has no logit clones (`TokenStep.logits is None`) and parity collection preserves tensors. Test queue delay is included in completed TTFT/total but not prefill; prefill and completed queue seconds are identical; completion total exceeds decode-only time; first-token EOS has null stream TTFT. Assert environment capture, versions, and actual loaded model agree on eager attention and configured thread count.

- [ ] **Step 2: Run focused tests and verify failures**

Run `.venv/Scripts/python -m pytest tests/test_cached_generation.py tests/test_generation_parity.py tests/test_worker.py tests/test_api.py -q` plus new timing tests.
Expected: missing `collect_logits`, incorrect clock boundaries, and absent environment fields fail.

- [ ] **Step 3: Implement measurement boundaries and shared execution settings**

Move perf-counter calls to bracket only the prefill `model(...)`; preserve positions and mask behavior. Clone no serving logits. Worker stores first-visible-token and terminal wall timestamps and computes request clocks independently of `DecodeTrace`. Preserve `DecodeTrace` decode-relative timing for cache-mechanics/parity reports.

Apply threads before loading/generating in runtime, smoke, baselines, parity, and future benchmark. Load with explicit eager everywhere. Extend `evaluation.environment` with a runtime/prompt path option and generate new `environment-v1.json`; preserve `environment.json`. `/v1/versions` reads actual thread/attention values rather than returning unverified constants.

- [ ] **Step 4: Run real parity and document timing contracts**

Run `check_generation_parity` to a new `generation-parity-v5.json`; require six exact matches, EOS and left-pad cases, and no model errors. Record its command/result. Document all four request clocks and the separate decode-relative trace fields in `docs/generation-results.md`; preserve v4 historical timing values. State explicitly that old preserved smoke/baselines used the library default attention whereas the new runs pin eager, without claiming a performance effect.

- [ ] **Step 5: Full gate, evidence, and one commit**

Run the four gate commands and record actual output. Commit `fix: make generation timing and environment measurable` with the required trailer.

### Task 4: Isolated-process CPU baseline benchmark

**Files:**
- Create: `evaluation/run_benchmark.py`, `tests/test_benchmark.py`, `artifacts/public/benchmark-raw-v1.jsonl`, `artifacts/public/benchmark-aggregate-v1.json`, optional `artifacts/public/benchmark-cold-start-v1.json`, `docs/benchmark-results.md`.
- Modify: benchmark/evidence docs only unless a measured defect requires a minimal documented fix (then rerun the affected evidence).

**Interfaces:**
- Child CLI accepts `--config configs/workloads-v1.yaml --runtime-config configs/runtime-v1.yaml --prompt-config configs/prompts-v1.yaml --prompt-length {32,128,256} --output-budget {8,32,64} --concurrency {1,2,4,8} --repetitions 5 --output <raw JSONL>`.
- Parent CLI accepts the grid config and raw/aggregate/cold-start output paths, starts exactly one child per 36 grid cells, runs concurrency 1 cells first, and refuses to aggregate incomplete results.
- Each raw row includes `request_id`, `prompt_tokens`, `requested_prompt_tokens`, `generated_tokens`, `queue_seconds`, `prefill_seconds`, `ttft_seconds`, `total_seconds`, `stop_reason`, repetition/concurrency/config IDs, and error fields.
- Aggregates define nearest-rank or linear percentile calculation explicitly, include p50/p95/p99, aggregate generated tokens / measured offered-load elapsed seconds, completed requests / same elapsed seconds, sampled RSS (not KV/peak memory), actual thread count, and all model/config/prompt/parser hashes.

- [ ] **Step 1: Write failing benchmark contract tests**

Use a fake child/client to test exact 36-cell grid and concurrency-1-first scheduling, separate cold load, five repetitions, alternating forward/reverse prompt-length and output-budget order, and one process per cell. Test concurrent in-process submission uses the required offered concurrency while the real worker remains single-slot. Assert reproducible user turns have requested token lengths before chat rendering, actual rendered prompt lengths are recorded, and all fit 768. Assert raw fields, identity hashes, thread/RSS, errors, and percentile/rate denominators. Reject partial grid aggregation and any `speedup` field/claim.

- [ ] **Step 2: Run tests and verify failures**

Run `.venv/Scripts/python -m pytest tests/test_benchmark.py -q`.
Expected: runner/module/contract missing.

- [ ] **Step 3: Implement benchmark parent and isolated child**

Construct deterministic token-ID user turns (no real customer text), render through the selected packaged prompt, and record actual token count. Use `fastapi.testclient.TestClient` in independent caller threads; submit all requests for a repetition together, wait for terminal SSE, and exclude no queue delay. Record one process cold load separately and discard identified warmup requests from measured aggregates. Alternation must be deterministic and persisted. Stream one raw row per completed/errored request and flush it. Fail if the supplied frozen grid/repetition count differs from requested values.

The parent uses `subprocess` with the current virtual-environment Python, explicit paths, and a fresh child per cell; it never loads the model itself. Aggregate only complete raw evidence, including all 36 cells and all repetitions. Use `psutil.Process().memory_info().rss`, labeled as sampled process RSS. Do not compute a speedup.

- [ ] **Step 4: Execute the complete matrix and write honest results**

Run the full 36-cell matrix, concurrency 1 first. If interrupted, preserve raw evidence and keep Task 4 uncommitted/blocked; do not rename a small sample as the requested matrix. Write `docs/benchmark-results.md` with exact reproduction commands, matrix completion, cold-start method, percentiles/rates/RSS and limitations. Include the sentence **“Single-machine CPU measurement; not a speedup claim.”** Concurrency 1 is the P3 before reference; do not claim a P3 improvement.

- [ ] **Step 5: Full gate, evidence, and one commit**

Run the four gate commands; record them and the actual benchmark totals/paths in evidence. Commit `test: establish pre-P3 CPU serving baseline` with the required trailer.

### Task 5: One-row scheduler and cache lifecycle

**Files:**
- Create: `src/egy_ticket_serving/engine/batch.py`, `tests/test_batch.py`, new `artifacts/public/single-row-parity-v1.json` evidence.
- Modify: `contracts/api.py`, `configs/runtime-v1.yaml`, `server/worker.py`, scheduler/versions/readiness tests, `docs/generation-results.md`, `docs/evidence.md`.
- Preserve unchanged: `tests/test_worker.py`, `tests/test_api.py`, `tests/test_api_streaming.py`.

**Interfaces:**
- `BatchState(max_batch_rows: int, max_batch_tokens: int)` owns one shared `DynamicCache`, per-row request ID/logical length/occupancy, and reservation accounting.
- Methods `admit(...)`, `prefill(...)`, `step(...)`, `sample(...)`, `emit(...)`, `retire(request_id)`/`compact()` make the state-machine phases explicit; they do not enable concurrent rows while `max_batch_rows=1`.
- `RuntimeConfig.active_slots: int = Field(ge=1,le=4)`, `max_batch_rows: Literal[1]`, positive `max_batch_tokens`, with startup rejection when `active_slots > max_batch_rows`. Runtime remains one active row.
- Readiness includes `queue_depth`, `active_requests`, and `max_batch_tokens`. Admission reserves rendered prompt + requested output tokens across active/queued requests; overflow returns `context_budget_exceeded`, queue capacity overflow returns `queue_full`.

- [ ] **Step 1: Write failing scheduler/cache lifecycle tests**

Assert one row per step, no second-row admission while occupied, explicit request/logical length accounting, prompt+output token reservation, and `context_budget_exceeded` for a single oversized context and cumulative overcommit. Instrument `select_cache_rows` to verify retirement invokes it, and compaction preserves the surviving row's cache/mask/logical position; empty/single-row transitions leave no stale cache reference. Assert readiness counters transition with admission/retirement and no queue/budget error calls the model. Assert existing SSE ordering/token identity and six-case cached token sequences/stop reasons remain exact.

- [ ] **Step 2: Run focused tests and verify failures**

Run `.venv/Scripts/python -m pytest tests/test_batch.py tests/test_cached_generation.py tests/test_worker.py -q`.
Expected: missing batch state and scheduler counters fail.

- [ ] **Step 3: Implement BatchState and worker phase loop**

Use public `DynamicCache` and `select_cache_rows(indices)` only; no private cache tensor manipulation. Split cached prefill/next-forward into reusable primitives without changing positions/EOS semantics. The worker admits pending rows, prefills new rows, performs one forward per step, samples/emits per row, retires finished rows and compacts. With max rows 1, each request completes before another prefill; no batching is added.

Reserve budgets atomically with `_pending` admission and release them on pending cancellation, completion, failure, close, and submit rollback. Keep the existing pending queue semantics/task_done behavior. Keep model/cache access on the worker thread. Retain Step 2 constraints and Step 3 clocks.

- [ ] **Step 4: Prove unchanged tests and real six-case parity**

Run the three existing test files unchanged and the full cached generation suite. Run a new one-row parity runner/report comparing `decode_cached` against worker-driven one-row state-machine outputs on the exact six generation-parity fixtures, unconstrained for sequence comparison, including EOS and left padding. Write `single-row-parity-v1.json` only after all six token sequences and stop reasons match. Record the actual command/result and explicitly state that max rows 1 is not batching.

- [ ] **Step 5: Full gate, evidence, and one commit**

Run the four gate commands and record actual results plus unchanged-test and parity evidence. Commit `refactor: scaffold single-row token scheduler` with the required trailer.

### Task 6: Admission, streaming, deadline, and startup robustness

**Files:**
- Modify: `contracts/api.py`, `configs/runtime-v1.yaml`, `server/worker.py`, `server/app.py`, `engine/cached.py`, `docs/generation-results.md`, `docs/commands.md`, `docs/evidence.md`.
- Create: `tests/test_robustness.py`; extend API/streaming tests only for new behavior (do not alter Task 5's proof files during that task).

**Interfaces:**
- `AdmissionError.status_code` uses a code-literal dictionary beside the exception with a 500 fallback. Cancel unknown/terminal returns 404 envelope with `code=unknown_request`.
- `event_queue_capacity` and `event_queue_timeout_seconds` are positive runtime values; producer timeout marks `client_too_slow`, terminates/cancels cleanly, and close never waits indefinitely. Terminal delivery policy is documented and tested.
- Positive `deadline_seconds`, positive `heartbeat_seconds`; deadline terminal `error_code=deadline_exceeded`; heartbeat is literal `: heartbeat\n\n` only while pending.
- One structured completion log has `request_id`, `task`, `prompt_candidate`, `queue_seconds`, `prefill_seconds`, `decode_seconds`, `generated_tokens`, `stop_reason`, `error_code`; never ticket/prompt text.
- `create_app`/`load_runtime_worker` explicit config paths fail with path-specific `FileNotFoundError`. Only `main()` computes source-checkout defaults via `Path(__file__).resolve().parents[3]`. Request bodies over 8192 bytes (including chunked) return 413 `payload_too_large` before JSON/Pydantic parsing.

- [ ] **Step 1: Write failing robustness tests**

Cover unknown admission code→500, unknown cancel envelope, bounded reader queue timeout→`client_too_slow`, close-while-full/no deadlock, terminal delivery and reader cleanup. Test queued/pre-prefill/between-forward deadline expiry, queued heartbeat comments without token sequence changes, cancellation before/inside/after blocked prefill, and deadline-vs-completion precedence. Monkeypatch worker start failure and assert no `_requests`, `_pending`, or budget entry survives. Capture logs and assert all required fields and absence of ticket text. Test missing explicit config path, body size 8192 vs 8193, and chunked overflow before validation.

- [ ] **Step 2: Run tests and verify failures**

Run `.venv/Scripts/python -m pytest tests/test_robustness.py tests/test_api_streaming.py tests/test_worker.py -q`.
Expected: absent mappings/bounds/deadlines/body guard/start rollback fail.

- [ ] **Step 3: Implement robust worker and transport behavior**

Move code→status mapping to `AdmissionError`; return a uniform error envelope for cancellation. Use bounded queues with nonindefinite producer waits and cancellation/close-aware wakeups; a slow consumer becomes `client_too_slow` without losing exactly-one-terminal semantics. Make cleanup idempotent and preserve consumed-event release.

Check deadline in pending scheduling, immediately before prefill, and between forwards; emit request-timed terminal error and never a partial valid JSON completion. Heartbeat waits occur only while queued and pass through app as comments, not StreamEvents. Check cancellation before and after the prefill forward and at existing forward boundaries; do not forcibly kill a Torch thread.

Start/revalidate worker before publishing a request, or roll back atomically on start failure. Log once in the terminal settlement path with no text. Pass explicit config paths throughout; use a small bounded ASGI body-reader/dependency that rejects Content-Length or accumulated chunks over 8192 before endpoint body parsing.

- [ ] **Step 4: Run regression and real streaming checks**

Run all worker/API/streaming/robustness/cached/batch tests. Run the real SSE smoke into `artifacts/public/streaming-real-smoke-v2.json`, verifying constrained completion, identity fields, no out-of-enum review reason, exactly one terminal, and text reconstruction. If the real smoke needs more than eight tokens for full JSON, update the request cap explicitly in the runner and explain the changed evidence rather than altering old v1 output.

- [ ] **Step 5: Final gate, acceptance review, and one commit**

Run the four gate commands one final time. Audit acceptance: all three validators; completed streams parse under constrained runtime; completed/version identity is complete; benchmark raw/aggregate and docs cover concurrency 1..8 with p50/p95 and the exact not-a-speedup label; one-row six-case parity; every item's actual evidence in `docs/evidence.md`; no artifact history, lockfile, policy, model, or dataset changes; exactly six local commits on the feature branch.

Commit `fix: harden streaming admission and request lifecycle` with the required trailer. Do not merge or push.

## Plan self-review

- Coverage: each numbered owner item maps to its same-numbered task; caps/identity/packaging in 1, wording/trie/evidence in 2, timing/logits/environment in 3, real benchmark in 4, one-row scheduler/budgets/readiness in 5, and robustness in 6.
- Types: worker owns runtime config and request clocks; engine owns decode-relative traces; constraints share tokenizer/EOS and canonical policy enums; explicit paths remain library arguments, CLI-only defaults.
- Review risks are pinned by Task 1 Step 1, Task 2 Step 1, Task 4 Step 1, Task 6 Step 1, and Task 6 Step 3. Real-model evidence is mandatory, not replaced by stubs.
- Task 5 deliberately does not change existing worker/API/streaming tests; it adds new tests and compares exact sequences. Earlier contract additions remain backward-compatible for those fixtures.
