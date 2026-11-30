# P2 Generation, KV Cache, and Streaming Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove full-context and KV-cached single-request greedy decoding against `generate`, then expose a bounded, cancellable local SSE service with observational timing.

**Architecture:** A small model-independent decoder owns prompt tensors, explicit mask-aware positions, greedy EOS, and per-token traces. A single model-owning worker serializes all model/cache access; FastAPI validates requests and forwards cancellation without touching cache. Tests use controlled model stubs and real pinned-model parity runs.

**Tech Stack:** Python 3.12, PyTorch 2.15.0, Transformers 5.24.1, Pydantic v2, FastAPI/Uvicorn (hash-locked), pytest/httpx.

**Spec:** `docs/superpowers/specs/2026-11-30-p2-generation-and-streaming-design.md`

## Global Constraints

- Pinned Qwen commit `7ae557604adf67be50417f59c2c2f167def9a775`, CPU FP32, `trust_remote_code=False`, Transformers 5.24.1, explicit greedy and EOS `[151645,151643]`.
- Runtime uses unchanged P0 zero-shot prompts and `max_prompt_tokens=256`; no few-shot selection or reviewed-train dependency.
- Cached path uses `cache=`/`DynamicCache(config=...)` and `.cache`, not legacy `past_key_values`; no hidden full recomputation labeled as cache.
- EOS is selected but not emitted as visible token content. Completed-with-invalid-JSON is distinct from model/transport error.
- P2 `active_slots=1`, bounded queue, no request deadline (deferred), no continuous batching, adapters, quantization, Jobs, publication, or test-set evaluation.
- Preserve P0/P1 artifacts. Raw API prompt logging is off by default. Timing is observational, not a speedup claim.

Before Task 1, create an isolated `p2/generation-streaming` branch from current local `main` P1 merge commit. Use the existing native project workspace as previously approved; do not push or add a remote.

## Review Focus

- Left-padding positions/attention differing from isolated decoding — explicit cumsum positions and real masks, with real-model parity in Task 2.
- EOS first-step and both EOS IDs — stub and pinned-model boundaries in Tasks 1 and 3.
- Output cap, empty input, malformed masks — preflight validation tests in Task 1.
- Cancellation/disconnect before and during worker execution — state/terminal-event tests in Task 4.
- Invalid model JSON incorrectly reported as transport error — separate `completed(valid_json=false, parsed=null)` in Task 4.

---

### Task 1: Full-context greedy decoding oracle

**Files:**
- Create: `src/egy_ticket_serving/engine/__init__.py`, `src/egy_ticket_serving/engine/generation.py`
- Test: `tests/test_generation.py`

**Interfaces:**
- `DecodeConfig`: `max_new_tokens: int = 64`, `eos_token_ids: tuple[int,int] = (151645,151643)`, `pad_token_id: int = 151643`.
- `TokenStep`: `token_id: int`, `sequence: int`, `elapsed_seconds: float`, `logits: torch.Tensor | None`.
- `DecodeTrace`: `token_ids: list[int]`, `steps: list[TokenStep]`, `forward_count: int`, `stop_reason: str`.
- `decode_full_context(model, input_ids, attention_mask, config: DecodeConfig) -> DecodeTrace`.

- [ ] **Step 1: Write failing decoder tests**

Use a real small deterministic model stub whose logits select tokens by prefix length. Assert each selected token is fed into the next full-context forward, `use_cache=False`, last-position logits only, exact output cap, first-step EOS gives empty output, both EOS IDs stop without visible EOS, and invalid dimensions/empty sequences/mask mismatch/output bounds fail before forward.

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv\Scripts\python -m pytest tests/test_generation.py -v`
Expected: FAIL because the engine module does not exist.

- [ ] **Step 3: Implement full-context greedy decoding**

Validate tensors and mask, append selected IDs, select argmax at each row's last real position, stop on EOS without emitting it, and record timing/forward counts. Use `torch.inference_mode()` and `logits_to_keep=1` if supported by the installed model. Do not call `generate` inside the educational decoder.

- [ ] **Step 4: Run tests and commit**

```powershell
.venv\Scripts\python -m pytest tests/test_generation.py -v
git add src/egy_ticket_serving/engine tests/test_generation.py
git commit -m "feat: add full-context greedy decoder"
```

### Task 2: KV prefill/decode and mask-aware positions

**Files:**
- Create: `src/egy_ticket_serving/engine/cache.py`, `src/egy_ticket_serving/engine/cached.py`
- Modify: `src/egy_ticket_serving/engine/generation.py` only for shared trace/config use
- Test: `tests/test_cached_generation.py`

**Interfaces:**
- `prefill(model, input_ids, attention_mask) -> CacheState`: prompt forward once with `cache=DynamicCache(config=model.config)` and `.cache`.
- `decode_cached(model, input_ids, attention_mask, config: DecodeConfig) -> DecodeTrace`: prefill then one real token per step.
- `CacheState`: cache, running attention mask, logical position per row; no global cross-request state.
- `select_cache_rows(cache, indices: torch.Tensor)` uses public `batch_select_indices` only for row-selection tests, not merging.

- [ ] **Step 1: Write failing cache/position tests**

Assert prefill passes `position_ids=mask.cumsum(-1)-1`, next-step mask appends ones, and next logical position is `mask.sum(-1)-1` rather than physical cache length. Test `[pad,pad,A,B]` and unequal left-padded rows against isolated stub outputs, both EOS IDs, first-step EOS, cap, and actual cache object returned by `.cache`. Test public row selection preserves selected cache rows without tensor surgery.

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv\Scripts\python -m pytest tests/test_cached_generation.py -v`
Expected: FAIL because cached decoding/cache helpers do not exist.

- [ ] **Step 3: Implement pinned cached decoder**

Use installed `DynamicCache(config=model.config)` and `cache=` with explicit `use_cache=True`; retrieve `outputs.cache`. Append mask ones for new real tokens, keep physical widths aligned, compute mask-aware logical positions, and select only real last-position logits. Preserve per-request cache ownership and release it on completion/error. Do not merge caches or add scheduler behavior.

- [ ] **Step 4: Run tests and commit**

```powershell
.venv\Scripts\python -m pytest tests/test_generation.py tests/test_cached_generation.py -v
git add src/egy_ticket_serving/engine tests/test_generation.py tests/test_cached_generation.py
git commit -m "feat: add cached prefill and decode"
```

### Task 3: Real pinned-model parity and observational timing

**Files:**
- Create: `evaluation/check_generation_parity.py`, `configs/generation-parity-v1.yaml`
- Create: `artifacts/public/generation-parity-v1.json`
- Create: `docs/generation-results.md`
- Test: `tests/test_generation_parity.py`

**Interfaces:**
- Consumes: full-context and cached decoders, model manifest, P0 prompt identity.
- Produces: per-case token sequences, stop reason, forward counts, prefill/TTFT/inter-token/total timings, last-logit max absolute difference, sampled RSS where available.

- [ ] **Step 1: Write failing parity evidence tests**

Assert the runner compares full-context, cached, and `generate` with identical inputs and explicit `do_sample=False`, both EOS IDs, and no sampling parameters. Assert output includes model/tokenizer/template hashes, environment/package versions, `trust_remote_code=false`, timing units, and no raw test data. Test short synthetic prompt fixtures, output caps, and failure records.

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv\Scripts\python -m pytest tests/test_generation_parity.py -v`
Expected: FAIL because parity runner does not exist.

- [ ] **Step 3: Implement and run pinned-model comparison**

Load the exact local pinned tokenizer/model with the existing preflight. Use unchanged P0 zero-shot prompts on a small set of original development prompts; no frozen-test records. Run full-context, cached, and `generate` for token caps including first-step stubs and real generation. Measure separate cold load, prefill, TTFT, inter-token and total wall times, forward counts, and sampled RSS. Preserve negative results/tie differences.

- [ ] **Step 4: Verify and document**

Run:
```powershell
.venv\Scripts\python -m pytest tests/test_generation.py tests/test_cached_generation.py tests/test_generation_parity.py -v
.venv\Scripts\python -m evaluation.check_generation_parity --config configs/generation-parity-v1.yaml --output artifacts/public/generation-parity-v1.json
```
Expected: explicit sequence parity or documented mismatch with finite-logit tolerance; no speedup claim. Include actual commands/results in `docs/generation-results.md`.

- [ ] **Step 5: Commit**

```bash
git add evaluation/check_generation_parity.py configs/generation-parity-v1.yaml artifacts/public/generation-parity-v1.json docs/generation-results.md tests/test_generation_parity.py
git commit -m "test: record cached generation parity and timing"
```

### Task 4: Bounded single-worker SSE and cancellation

**Files:**
- Modify: `requirements-dev.in`, `requirements-dev.lock`, `pyproject.toml`, `configs/runtime-v1.yaml`
- Create: `src/egy_ticket_serving/contracts/api.py`, `src/egy_ticket_serving/server/__init__.py`, `src/egy_ticket_serving/server/app.py`, `src/egy_ticket_serving/server/worker.py`
- Test: `tests/test_api.py`, `tests/test_worker.py`

**Interfaces:**
- Request: `request_id?`, `text`, `task`, `adapter_id`, `max_output_tokens`, `policy_version`; base only, explicit task, `1..500` trimmed characters, `1..64` output, `1.0.0` policy.
- Events: `accepted`, `prefill_started`, `token`, `completed`, `cancelled`, `error`; one terminal event. `completed` includes `raw_text`, `parsed|null`, `valid_json`, token count/timing.
- Worker: bounded pending queue, `active_slots=1`, model-owned decode and cache lifecycle, cancellation events checked between forwards.
- Endpoints: `POST /v1/triage:stream`, `POST /v1/requests/{id}:cancel`, `GET /healthz`, `GET /readyz`, `GET /v1/versions`.

- [ ] **Step 1: Write failing API/worker tests**

Reject empty/control text, >500 characters, >256 prompt tokens, bad task/adapter/policy/output caps, duplicate active ID, and full queue before forward. Assert streaming order/one terminal event, token IDs/text-safe deltas/sequence numbers, invalid JSON completes with `valid_json=false` and `parsed=null`, explicit cancellation before and during decode, disconnect, model error, and cleanup. No wall-clock deadline in P2.

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv\Scripts\python -m pytest tests/test_api.py tests/test_worker.py -v`
Expected: FAIL because API/worker contracts do not exist.

- [ ] **Step 3: Pin FastAPI/Uvicorn and implement single worker**

Add server/test HTTP dependencies to the dev lock with hashes. Use a single model-owning worker thread and bounded pending queue; API only validates/enqueues/cancels. Keep one cache per request, emit exactly one terminal event, release resources in `finally`, and never log prompts by default. Do not implement continuous scheduling or hidden two-task orchestration.

- [ ] **Step 4: Verify service behavior and commit**

```powershell
.venv\Scripts\python -m pytest tests/test_api.py tests/test_worker.py -v
.venv\Scripts\python -m pytest -q
git add requirements-dev.in requirements-dev.lock pyproject.toml configs/runtime-v1.yaml src/egy_ticket_serving/contracts/api.py src/egy_ticket_serving/server tests/test_api.py tests/test_worker.py
git commit -m "feat: add bounded streaming generation API"
```

### Task 5: P2 documentation and completion gate

**Files:**
- Modify: `docs/evidence.md`, `docs/commands.md`, `docs/generation-results.md`, `README.md`
- Test: `tests/test_generation_evidence.py`

- [ ] **Step 1: Write failing evidence tests**

Assert evidence links only existing artifacts, distinguishes full-context/cached/streaming status from P3, and preserves P1 weak-quality findings. Assert no unsupported cache-speedup or production-readiness claims.

- [ ] **Step 2: Run full suite and validators**

Run full tests, all three validators, and a local health/readiness check using the test app without external deployment. Confirm no test-data prompts in logs and no modifications to historical P0/P1 outputs.

- [ ] **Step 3: Document actual evidence and commit**

Record exact test counts, real-model parity/tie tolerance, timing observations, queue/cancellation behavior, and remaining P3 gates. Commit only after verification:

```bash
git add docs/evidence.md docs/commands.md docs/generation-results.md README.md tests/test_generation_evidence.py
git commit -m "docs: record P2 generation and streaming evidence"
```

## Completion gate

P2 requires real pinned-model full-context/cached/`generate` comparison, boundary and padding tests, bounded streaming/cancellation evidence, and documented observational timing. Any parity failure remains visible. P3 separately implements static batches, token-step scheduling, cache merge/compaction, and fairness; P2 does not claim them.
