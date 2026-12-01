# KV-cache Mechanics Exercise Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce local correctness, mutation, and repeated-timing evidence that explains why KV caching changes tensor work per decode step.

**Architecture:** Keep production decoders unchanged. Add a process-local experiment runner using the existing parity identity checks and decoder functions, with per-forward instrumentation and a deliberate `_next_token` mutation confined to that process.

**Tech Stack:** Python 3.12, PyTorch/Transformers pinned model stack, Pydantic v2, YAML, pytest, JSON.

**Spec:** `docs/superpowers/specs/2026-12-01-kv-cache-mechanics-exercise-design.md`

## Global Constraints

- No production position-ID changes; mutation is process-local and preserved as failed evidence.
- Exact 20/200-token tensors, not shortened chat prompts; batch size one, FP32 CPU, eager attention, greedy decoding, eight new tokens.
- One unreported warmup per path, five measured repetitions, alternating order, every run's output/stop/parity preserved.
- No frozen-test inputs, prompt text in public reports, external uploads, Jobs, or spending.
- No speedup claim without correct repeated matched results; negative results remain visible.

## Review Focus

- Exact length versus valid-token counts: 20/200 physical and valid positions, with explicit fixture provenance.
- Early EOS: forward-count/timing interpretation must use actual output counts, not assume eight tokens.
- Mutation exception versus token mismatch: both are observable failed evidence, never hidden or forced.
- Timing order and correctness: every measured path pair must alternate and pass sequence/logit checks before a ratio is presented.

---

### Task 1: Experiment configuration and shape tracing

**Files:**
- Create: `configs/cache-mechanics-v1.yaml`
- Create: `evaluation/cache_mechanics.py`
- Test: `tests/test_cache_mechanics.py`

**Interfaces:**
- Consumes: `evaluation.check_generation_parity` identity helpers and `DecodeConfig`/`decode_cached`/`decode_full_context`.
- Produces: `trace_model_calls(model)` context manager; `forward_shapes` records and exact-length fixture construction for Task 2.

- [ ] **Step 1: Write failing tests**

Test that tracing a real tiny Qwen model records one prefill and one-token cached forwards with exact input/mask shapes, positions, cache flags, and durations. Test that the same tensor fixtures contain exactly 20 or 200 positions and valid tokens, and that the one-case YAML selects only `parity_billing` with eight new tokens.

- [ ] **Step 2: Run tests to verify RED**

Run: `.venv/Scripts/python -m pytest tests/test_cache_mechanics.py -q`
Expected: FAIL because the experiment module/config do not exist.

- [ ] **Step 3: Implement the smallest tracing/config surface**

Use `contextlib.contextmanager` to wrap `model.__call__` at the actual model boundary and restore it afterward. Record call order, shapes, positions, `use_cache`, and `perf_counter` duration. Validate the experiment config with Pydantic and exact literal identity fields. Construct original synthetic token-ID fixtures of exact requested lengths with all attention entries one; do not pad/truncate a rendered chat prompt and call it a 20-token prompt.

- [ ] **Step 4: Run focused tests**

Run: `.venv/Scripts/python -m pytest tests/test_cache_mechanics.py -q`
Expected: PASS with traced shapes matching actual tiny-model calls.

- [ ] **Step 5: Commit Task 1**

```bash
git add configs/cache-mechanics-v1.yaml evaluation/cache_mechanics.py tests/test_cache_mechanics.py
git commit -m "test: trace KV cache forward tensor shapes"
```

### Task 2: Parity and intentional mutation evidence

**Files:**
- Modify: `evaluation/cache_mechanics.py`
- Test: `tests/test_cache_mechanics.py`

**Interfaces:**
- Consumes: Task 1 tracing and existing `compare_generation_paths`.
- Produces: `physical_position_next_token` mutation and raw one-case/mutation records for Task 3 docs.

- [ ] **Step 1: Write failing mutation and one-case tests**

Test the physical-position mutation directly against a tiny real Qwen model with left padding. The existing cached decoder must match isolated decoding; the process-local mutation must produce a different position sequence and/or token sequence. Test that parity/mutation report functions return every forward shape, not only a count.

- [ ] **Step 2: Run tests to verify RED**

Run: `.venv/Scripts/python -m pytest tests/test_cache_mechanics.py -q`
Expected: FAIL because physical-position mutation/report assembly is absent.

- [ ] **Step 3: Implement isolated mutation and report commands**

Implement the exact physical-position formula from the spec in a runner-local replacement function. Restore the original function in `finally`. Run the one-case `parity_billing` parity command with forward tracing, then real padded/isolated mutation evidence. Save the observed failure/exception with positions and tensors. Keep production files unchanged.

- [ ] **Step 4: Verify unit tests and real-model commands**

Run: `.venv/Scripts/python -m pytest tests/test_cache_mechanics.py -q`
Expected: PASS. Then run:

```powershell
.venv/Scripts/python -m evaluation.cache_mechanics parity --config configs/cache-mechanics-v1.yaml --output artifacts/public/cache-mechanics-parity-v1.json
.venv/Scripts/python -m evaluation.cache_mechanics mutation --config configs/cache-mechanics-v1.yaml --output artifacts/public/cache-position-mutation-v1.json
```

Expected: one-case parity passes with forward-shape evidence. Mutation command reports observed mismatch/failure and exits nonzero after writing evidence; it must not claim success if no difference is detected.

- [ ] **Step 5: Commit Task 2 and observed artifacts**

```bash
git add evaluation/cache_mechanics.py tests/test_cache_mechanics.py artifacts/public/cache-mechanics-parity-v1.json artifacts/public/cache-position-mutation-v1.json
git commit -m "test: preserve cache position mutation evidence"
```

### Task 3: Repeated timing and evidence documentation

**Files:**
- Modify: `evaluation/cache_mechanics.py`
- Create: `docs/cache-mechanics.md`
- Modify: `README.md`, `docs/evidence.md`, `docs/commands.md`
- Test: `tests/test_cache_mechanics.py`, `tests/test_generation_evidence.py`

**Interfaces:**
- Consumes: exact-length fixtures and tracing from Task 1; parity/mutation evidence from Task 2.
- Produces: repeated timing JSON and documented measured/negative result.

- [ ] **Step 1: Write failing timing tests**

Test alternating full/cached order, one unreported warmup per path, five measured pairs, retained individual times, actual token counts/stop reasons, per-forward shapes, and median/observed-range summaries. Include a first-step-EOS stub and reject a timing summary whose compared paths produce different token IDs or stop reasons. Do not fake a speedup result.

- [ ] **Step 2: Run tests to verify RED**

Run: `.venv/Scripts/python -m pytest tests/test_cache_mechanics.py -q`
Expected: FAIL because repeated timing and summary validation are absent.

- [ ] **Step 3: Implement matched repeated measurement**

Warm each decoder once outside reported results. For five repetitions, alternate path order within each length; use identical tensor values for both paths. Preserve wall path totals and trace timings separately, plus parity checks and shapes. Calculate the full/cached median-total ratio and range only from successful comparisons. Stop after writing failed evidence if any pair fails correctness.

- [ ] **Step 4: Run tests and the real timing command**

Run: `.venv/Scripts/python -m pytest tests/test_cache_mechanics.py -q`
Expected: PASS. Then run:

```powershell
.venv/Scripts/python -m evaluation.cache_mechanics timing --config configs/cache-mechanics-v1.yaml --output artifacts/public/cache-timing-v1.json
```

Expected: exact 20/200 fixtures, one warmup per path, five alternating pairs, raw timings and actual median speedup or negative result; no fabricated ratio.

- [ ] **Step 5: Document and verify all results**

Transcribe the real timing values and per-forward shapes from JSON. Explain the invariant `attention_mask.sum(-1) - 1`, observed mutation failure, and why forward count alone does not measure compute. Link the report from README/evidence/commands. State whether the measured repeated result supports a local speedup claim. Run the full suite and validators; check all local documentation links and `git diff --check`.

- [ ] **Step 6: Commit Task 3**

```bash
git add evaluation/cache_mechanics.py tests/test_cache_mechanics.py tests/test_generation_evidence.py artifacts/public/cache-timing-v1.json docs/cache-mechanics.md README.md docs/evidence.md docs/commands.md
git commit -m "docs: measure KV cache tensor work and latency"
```
