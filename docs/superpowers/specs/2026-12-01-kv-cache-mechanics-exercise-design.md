# KV-cache mechanics exercise — design

**Status:** approved by the user with “ok”, 2026-12-01.

## Intent and scope

Run the requested local pre-P3 exercise on the existing pinned Qwen checkpoint: inspect one parity case with tensor shapes, deliberately break cached position-ID computation to test the padding invariant, and measure matched 20/200-token prompt workloads. Produce raw evidence and explain what the numbers do and do not establish. This does not start P3, change production model behavior, or publish/deploy anything.

## Approach and alternatives

- **Selected: a separate evaluation runner and versioned configs.** Keep production `src/` unchanged. The runner may replace `egy_ticket_serving.engine.cached._next_token` only in its own process for the mutation experiment. Store successful and intentionally failing results as distinct artifacts.
- **Edit the production position-ID line and revert it.** Directly matches a manual exercise but creates avoidable source/revert churn and risks accidentally retaining a broken decoder; rejected in favor of a process-local mutation.
- **Call only the existing parity runner once.** Provides correctness but no per-forward shapes or matched repeated timing; insufficient for the requested exercise.
- **Measure only once and call the ratio a benchmark.** Cannot distinguish warmup, ordering, or ordinary CPU variability; rejected.

## Contracts

1. Preserve the pinned model/revision, FP32 CPU, eager attention, greedy EOS settings, `trust_remote_code=False`, local-only loading, file/environment identity checks, and `logits_atol=rtol=0.0001`. The existing six-case parity runner stays the supported general parity command. A separate one-case exercise config uses `parity_billing` only.
2. Instrument **every actual model invocation** at the model-call boundary: path, call index, `input_ids.shape`, `attention_mask.shape`, `position_ids`, `use_cache`, elapsed wall time. Do not infer tensor size from `forward_count` alone. Store selected IDs and stop reason; do not add raw ticket text to the public report.
3. The intentional mutation uses `state.next_position = torch.full((state.attention_mask.shape[0],), state.attention_mask.shape[1] - 1, dtype=state.next_position.dtype)` instead of the correct mask sum. It applies only within the mutation runner. Test tiny-model behavior first with failing-first coverage, then run the real padded/isolated comparison. Preserve the observed outcome even if it is an exception rather than a token mismatch. Do not claim every model/input combination must fail.
4. For timing, use synthetic token sequences with **exactly 20 and 200 `input_ids` positions and 200/200 real attention-mask entries**. These are tensor-length fixtures, not shortened Qwen chat prompts; label them clearly. Use the same valid token IDs and input tensors in both paths, batch size one, eight new tokens, five measured repetitions after one unreported warmup per path, alternating full-context/cached order. Measure path-level wall time, prefill/TTFT/total from existing traces, per-forward shapes, outputs/stop reasons, and correctness for every run. `model.generate` is not included in the timing ranking because the exercise compares the two educational decoders.
5. Record individual full-context/cached elapsed times, ratios, median total times and median speedup (`full / cached`), observed minimum/maximum ratio, actual output counts, stop reasons, and sequence/logit parity. If every run reaches the output cap, count and describe eight forwards per path (one prefill plus seven one-token cached forwards versus eight increasingly wide full-context forwards). A first-step EOS invalidates that shape interpretation but remains visible in the raw evidence.

## Evidence and documentation

- Add `evaluation/cache_mechanics.py` and `configs/cache-mechanics-v1.yaml` with focused tests for shape recording, exact-length fixtures, intentional mutation, alternating order, and timing-result validation.
- Write raw one-case shape/parity, mutation, and repeated-timing JSON artifacts under `artifacts/public/`. Failed mutation evidence is not renamed to look successful.
- Add a concise `docs/cache-mechanics.md`, link it from the README, and include measured median speedup only if all compared runs pass the correctness gate. State the exact local environment and small workload; do not generalize to throughput, concurrency, quality, or production performance.
- If repeated cached runs are not faster, document that negative result and do not call it a speedup.

## Verification and finish

Run focused new tests, the complete suite, the one-case parity runner, mutation runner, and repeated timing runner. Recheck policy/dataset/evaluation validators and documentation links. Commit only locally on `experiment/kv-cache-mechanics` after verified results. Integration into `main` remains the user's separate choice. No Hugging Face Jobs, tokens, uploads, public repository, or public Space.
