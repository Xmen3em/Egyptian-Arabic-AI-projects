# Generation and KV-cache results

**Status:** local pinned-model development evidence, 2026-11-30. This is not a quality benchmark, throughput benchmark, or proof of production readiness. P1 task-quality findings remain weak and unchanged.

## Scope

Four original synthetic development prompts exercise `routing` and `urgency` with Egyptian Arabic and Arabizi inputs. They are not frozen-test records. The runtime uses the unchanged P0 zero-shot prompts, the pinned Qwen chat template, a 256-token prompt cap, and eight new tokens per request.

The comparison runs these paths sequentially in one process without a warmup:

1. `decode_full_context`: one forward over the full prompt and generated prefix per token, without a KV cache.
2. `decode_cached`: one prompt prefill, followed by one-token forwards using `DynamicCache`.
3. `model.generate`: the installed Transformers implementation, with identical input tensors and explicit greedy/EOS settings.

All three paths use mask-aware position IDs. The two custom paths retain every visible step's final logits for comparison. EOS is selected but is not included in visible token IDs.

## Reproduction

From the repository root with the two hash-locked environments installed:

```powershell
.venv\Scripts\python -m pytest tests/test_generation.py tests/test_cached_generation.py tests/test_generation_parity.py -v
.venv\Scripts\python -m evaluation.check_generation_parity --config configs/generation-parity-v1.yaml --output artifacts/public/generation-parity-v3.json
```

The runner requires the existing local model snapshot at the pinned revision. It uses `local_files_only=True`, `trust_remote_code=False`, FP32 CPU, eager attention, and `do_sample=False`. It verifies the model/tokenizer files against `configs/model-manifest.json`, checks the P0 system-prompt hashes and loaded chat template, and compares the current Python and model-package versions to `artifacts/public/environment.json`.

`configs/prompts-v1.yaml` also contains the P1 few-shot candidate and its 768-token cap. The parity runner validates that file's identity but does not select its few-shot candidate; its own configuration fixes the runtime cap to 256 tokens.

## Actual parity result

[Raw report](../artifacts/public/generation-parity-v3.json):

- **4 / 4 exact token-sequence matches** across full-context, cached, and `generate`.
- Each case generated eight visible tokens and ended at the configured cap; no EOS stop occurred in this small run.
- Full-context and cached paths each counted eight forwards per case. The cached count is one prefill plus seven next-token forwards.
- The maximum absolute full-context/cached logit difference over all compared steps was **0.00006198883056640625**.
- Every compared step met `atol=0.0001`, `rtol=0.0001`.
- No model errors occurred in this run.

This verifies only these four short pinned-model cases plus the synthetic boundary tests. It does not establish parity for every prompt, backend, padding layout, or generation length.

## Observational timing

| Case | Prompt tokens | Full-context total (s) | Cached prefill (s) | Cached TTFT (s) | Cached total (s) |
|---|---:|---:|---:|---:|---:|
| parity_billing | 143 | 3.9607 | 0.5554 | 0.5554 | 1.2680 |
| parity_delivery | 175 | 4.3845 | 0.6273 | 0.6274 | 1.3437 |
| parity_arabizi | 138 | 3.6080 | 0.4920 | 0.4920 | 1.2263 |
| parity_product | 175 | 4.4481 | 0.6066 | 0.6067 | 1.3354 |

Cold tokenizer/model load took **4.452846400032286 seconds** in this process. Sampled process RSS after loading was **2,431,827,968 bytes (2,319.171875 MiB)**. RSS includes the process, loaded libraries, tokenizer, model, and runtime allocations; it is not serialized model size, a KV-cache-only measurement, or a peak measurement.

Times are wall-clock observations from one short, sequential run, not repeated benchmark estimates. The totals include Python decoder overhead and cloning logits for evidence. `generate` also has an independently measured total in the raw report. No speedup claim is made; a later matched repeated benchmark is required.

## Superseded and failed evidence

- [generation-parity-v1-timing-invalid.json](../artifacts/public/generation-parity-v1-timing-invalid.json) preserves the first successful four-case token comparison, but its timing evidence is **invalid**: cached prefill measured only argument selection and cached total overlapped `generate`. Its token sequences are not used as the final parity evidence.
- [generation-parity-v2.json](../artifacts/public/generation-parity-v2.json) corrected the timing boundaries and added RSS/hash checks. It still predates explicit full-context position IDs and active environment-snapshot validation; it is superseded by v3.
- Development unit tests expose controlled model failures as `model_error`, with null parity and forward-count fields. No failed comparison is converted into a successful result.

## Boundary and remaining gates

The tests cover output caps, first-step EOS, both EOS IDs, malformed inputs, left-padding positions, one-token cached forwards, cache-row selection, and model failures. Stub parity is not substituted for the real pinned-model result above.

The current decoder is single-request only. Static/continuous batching, cache merging/compaction, scheduler fairness, quantization, adapters, and hosted replay remain outside this generation-only result.

## Local streaming evidence

The bounded FastAPI service has one model-owning worker thread and a bounded pending queue. `configs/runtime-v1.yaml` fixes `active_slots: 1`, `max_prompt_tokens: 256`, and `prompt_logging: false`. API validation rejects invalid task/adapter combinations, control/empty text, over-budget input, and invalid output caps before generation.

The worker emits `accepted`, `prefill_started`, visible `token` events, and exactly one terminal event. Cancellation is checked before prefill and between forwards. The stream generator's `finally` path requests cancellation on disconnect and releases the request. The worker chooses a pending completion, cancellation, or model error at its cleanup boundary; invalid JSON completes with `valid_json=false` and an omitted/null `parsed` value.

Reproduce the real pinned-model SSE smoke with:

```powershell
.venv\Scripts\python -m evaluation.check_streaming --output artifacts/public/streaming-real-smoke-v1.json
```

[Raw streaming result](../artifacts/public/streaming-real-smoke-v1.json): health and readiness returned HTTP 200; the stream returned accepted, prefill, eight visible token events, and one `completed` event. The eight-token cap produced incomplete JSON, so `valid_json=false` and `stop_reason=max_new_tokens`. This is the expected distinction between invalid generated JSON and transport/model failure, not a claim of useful task output. The artifact hashes the original synthetic input rather than storing it.

Synthetic tests cover early cancellation, cancellation after a token, cancellation during prefill, late cancellation before completion, duplicate active IDs, a full pending queue, model errors, shutdown, and immediate/mid-forward ASGI disconnects. These are local protocol tests, not a load test or a production-readiness claim. No wall-clock deadline is implemented in P2.
