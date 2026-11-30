# P2 autoregressive generation, KV cache, and streaming — design

**Status:** approved, 2026-11-30. User approved the proposed full-context decoder, KV cache, correctness tests, SSE endpoint, and timing scope with “approve all”.

## Intent

Implement a single-request educational serving engine whose cached and uncached greedy outputs can be compared against Transformers `generate` under the pinned Qwen configuration. Expose a small local streaming API without confusing schema validity with task quality or claiming unmeasured speedups.

## Scope

- CPU FP32, `Qwen/Qwen2.5-0.5B-Instruct` at `7ae557604adf67be50417f59c2c2f167def9a775`, `trust_remote_code=False`, Transformers `5.24.1`, greedy decoding, EOS IDs `[151645, 151643]`.
- Runtime prompt is the **unchanged P0 zero-shot** `ROUTING_SYSTEM`/`URGENCY_SYSTEM` from `evaluation/smoke.py`, with identity hashes from `configs/prompts-v1.yaml`. Few-shot remains an evaluation candidate, not a selected serving prompt: P1 did not establish task adequacy. Serving does not read or depend on reviewed train records.
- Full-context decoding: one forward over prompt + generated prefix per selected token; no cache. Use `use_cache=False` and `logits_to_keep=1` where supported.
- Cached decoding: one prompt prefill, then one new token per step with `cache=`/`DynamicCache(config=...)`, `.cache`, and explicit attention masks/position IDs.
- Unit and real pinned-model correctness tests, small streaming FastAPI endpoint, observational timing. No static/continuous batching, adapters, quantization, LoRA training, Jobs, public deployment, or test-set evaluation.

## Approaches

1. **Selected: inspect and test the exact installed API.** Use the installed Qwen2 forward/cache methods and `DynamicCache` public operations, with real model parity tests. This supports the planned later scheduler without relying on incompatible v4 examples.
2. **Generic speculative compatibility layer.** Supports hypothetical versions but hides API drift and adds untested branches; rejected for this pinned educational engine.
3. **Only call `generate`.** Less code but does not teach or verify the required prefill/decode/cache mechanics; rejected as the sole implementation.

## Generation contract

- Validate nonempty `[batch, sequence]` token IDs, positive attention-mask lengths, and `max_new_tokens` bounds before model execution.
- `GenerationConfig`: EOS IDs exactly `[151645, 151643]`, pad ID `151643`, output cap `1..64`, greedy selection only. Both EOS IDs terminate; EOS is selected but not included in user-visible token events or parsed text.
- Full-context and cached paths return token IDs, per-token timing/forward counts, and optional last-step logits for parity checks. First-step EOS produces an empty completed output, not an indexing error.
- Full-context `generate` oracle uses identical prompt tensors, greedy settings, EOS, and output cap. Compare sequences and last-step logits where practical; record numerical tolerance and any tie differences rather than forcing equivalence across environments.
- No random sampling. Seed is recorded for reproducibility, but is not presented as sufficient across different devices/backends.

## Cache and padding correctness

The installed Qwen2 forward uses `cache=`, creates `DynamicCache(config=self.config)` when enabled, and defaults positions to `arange(sequence_length) + cache.get_query_offset()`. Therefore:

- Compute `position_ids = attention_mask.long().cumsum(-1) - 1` during prefill; padded positions may be clamped to zero but must not attend.
- At each decode step append a real-token mask column of ones and use the next logical position `attention_mask.sum(-1) - 1`, not the batch-wide physical cache length.
- Preserve physical cache widths for attention. Explicitly test left padding `[pad,pad,A,B]` against unpadded `[A,B]` for full-context and cached paths; test unequal left-padded rows as well.
- Use public `batch_select_indices` only when testing a single-row selection operation; P3 owns cache merging/admission/compaction. Do not silently substitute full recomputation and label it cached decoding.
- Capture cache/token lengths and mask positions in test traces so errors are diagnosable.

## API and cancellation

- `POST /v1/triage:stream`: `{request_id?, text, task, adapter_id, max_output_tokens, policy_version}` with explicit `routing|urgency`, `adapter_id=base` only in P2, output `1..64`, policy `1.0.0`, and text `1..500` trimmed characters. Reject unknown adapters/task mismatch before model execution. Prompt tokenization must also satisfy `max_prompt_tokens=256`; over-budget text is rejected before generation. This zero-shot runtime cap is distinct from the few-shot evaluation cap `768`.
- SSE `accepted`, `prefill_started`, `token`, `completed`, `cancelled`, `error`; exactly one terminal event per request. Token events contain ID, text-safe delta, and sequence number. `completed` includes `raw_text`, `parsed` (task object or `null`), `valid_json`, token count, and timing. A generation that finishes but fails strict parsing ends in `completed` with `parsed=null`, `valid_json=false`, not in transport `error`. Model/input/cancellation failures use the corresponding terminal event; raw prompts are not logged.
- `POST /v1/requests/{request_id}:cancel`, `GET /healthz`, `GET /readyz`, `GET /v1/versions`. IDs unique among active requests; cancellation works before/during decode and on disconnect, with cache cleanup and no events after terminal.
- One model-owning worker thread owns all model/cache mutation. API validation and cancellation do not mutate cache. A small bounded pending queue rejects overload; queue behavior is limited to this single-request engine and is not continuous batching. P2 sets `active_slots=1` in its runtime override; the previous design value `active_slots=4` remains a later scheduler target, not a claim of current batch capacity.
- **No wall-clock request deadline is implemented in P2.** Queue admission is bounded, and cancellation covers HTTP disconnects and explicit requests. Deadline configuration/timeout-vs-cancellation races are deferred to the later scheduler contract rather than inventing a new P2 timeout.
- No raw prompt logging by default. Public UI/hosting is not implemented in P2.

## Timing and evidence

- Measure load/cold start separately from per-request prefill, TTFT, inter-token intervals, total latency, forward count, output count, and sampled process RSS. Use monotonic clocks and isolated comparisons.
- Compare full-context and cached paths on short synthetic development prompts, including EOS-on-first-step stubs and real pinned-model prompts. Timing is observational and not a throughput benchmark; no claim that cache is faster without repeated matched evidence.
- Preserve raw parity/timing JSON and document negative results, token/logit tolerance, environment hashes, and actual test commands. P1 model quality remains weak and unchanged.

## Completion gate

P2 is complete when full-context vs cached vs `generate` correctness evidence exists for real pinned-model inputs, boundary/padding tests pass, streaming/cancellation/queue behavior is verified, and observational timing is documented. P3 owns static batching, token-step scheduling, cache merging, and fairness.
