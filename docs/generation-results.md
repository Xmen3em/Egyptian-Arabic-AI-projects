# Generation and KV-cache results

**Status:** local pinned-model development evidence, 2026-12-01. This is not a quality benchmark, throughput benchmark, or proof of production readiness. P1 task-quality findings remain weak and unchanged.

## Scope

Six original synthetic development prompts exercise `routing` and `urgency` with Egyptian Arabic and Arabizi inputs. They are not frozen-test records. The historical comparison used the unchanged P0 zero-shot prompts, the pinned Qwen chat template, a 256-token prompt cap, and eight new tokens per request.

The historical comparison used a 256-token cap. The current runtime source of truth is `configs/runtime-v1.yaml`, with a 768-token rendered-prompt cap to support few-shot selection. Loaded runtime values override duplicate worker constructor defaults. Under constrained decoding, the worker derives the minimum request budget from the compiled canonical tries: the pinned tokenizer's longest output is 19 tokens, plus one EOS token. Startup rejects a smaller configured cap, and request budgets below 20 are rejected before prompt tokenization or generation.

## Current prompt-length measurement

The pinned tokenizer measured the packaged few-shot prompts with demonstrations `dev_train_001..004`: a synthetic 500-character ticket renders to ****424 routing tokens** and **455 urgency tokens**. The representative `dev_train_001` ticket renders to **381 routing tokens** and **412 urgency tokens**. These are rendered chat prompts, not raw ticket lengths; length depends on the ticket and prompt wording. Reproduce with `measure_prompt_lengths(tokenizer, Path("data/development-v1.draft.json"))` from `egy_ticket_serving.runtime`.

The comparison runs these paths sequentially in one process without a warmup:

1. `decode_full_context`: one forward over the full prompt and generated prefix per token, without a KV cache.
2. `decode_cached`: one prompt prefill, followed by one-token forwards using `DynamicCache`.
3. `model.generate`: the installed Transformers implementation, with identical input tensors and explicit greedy/EOS settings.

All three paths use mask-aware position IDs. The two custom paths retain every visible step's final logits for comparison. EOS is selected but is not included in visible token IDs. One case uses real left padding and is also run in isolation; one separate synthetic boundary probe is instructed to emit exactly `</s>` to exercise a real EOS stop. The latter is a boundary probe, not a task-quality evaluation or test-set tuning.

## Reproduction

From the repository root with the two hash-locked environments installed:

```powershell
.venv\Scripts\python -m pytest tests/test_generation.py tests/test_cached_generation.py tests/test_generation_parity.py -v
.venv\Scripts\python -m evaluation.check_generation_parity --config configs/generation-parity-v1.yaml --output artifacts/public/generation-parity-v5.json
```

The runner requires the existing local model snapshot at the pinned revision. It uses `local_files_only=True`, `trust_remote_code=False`, FP32 CPU, eager attention, and `do_sample=False`. It verifies the model/tokenizer files, including `model.safetensors`, against `configs/model-manifest.json`, checks the current system-prompt hashes and loaded chat template, and compares the current Python/model-package versions and thread settings to `artifacts/public/environment-v1.json`.

The report is written before the strict result gate runs. The gate rejects model errors, sequence mismatches, logit-tolerance failures, missing EOS evidence, missing positive left-padding evidence, and failed padded/isolated parity. Failed reports therefore remain inspectable instead of being replaced by a successful-looking command exit.

`configs/prompts-v1.yaml` contains the P1 few-shot candidate and its 768-token cap. The parity runner validates that file's identity; the current parity configuration uses the same 768-token cap, while its fixtures retain their original zero-shot selection.

## Current v5 parity result

`.venv/Scripts/python -m evaluation.check_generation_parity --config configs/generation-parity-v1.yaml --output artifacts/public/generation-parity-v5.json` → **cases=6 parity=6**, no model errors; EOS and padded/isolated checks passed. This run pins eager attention and one Torch thread, uses `environment-v1.json`, and requests logit collection explicitly. The following v4 table remains historical and was not regenerated.

## Actual v4 parity result (preserved)

[Raw report](../artifacts/public/generation-parity-v4.json):

- **6 / 6 exact token-sequence and stop-reason matches** across full-context, cached, and `generate`.
- The first four cases generated eight visible tokens and ended at the configured cap.
- `parity_billing_left_pad` used three left-pad tokens and matched its isolated run exactly; `padded_isolated_parity=true`.
- `parity_eos_probe` produced three visible tokens and stopped on EOS. Full-context and cached paths each counted four forwards, including EOS selection; `generate_stop_reason=eos`.
- The maximum absolute full-context/cached logit difference over all compared steps was **0.00006198883056640625**.
- Every compared step met `atol=0.0001`, `rtol=0.0001`.
- No model errors occurred in this run.

This verifies only these six short pinned-model cases plus the synthetic boundary tests. It does not establish parity for every prompt, backend, padding layout, or generation length.

## Request timing contract (current)

All four request-event clocks use `time.perf_counter()` wall time:

- `queue_seconds`: `started_at - accepted_at`, identical at `prefill_started` and `completed`.
- `prefill_seconds`: only the actual prompt-forward model call. Input validation, `DynamicCache` construction, position-ID construction, and output/cache extraction are excluded.
- `ttft_seconds`: first visible token event time minus `accepted_at`; it includes queueing. Zero visible tokens (for example immediate EOS) produce null.
- `total_seconds`: terminal-event creation time minus `accepted_at`; it includes queueing and generation overhead, not just decoding.

`DecodeTrace.ttft_seconds`, `TokenStep.elapsed_seconds`, and `DecodeTrace.total_decode_seconds` remain **decode-relative** for parity/cache-mechanics comparisons. They are not the request SSE clocks. `decode_cached` defaults `collect_logits=False`; only the parity runner explicitly collects CPU logit copies.

The current runtime/prompt configuration pins `attn_implementation=eager` and `torch_num_threads=1` and applies both in every model entry point. Preserved v1 smoke/prompt baselines used the library-default attention and were not regenerated. New parity uses `environment-v1.json`; the original `environment.json` is preserved.

## Observational timing

The following values are transcribed from the v4 raw report. They are wall-clock observations from one short, sequential run, not repeated benchmark estimates. The totals include Python decoder overhead and cloning logits for evidence. `generate` also has an independently measured total in the raw report. No speedup claim is made; a later matched repeated benchmark is required.

| Case | Prompt tokens | Full-context total (s) | Cached prefill (s) | Cached TTFT (s) | Cached total (s) | Stop |
|---|---:|---:|---:|---:|---:|---|
| parity_billing | 143 | 3.7359 | 0.4427 | 0.4427 | 1.1907 | cap |
| parity_delivery | 175 | 4.3487 | 0.4955 | 0.4956 | 1.2036 | cap |
| parity_arabizi | 138 | 3.2652 | 0.4636 | 0.4636 | 1.1767 | cap |
| parity_product | 175 | 4.1387 | 0.5235 | 0.5235 | 1.2841 | cap |
| parity_billing_left_pad | 146 | 4.1589 | 0.5345 | 0.5345 | 1.3072 | cap |
| parity_eos_probe | 150 | 2.1258 | 0.5505 | 0.5505 | 0.8785 | EOS |

Cold tokenizer/model load took **4.530861200066283 seconds** in this process. Sampled process RSS after loading was **2,431,635,456 bytes (2,319.0 MiB approximately)**. RSS includes the process, loaded libraries, tokenizer, model, and runtime allocations; it is not serialized model size, a KV-cache-only measurement, or a peak measurement.

## Superseded and failed evidence

- [generation-parity-v1-timing-invalid.json](../artifacts/public/generation-parity-v1-timing-invalid.json) preserves the first successful four-case token comparison, but its timing evidence is **invalid**: cached prefill measured only argument selection and cached total overlapped `generate`. Its token sequences are not used as the final parity evidence.
- [generation-parity-v2.json](../artifacts/public/generation-parity-v2.json) corrected the timing boundaries and added RSS/hash checks. It predates the final boundary/identity review fixes and is superseded by v4.
- [generation-parity-v3.json](../artifacts/public/generation-parity-v3.json) is the earlier four-case report without the final left-pad/EOS cases and strict boundary gate. It remains historical evidence, not the current result.
- Development unit tests expose controlled model failures as `model_error`, with null parity and forward-count fields. No failed comparison is converted into a successful result.

## Boundary and remaining gates

The tests cover output caps, first-step EOS, both EOS IDs, malformed inputs, left-padding positions, one-token cached forwards, cache-row selection, model failures, real tokenizer prefix reconstruction, and parity-gate rejection. Stub parity is not substituted for the real pinned-model result above.

The current decoder remains single-request only. `BatchState` now makes admission, prefill, one-token forward, sample, emit, retirement, and compaction explicit, with one shared `DynamicCache` and per-row logical lengths. Its `max_batch_rows=1` is a hard execution bound, not batching. Public `select_cache_rows` handles cache row selection; retirement also selects the surviving row's mask, logical position, and logits. The worker reserves actual rendered prompt tokens plus requested output tokens across active and queued requests, and releases that reservation on terminal settlement or rollback. The then checked-in `max_batch_tokens=1536` (P3 raised it to 2048; see [P3 batching results](p3-batching-results.md)) permitted the configured 32 pending requests at 24 output tokens each plus one 768-token prompt; larger rendered prompts reduce available queued reservations. A context overflow reports `context_budget_exceeded`, separately from `queue_full`.

## Streaming lifecycle and robustness

The current runtime bounds each request's event queue to 32 data events, with one additional terminal slot. A producer waits at most `event_queue_timeout_seconds=1.0`; a full queue after that timeout cancels generation and returns `error_code=client_too_slow`. The terminal slot remains deliverable to a slow reader. Cancellation and stream close wake both producer and reader, cleanup is idempotent, and exactly one terminal response is selected. A drained direct reader releases terminal request metadata; later submissions reclaim drained terminal states, allowing their IDs to be reused while active or undrained IDs remain protected. Heartbeats are the literal SSE comment `: heartbeat\n\n`, only while a request is pending; they are not token events and do not change sequence numbers.

`deadline_seconds=120.0` bounds queueing and generation. A timer settles expiry even if the single worker is occupied by another request. Deadline checks occur at pending scheduling/prefill and forward boundaries; an in-progress PyTorch forward finishes safely, and the terminal `deadline_exceeded` response takes precedence over late completion. Cancellation is likewise checked before and immediately after prefill and between forwards, never by killing the Torch thread. Request errors contain request timing and no partial valid JSON.

`submit` revalidates/starts the worker before publishing request state or reserving tokens; queue failure rolls back both. Admission errors map beside `AdmissionError`, with unknown codes falling back to HTTP 500. Unknown/terminal cancellation returns a 404 `unknown_request` error envelope. One `request_terminal` structured log per settled request carries request ID, task, prompt candidate, queue/prefill/decode seconds, generated tokens, stop reason, and error code, never prompt text.

App/library construction requires explicit runtime and prompt paths; only `main()` resolves source-checkout defaults. The ASGI body boundary accepts at most 8192 bytes, including chunked bodies, and returns HTTP 413 `payload_too_large` before JSON/Pydantic parsing on the next byte. This byte limit does not replace configured character or rendered-token limits.

`.venv/Scripts/python -m evaluation.check_streaming --output artifacts/public/streaming-real-smoke-v4.json` → **17 events**, one `completed` event, **valid_json=True**, EOS after 14 visible tokens. The [v4 streaming report](../artifacts/public/streaming-real-smoke-v4.json) verifies complete canonical JSON reconstruction, an in-enum review reason, and prompt/parser/policy identity under the runtime-owned 24-token cap after the final review fixes. The earlier v3 full-output and eight-token v1/v2 partial-JSON evidence is preserved; v4 is a new run, not an overwrite.

`.venv/Scripts/python -m evaluation.check_single_row_parity --config configs/generation-parity-v1.yaml --output artifacts/public/single-row-parity-v1.json` → **cases=6 parity=6**. The new [single-row parity report](../artifacts/public/single-row-parity-v1.json) compares `decode_cached` against the phase-driven one-row scheduler on the exact six pinned fixtures, unconstrained for sequence comparison. Tokens, stop reasons, forward counts, and empty cache after retirement match in all six cases, including the three-left-pad-token case and EOS after three visible tokens/four forwards. This is a behavior proof, not a benchmark or speedup claim. Static/continuous batching, scheduler fairness, quantization, adapters, and hosted replay remain outside scope.

## Local streaming evidence

The bounded FastAPI service has one model-owning worker thread and a bounded pending queue. The current `configs/runtime-v1.yaml` fixes `active_slots: 1`, `max_prompt_tokens: 768`, `max_input_characters: 500`, `max_output_tokens: 24`, `prompt_candidate: zero_shot`, `constrained_decoding: true`, and `prompt_logging: false`. API/worker validation rejects invalid task/adapter combinations, control/empty text, over-budget input, and invalid output caps before generation.

The worker emits `accepted`, `prefill_started`, visible `token` events, and exactly one terminal event. Token text is reconstructed from stable decoded prefixes rather than independently decoding each token; the final held-back delta is emitted once with its token identity. Completion preserves the full decoded raw text; task parsing uses its stripped form. Cancellation is checked before prefill and between forwards. The stream generator's `finally` path requests cancellation on disconnect and releases the request. The worker chooses a pending completion, cancellation, or model error at its cleanup boundary; invalid JSON completes with `valid_json=false` and an omitted/null `parsed` value. A worker-loop failure marks readiness false and settles outstanding requests with a structured `worker_stopped` error.

Reproduce the real pinned-model SSE smoke with:

```powershell
.venv\Scripts\python -m evaluation.check_streaming --output artifacts/public/streaming-real-smoke-v1.json
```

[Raw streaming result](../artifacts/public/streaming-real-smoke-v1.json): health and readiness returned HTTP 200; the stream returned accepted, prefill, eight visible token events, and one `completed` event. Token sequences were strictly increasing from 0 through 7, token IDs matched the generated sequence, and concatenated token deltas exactly equaled the completion's raw text. The eight-token cap produced incomplete JSON, so `valid_json=false` and `stop_reason=max_new_tokens`. This is the expected distinction between invalid generated JSON and transport/model failure, not a claim of useful task output. The artifact hashes the original synthetic input rather than storing it.

The smoke validator rejects duplicate sequence positions, missing token IDs, and text deltas that do not reconstruct raw text. Failed validation writes a clearly marked failed report; a previous failed report with a duplicate final token was retained during debugging and is not the current result.

Synthetic tests cover early cancellation, cancellation after a token, cancellation during prefill, late cancellation before completion, duplicate active IDs, a full pending queue, model errors, shutdown, immediate/mid-forward ASGI disconnects, queued expiry, and deadline-versus-completion precedence. These are local protocol tests, not a load test or a production-readiness claim. The current wall-clock deadline behavior is specified above; it was not implemented in the earlier P2 stage.

## Verification record

- P2 generation parity: `.venv/Scripts/python -m evaluation.check_generation_parity --config configs/generation-parity-v1.yaml --output artifacts/public/generation-parity-v4.json` → six cases, six exact matches, one EOS stop, one padded/isolated match, no model errors.
- P2 real streaming: `.venv/Scripts/python -m evaluation.check_streaming --output artifacts/public/streaming-real-smoke-v1.json` → 11 events, `completed`, `valid_json=False`, strict sequence/text validation passed.
- Full suite on local `main` after the P2 merge: `.venv/Scripts/python -m pytest -q` → **153 passed in 19.11s**. The review-fix suite before merging was **153 passed in 18.96s**.
- Guard-pass suite after documentation/error-report fixes: `.venv/Scripts/python -m pytest -q` → **155 passed in 23.14s**. Real SSE smoke rerun: 11 events, `completed`, `valid_json=False`, strict validation passed.
- Policy validator → `cases=30 reviewed=30 draft=0 rejected=0`.
- Dataset validator → `reviewed=40`, `train=20 validation=20 test=0`.
- Contract validator → `evaluation_contract=1.0.0 seed=42 test_reporting=aggregate_only`.
