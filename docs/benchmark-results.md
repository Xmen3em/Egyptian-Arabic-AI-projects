# Pre-P3 CPU serving benchmark

**Status:** complete. All 36 cells ran to completion in fresh child processes after the project owner requested a retry of the harness's memory-pressure stop. The raw evidence contains 810 requests: 675 measured and 135 identified warmups. All 675 measured requests completed with no recorded request errors.

**Mode: in-process FastAPI TestClient with the worker cap overridden to 8/32/64 — not the HTTP server path and not the production 24-token cap.** For HTTP-path numbers at the production cap see [P3 batching results](p3-batching-results.md).

**Single-machine CPU measurement; not a speedup claim.** Concurrency 1 is the before reference for P3. No P3 batching improvement is measured or claimed in this pass.

## Method

- Pinned Qwen2.5-0.5B-Instruct revision, CPU FP32, eager attention, one Torch thread, constrained canonical output.
- Frozen grid: user-turn token lengths 32/128/256 × output budgets 8/32/64 × offered concurrency 1/2/4/8; five measured repetitions per cell. Thirty-six fresh child processes, concurrency 1 first.
- Each child performs one identified warmup repetition, then five measured repetitions. Cold worker/model load is reported separately and excluded from request latency aggregates. Each child stays on its fixed prompt-length/output-budget cell. The nine-cell pair order reverses between successive concurrency groups (forward, reverse, forward, reverse); task assignment reverses on odd repetitions. Both orders are recorded in raw rows and the aggregate's `cell_order`.
- Requests use an in-process FastAPI TestClient and independent caller threads. The worker still has one active generation slot: offered concurrency measures queueing and serving behavior, not parallel generation.
- Synthetic token-ID user turns use deterministic digit tokens (rotated by request seed), not customer text. They satisfy exact requested token counts and the runtime's 500-character limit, enforced by the worker before tokenization. Raw rows record both requested user-turn length and actual rendered prompt tokens, request/timing/stop fields, RSS, and execution identity.
- Percentiles use nearest rank. Tokens/s is total generated tokens divided by total offered-load elapsed time; requests/s uses the same denominator. RSS is sampled process RSS, not peak, model-file, or KV-cache-only memory.

## Order interpretation

The specification simultaneously fixes one `(prompt_length, output_budget, concurrency)` cell per child and requests alternating pair order. A fixed-cell child cannot reverse its pair during repetitions. The launcher therefore reverses the nine-pair launch sequence on odd-indexed concurrency groups. This is between-cell order alternation, not a claim that one child's pair changes mid-process. Each child repeats the same cell five times after warmup; task order reverses on odd repetitions.

## Output-budget configuration note

Step 2 limits production requests to 24 tokens. The frozen benchmark still requests 8/32/64 budgets. Its child explicitly raises the in-memory worker cap for measurement, without modifying `configs/runtime-v1.yaml`. Constrained decoding still terminates on valid-output EOS; a 64-token budget therefore need not generate 64 tokens. `stop_reason` and actual `generated_tokens` preserve this behavior.

## Reproduction

```powershell
.venv/Scripts/python -m evaluation.run_benchmark --config configs/workloads-v1.yaml --runtime-config configs/runtime-v1.yaml --prompt-config configs/prompts-v1.yaml --output artifacts/public/benchmark-raw-v1.jsonl --aggregate-output artifacts/public/benchmark-aggregate-v1.json
```

This runner pins `max_batch_rows=1`, so re-running it reproduces the single-row configuration the published numbers were measured under, even though the serving default is now 8.

The launcher writes per-cell logs/raw files under `artifacts/public/.benchmark-work-v1/`; these are working evidence, not replacements for historical results. It refuses to aggregate a partial matrix. An interrupted or partial run is not reported as a completed baseline.

## Results

New evidence: [raw requests](../artifacts/public/benchmark-raw-v1.jsonl) and [aggregate configurations](../artifacts/public/benchmark-aggregate-v1.json). The aggregate includes configuration, model manifest/files, tokenizer, prompt, parser, attention, and Torch-thread identity, plus the launched cell order. Every measured row includes request timing, actual/requested prompt tokens, generated tokens, stop reason, error field, repetition, warmup flag, task order, and sampled process RSS. The maximum actual rendered prompt was 447 tokens, within the 768-token cap. Measured stop reasons were 450 EOS and 225 `max_new_tokens`; no request errors were recorded.

Concurrency-1 observations (P3's before reference; not a prediction or speedup):

| User tokens | Output budget | Measured requests | Latency p50 / p95 / p99 (s) | Tokens/s | Requests/s | Sampled RSS (MiB) | Cold load (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 8 | 5 | 2.593 / 2.838 / 2.838 | 2.994 | 0.374 | 2343.8 | 8.751 |
| 32 | 32 | 5 | 3.567 / 3.680 / 3.680 | 4.669 | 0.278 | 2346.7 | 6.841 |
| 32 | 64 | 5 | 3.581 / 3.656 / 3.656 | 4.656 | 0.277 | 2347.3 | 6.533 |
| 128 | 8 | 5 | 3.261 / 3.501 / 3.501 | 2.408 | 0.301 | 2351.6 | 6.146 |
| 128 | 32 | 5 | 4.361 / 4.577 / 4.577 | 3.786 | 0.225 | 2349.2 | 5.992 |
| 128 | 64 | 5 | 4.442 / 4.574 / 4.574 | 3.772 | 0.225 | 2349.4 | 6.176 |
| 256 | 8 | 5 | 4.592 / 4.737 / 4.737 | 1.752 | 0.219 | 2367.5 | 6.057 |
| 256 | 32 | 5 | 5.296 / 5.920 / 5.920 | 2.750 | 0.183 | 2349.7 | 6.278 |
| 256 | 64 | 5 | 5.300 / 5.417 / 5.417 | 2.835 | 0.189 | 2360.6 | 5.970 |

Across all 36 cells, latency p50 ranged from 2.593 to 21.442 seconds, p95 from 2.838 to 42.333 seconds, and p99 from 2.838 to 44.143 seconds. Cold model/worker loads ranged from 5.918 to 8.751 seconds; sampled process RSS maxima ranged from 1945.3 to 2385.2 MiB. These are measurements on this machine at this configuration, not general hardware, production-load, quality, or P3-improvement claims. Small p95/p99 samples are not uncertainty estimates.

The interrupted run remains preserved at `.superpowers/sdd/2026-12-01-pre-p3-hardening/paused-benchmark-memory-v1/`; it is not part of these results. The successful retry's per-cell files and logs are under `artifacts/public/.benchmark-work-v1/`. The top-level raw and aggregate artifacts are the complete result; per-cell files are redundant working evidence and are not committed.

See `docs/evidence.md` for exact execution, validation, and test commands/results.

## Server footprint: version 1 prompt against `clf-v1` — 2026-12-26

The server's label model changed from the version 1 prompt on Qwen2.5-0.5B to the frozen `clf-v1` classifier. Both runs
used `evaluation.measure_server` on the same machine: a real server process, the same 40 requests (20 validation tickets,
two tasks each) per concurrency level, one unreported warm-up round, and the memory of the whole process tree. The first
run used the unchanged server of `main` at `95c7317`.

| Measure | Before: version 1 prompt | After: `clf-v1` |
|---|---:|---:|
| Start-up time | 16.35 s | 0.86 s |
| Memory after start-up | 2,354 MB | 66 MB |
| Peak memory | 2,391 MB | 69 MB |
| Latency, one at a time, p50 / p95 | 3,961 / 4,164 ms | 2.0 / 2.5 ms |
| Latency, 8 at a time, p50 / p95 | 18,102 / 32,354 ms | 10.8 / 15.7 ms |
| Requests per second, one / 8 at a time | 0.26 / 0.41 | 474 / 677 |
| Completed | 80 of 80 | 80 of 80 |

- **The two decide human review differently.** The prompt predicts it with the label. With `clf-v1` it comes from
  [review rule v1](baseline-results.md), which was added after this measurement. Measured again with the rule: 2.1 / 2.5 ms
  one at a time, 12.3 / 19.2 ms at 8, 68 MB after start-up and 0.86 s to start.
- **Labels:** over HTTP the server gives the published offline `clf-v1` label for all 298 validation cases
  ([test](../tests/test_serve_classifier.py)). Their quality and its limits are in [baseline results](baseline-results.md).
- **Limits:** one machine, one run per setting, 40 requests per level, client and server on the same computer. At this speed
  much of the classifier's time is HTTP handling, not labelling.

Reports: [before](../artifacts/public/server-footprint-before-v1.json), [after](../artifacts/public/server-footprint-after-v1.json),
[after, with the review rule](../artifacts/public/server-footprint-after-v2.json).

```powershell
.venv\Scripts\python -m evaluation.measure_server --label "before: prompt v1 server on main 95c7317" --log .pytest_tmp/server-before.log --output artifacts/public/server-footprint-before-v1.json
.venv\Scripts\python -m evaluation.measure_server --label "after: clf-v1 server" --log .pytest_tmp/server-after.log --output artifacts/public/server-footprint-after-v1.json
```

To repeat the first measurement now, add `-- --label-model prompt-v1` at the end and use a new output name.
