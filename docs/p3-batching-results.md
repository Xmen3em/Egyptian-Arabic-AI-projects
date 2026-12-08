# P3 static batching: HTTP benchmark and parity

**Mode for every number in this file: `http_uvicorn_single_process`** — a separate uvicorn server process
measured over real HTTP/SSE by client threads. Production output cap (24 tokens from
`config.py`, no override), admission budget `max_batch_tokens` stated per section (v1: 1536, the production value then; v2: 2048 and 1536), zero-shot
runtime with constrained decoding, one Torch thread, FP32 CPU, eager attention.

The older [pre-P3 benchmark](benchmark-results.md) is a different mode: **in-process FastAPI
TestClient**, with the worker cap overridden to 8/32/64. Do not compare its numbers with these.

## Hardware

Windows-11-10.0.26300-SP0; CPU `Intel64 Family 6 Model 165 Stepping 2, GenuineIntel` (AMD64),
15.78 GB RAM; Python 3.12.6; torch
2.15.0, transformers 5.24.1.
Single machine, single run per cell; these are observations, not general speedup claims.

## Command

```powershell
.venv\Scripts\python -m evaluation.run_http_benchmark --output artifacts/public/http-benchmark-v1.json --batch-sizes 1 8 --concurrency 1 4 8 --requests 40
```

Each batch setting starts a fresh server (`python -m egy_ticket_serving.server.app --port P
--max-batch-size B --batch-wait-ms 10`). Per concurrency level: one unreported warmup round, then
40 requests cycling through the 40 reviewed validation (ticket, task) pairs. A 429 admission
rejection is retried after 50 ms and counted; latency runs from the first attempt.

## Results v1 (budget 1536, concurrency 1/4/8)

| Max batch | Concurrency | Completed / valid / requests | 429 retries | Requests/s | Generated tok/s | Latency p50 / p95 (s) | TTFT p50 (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 40/40/40 | 0 | 0.266 | 4.16 | 3.80 / 3.94 | 2.05 |
| 1 | 4 | 40/40/40 | 0 | 0.281 | 4.39 | 14.18 / 14.79 | 12.46 |
| 1 | 8 | 40/40/40 | 2900 | 0.278 | 4.34 | 25.62 / 39.91 | 23.73 |
| 8 | 1 | 40/40/40 | 0 | 0.273 | 4.27 | 3.72 / 3.88 | 1.99 |
| 8 | 4 | 40/40/40 | 0 | 0.335 | 5.24 | 11.76 / 12.70 | 8.73 |
| 8 | 8 | 40/40/40 | 2179 | 0.362 | 5.66 | 19.31 / 31.97 | 15.07 |

- Batching (size 8) raised throughput 19% at concurrency 4 (0.281 → 0.335 req/s) and 30% at
  concurrency 8 (0.278 → 0.362 req/s), with no change at concurrency 1.
- The gain is small: one Torch thread on CPU makes a batched forward almost as slow as the
  sum of single forwards for this 0.5B model.
- At concurrency 8 the production admission budget (1536 tokens; zero-shot prompts are 172–218
  tokens, so at most 6 requests fit) causes many 429 rejections and retries. Batches therefore
  hold at most about 6 rows in production configuration.
- `config_hash` differs between the two servers (`4070173a…` batch 1, `3a0485a0…` batch 8),
  so `/v1/versions` exposes the batch setting.

## Results v2: shipped configuration (budget 2048) vs budget 1536

Measured at commit `5ae662d` on branch `p3/enable-batching`, same machine as above, one session,
the two runs back to back (2048 first). Concurrency **1/2/4/8** here (v1 used 1/4/8). Same mode
(`http_uvicorn_single_process`), same workload (40 reviewed validation ticket/task pairs, one
unreported warmup round per level, 40 measured requests per level), production output cap 24.

```powershell
.venv\Scripts\python -m evaluation.run_http_benchmark --output artifacts/public/http-benchmark-v2.json --batch-sizes 1 8 --concurrency 1 2 4 8 --requests 40
.venv\Scripts\python -m evaluation.run_http_benchmark --output artifacts/public/http-benchmark-v2-budget1536.json --batch-sizes 1 8 --max-batch-tokens 1536 --concurrency 1 2 4 8 --requests 40
```

Reports: [`http-benchmark-v2.json`](../artifacts/public/http-benchmark-v2.json) (budget 2048, from
`config.py`), [`http-benchmark-v2-budget1536.json`](../artifacts/public/http-benchmark-v2-budget1536.json)
(`--max-batch-tokens 1536`); raw rows in the matching `.jsonl`. Each run records the budget the
server reported on `/readyz`. Columns added since v1: queue wait (server time from admission to
prefill, from the terminal event; time spent retrying 429s is not in it), TTFT p95, 429 retries
per completed request, rendered prompt tokens from `prefill_started`, and max active =
largest `/readyz` `active_requests` seen while polling every 0.5 s during the measured level (a
batch decodes for 3 s or more, so every batch is sampled). All 640 rows ended `completed`
with `stop_reason: "eos"`.

**Budget 2048 (shipped):**

| Max batch | Conc. | Completed / valid / requests | 429 retries | Retries / completed | Req/s | Gen tok/s | Latency p50 / p95 (s) | TTFT p50 / p95 (s) | Queue wait p50 / p95 (s) | Max active | Prompt tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 40/40/40 | 0 | 0.0 | 0.292 | 4.57 | 3.43 / 3.66 | 2.03 / 2.14 | 0.00 / 0.00 | 1 | 172–218 |
| 1 | 2 | 40/40/40 | 0 | 0.0 | 0.311 | 4.86 | 6.35 / 6.77 | 4.94 / 5.20 | 3.03 / 3.12 | 1 | 172–218 |
| 1 | 4 | 40/40/40 | 0 | 0.0 | 0.310 | 4.85 | 12.82 / 13.49 | 11.44 / 11.97 | 9.37 / 9.84 | 1 | 172–218 |
| 1 | 8 | 40/40/40 | 0 | 0.0 | 0.312 | 4.87 | 25.63 / 26.11 | 24.23 / 24.73 | 22.17 / 22.69 | 1 | 172–218 |
| 8 | 1 | 40/40/40 | 0 | 0.0 | 0.280 | 4.38 | 3.59 / 3.84 | 1.96 / 2.19 | 0.01 / 0.02 | 1 | 172–218 |
| 8 | 2 | 40/40/40 | 0 | 0.0 | 0.294 | 4.59 | 6.68 / 7.45 | 5.13 / 5.69 | 3.16 / 3.61 | 1 | 172–218 |
| 8 | 4 | 40/40/40 | 0 | 0.0 | 0.336 | 5.25 | 11.79 / 12.75 | 8.79 / 10.45 | 3.26 / 8.61 | 3 | 172–218 |
| 8 | 8 | 40/40/40 | 0 | 0.0 | 0.385 | 6.02 | 20.08 / 22.61 | 16.74 / 18.72 | 8.29 / 12.87 | 5 | 172–218 |

**Budget 1536 (old value, same harness, same session):**

| Max batch | Conc. | Completed / valid / requests | 429 retries | Retries / completed | Req/s | Gen tok/s | Latency p50 / p95 (s) | TTFT p50 / p95 (s) | Queue wait p50 / p95 (s) | Max active | Prompt tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 40/40/40 | 0 | 0.0 | 0.278 | 4.34 | 3.65 / 3.73 | 1.96 / 2.17 | 0.00 / 0.00 | 1 | 172–218 |
| 1 | 2 | 40/40/40 | 0 | 0.0 | 0.289 | 4.51 | 6.93 / 7.21 | 5.18 / 5.62 | 3.24 / 3.51 | 1 | 172–218 |
| 1 | 4 | 40/40/40 | 0 | 0.0 | 0.272 | 4.25 | 14.68 / 15.28 | 12.89 / 13.50 | 10.70 / 11.27 | 1 | 172–218 |
| 1 | 8 | 40/40/40 | 2828 | 70.7 | 0.268 | 4.18 | 26.67 / 41.18 | 24.76 / 39.40 | 21.83 / 22.86 | 1 | 172–218 |
| 8 | 1 | 40/40/40 | 0 | 0.0 | 0.260 | 4.06 | 3.87 / 4.10 | 2.07 / 2.26 | 0.01 / 0.02 | 1 | 172–218 |
| 8 | 2 | 40/40/40 | 0 | 0.0 | 0.276 | 4.31 | 7.16 / 7.81 | 5.17 / 5.65 | 3.14 / 3.55 | 2 | 172–218 |
| 8 | 4 | 40/40/40 | 0 | 0.0 | 0.321 | 5.01 | 12.25 / 13.25 | 9.04 / 11.19 | 3.44 / 9.16 | 3 | 172–218 |
| 8 | 8 | 40/40/40 | 2278 | 57.0 | 0.347 | 5.42 | 20.37 / 28.93 | 16.21 / 24.74 | 8.97 / 11.09 | 5 | 172–218 |

Batch 8 vs batch 1 throughput, within each run: budget 2048: −4.1% (c1), −5.6% (c2), +8.4% (c4),
+23.6% (c8); budget 1536: −6.5%, −4.5%, +18.0%, +29.5%.

**Judgment.**
- *Rows decoding together:* the new budget did **not** let 8 rows decode together at concurrency 8.
  At both budgets the largest batch observed was 5 rows. What it did was remove the admission
  churn: 429 retries at concurrency 8 went from 2278 (57 per completed request) to 0 at batch 8,
  and from 2828 to 0 at batch 1, and the tail fell with them (batch 8 latency p95 28.93 → 22.61 s,
  TTFT p95 24.74 → 18.72 s). Occupancy is now limited by the static scheduler, not the budget:
  a batch takes only the requests queued within `batch_wait_ms` (10 ms) of its first one, and a
  request that arrives while a batch is decoding waits for that whole batch to finish (queue wait
  p50 ≈ 3.2 s at concurrency 2, one decode). At concurrency 2 the two clients fall out of step and
  batch 8 runs single rows (max active 1 at budget 2048).
- *Cost at low concurrency:* at concurrency 1 and 2, batch 8 is 4–6% slower than batch 1 in both
  runs (budget 2048: 0.292 → 0.280 req/s at c1, 0.311 → 0.294 at c2; latency p50 +0.16 s and
  +0.33 s), with no gain to offset it.
- *Budget effect on throughput:* the 2048 run was faster than the 1536 run even in cells the budget
  cannot affect (batch 1 at concurrency 1: +5.3%; batch 8 at concurrency 1: +8.0%). The runs were
  back to back on one machine, 1536 second, so 5–8% of drift is in every cross-run comparison;
  the +11% at batch 8, concurrency 8 (0.347 → 0.385 req/s) is mostly that drift, not the budget.
- *Comparison with v1:* v1 measured +19% at concurrency 4 and +30% at concurrency 8 for batch 8 vs
  batch 1, on a different day, at budget 1536, with concurrency 1/4/8. The 1536 run here
  reproduces that (+18%, +29.5%); at 2048 the same comparison is +8.4% and +23.6%, because batch 1
  improved more than batch 8 once its 429 retries disappeared. Single run per cell; differences of
  a few percent are within run-to-run variation.
- *Is shipping 8 by default worth it:* yes, modestly: +8–24% requests/s at concurrency 4–8, where
  the service is under load, for −4–6% at concurrency 1–2. It is not a large win on one Torch
  thread on CPU, and the scheduler, not the budget, is what keeps batches below 8. Output identity
  at the shipped configuration is checked separately (parity v2).
- Some 429s are admission control working as designed: a level that offers more work than the
  budget holds will retry. The budget change was meant to move retries per completed request and
  rows decoding together; it moved the first to zero at these concurrencies and did not move the
  second.

Server logs (`*-server-b1.log`, `*-server-b8.log`) are written next to the reports and are not
committed, as for v1.

## Output parity (80-case set)

```powershell
.venv\Scripts\python -m evaluation.check_batch_parity --output artifacts/public/batch-parity-v1.json --batch-size 8
```

Real worker, both prompt candidates, both tasks, 20 reviewed validation tickets each:
batch 1 vs batch 8 outputs identical 40/40 (zero-shot) and 40/40 (few-shot); valid JSON 80/80 at
both sizes; batch-1 outputs also identical to the committed `generate` evidence
(prompt-validation-v2.jsonl) 80/80. Observed batch sizes in the batch-8 runs: 8 (zero-shot),
7–8 (few-shot). This check raises the admission budget to 8 × (768 + 24) tokens so few-shot
prompts can share a batch; decoding is unaffected.

### Parity v2: shipped configuration (measured at `a8fcae6` on `p3/enable-batching`)

```powershell
.venv\Scripts\python -m evaluation.check_batch_parity --output artifacts/public/batch-parity-v2.json --batch-size 8
.venv\Scripts\python -m evaluation.check_batch_parity --output artifacts/public/batch-parity-v2-budget6336.json --batch-size 8 --admission-budget 6336
```

The check now uses the configured `max_batch_tokens` unless `--admission-budget` is given, and
reports `stop_reason` counts. Same 80 cases (20 reviewed validation tickets × 2 tasks × 2
candidates), batch 1 vs batch 8.

The v2 artifacts now carry model identity and environment (from `configs/model-manifest.json`
and `artifacts/public/environment-v1.json`), added after the run without changing any result.

| Run | Budget | Candidate | Batch 1 / 8 valid | Identical 1 vs 8 | Identical to `generate` ref | Observed batch sizes | Stop reasons (batch 1 / 8) |
|---|---:|---|---:|---:|---:|---:|---|
| [shipped](../artifacts/public/batch-parity-v2.json) | 2048 | zero_shot | 40 / 40 | 40 | 40 | 7–8 | eos 40 / eos 40 |
| [shipped](../artifacts/public/batch-parity-v2.json) | 2048 | few_shot | 40 / 40 | 40 | 40 | **4** | eos 40 / eos 40 |
| [upper bound](../artifacts/public/batch-parity-v2-budget6336.json) | 6336 | zero_shot | 40 / 40 | 40 | 40 | 8 | eos 40 / eos 40 |
| [upper bound](../artifacts/public/batch-parity-v2-budget6336.json) | 6336 | few_shot | 40 / 40 | 40 | 40 | 8 | eos 40 / eos 40 |

- Mismatches 0 in both runs. All 320 generated outputs (80 cases × 2 batch sizes × 2 runs) stopped
  on EOS; **zero** stopped at the 24-token cap (`max_new_tokens`), so nothing was truncated.
- The shipped-budget run is the evidence for production (zero-shot at 2048). Few-shot at 2048
  only reaches batch 4: its prompts are 372–419 tokens, and 2048 // (419 + 24) = 4. That is kept
  as measured, not hidden by raising the budget. The 6336 run is the upper bound that shows
  few-shot outputs are also identical when 8 few-shot rows share a batch.
- `data_sha256` is `5cb2262d…` in both v2 reports, not v1's `f4913d61…`. The dataset changed on
  `main` after v1 was measured: commit `c055ee3` (2026-12-02) retagged `dev_train_002` and
  `dev_train_013` from MSA to Egyptian Arabic (`script`/`dialect` metadata only; text, labels and
  `content_sha256` unchanged; manifest `records_sha256` f4913d61… → 5cb2262d…). Neither field is
  rendered into prompts, and batch-1 outputs still match the committed `generate` evidence 80/80.
  The current file matches `artifacts/public/development-manifest-v1.json`.

## Defaults

`max_batch_size` is **8** in `config.py` (branch `p3/enable-batching`): production decodes up to
8 admitted requests together in one forward per step. Setting it to 1 (or starting the server with
`--max-batch-size 1`) runs the original single-row scheduler. `test_batching_ships_at_batch_size_8`
in `tests/test_config.py` fails if that default changes. Workers built without a `RuntimeConfig`
(tests, tools) still read `WorkerDefaults.max_batch_rows`, which stays 1. The v1 results above were
measured before this switch, when batching was off by default. The v2 results were measured after
`config.py` already defaulted to 8 / 2048; each v2 run still passes the batch size explicitly on the
server command line, so the default flip does not affect those numbers.

## Readiness identity: shipped default and single-row override

Captured 2026-12-08 at `8687328` on `p3/enable-batching`, model `Qwen/Qwen2.5-0.5B-Instruct` at
revision `7ae5576`, real weights loaded, each server stopped after the capture.

Server started with no flags:

```powershell
.venv\Scripts\python -m egy_ticket_serving.server.app --port 8010
curl.exe -s http://127.0.0.1:8010/readyz
```

```json
{"ready":true,"max_batch_size":8,"active_requests":0,"queue_depth":0,"max_batch_tokens":2048,"configured_active_slots":1}
```

Server started with the single-row override:

```powershell
.venv\Scripts\python -m egy_ticket_serving.server.app --port 8011 --max-batch-size 1
curl.exe -s http://127.0.0.1:8011/readyz
```

```json
{"ready":true,"max_batch_size":1,"active_requests":0,"queue_depth":0,"max_batch_tokens":2048,"configured_active_slots":1}
```

Serving source changed against `main` (`fb60093`), `git diff --stat main -- src/`, captured at `8687328`:

```text
 src/egy_ticket_serving/config.py     | 7 ++++---
 src/egy_ticket_serving/server/app.py | 5 ++++-
 2 files changed, 8 insertions(+), 4 deletions(-)
```

The same command at `224fe89`, after `2dfce3a` added `runtime_config` and the `runtime_overrides` parameter to `server/app.py`. It still touches only those two files:

```text
 src/egy_ticket_serving/config.py     |  7 ++++---
 src/egy_ticket_serving/server/app.py | 16 +++++++++++++---
 2 files changed, 17 insertions(+), 6 deletions(-)
```

`test_readiness_reports_the_shipped_production_batch_values` in `tests/test_api.py` builds the
worker from `configs/runtime-v1.yaml` and fails if `/readyz` stops reporting 8 / 2048 / 1.

## Admission budget: choose it per deployed prompt candidate

`max_batch_tokens` bounds reserved prompt + output tokens across active and queued requests.
It was 1536 when the v1 results above were measured; it is now **2048** (see "Measured budget"
below). Size it for the prompt candidate actually deployed, at the target batch size B:
**B × (longest prompt + 24)**, where 24 is the production output cap.

Prompt lengths measured with the pinned tokenizer on the 20 reviewed validation tickets × 2 tasks
(`render_prompt` + the 4 few-shot demonstrations, the same path the worker uses):

| Candidate | Prompt tokens (min–max) | Budget for B = 8 | Rows that fit in 1536 |
|---|---:|---:|---:|
| zero_shot | 172–218 | 8 × (218 + 24) = **1936** | 6 |
| few_shot, measured | 372–419 | 8 × (419 + 24) = 3544 | 3 |
| few_shot, worst case (prompt cap 768) | ≤ 768 | 8 × (768 + 24) = **6336** | 1 |

- Size few-shot with the worst case: tickets are allowed up to 500 characters, so a longer
  ticket than any in validation can still be admitted up to the 768-token prompt cap.
- The 80-case batch parity run above already uses 8 × (768 + 24) for exactly this reason.
- A budget below B × (prompt + 24) does not break correctness. It caps the batch at fewer rows
  and turns the excess into `context_budget_exceeded` (HTTP 429) retries, as in the
  concurrency-8 rows of the results table.

### Measured budget (measured at `fb60093` on branch `p3/enable-batching`)

Command: `.venv\Scripts\python -m evaluation.measure_prompt_lengths`
→ [`prompt-lengths-v1.json`](../artifacts/public/prompt-lengths-v1.json). It renders through
`render_prompt` (+ the 4 reviewed demonstrations for few-shot) and the worker's own tokenizer
call, with the pinned tokenizer; the deployed candidate is read from `configs/runtime-v1.yaml`
(`zero_shot`). Validation = 20 reviewed validation tickets × 2 tasks. Percentiles are nearest-rank.

| Candidate | Set | n | min | p50 | p95 | max |
|---|---|---:|---:|---:|---:|---:|
| zero_shot (deployed) | validation, both tasks | 40 | 172 | 188 | 214 | **218** |
| zero_shot (deployed) | validation, routing | 20 | 172 | 179 | 185 | 188 |
| zero_shot (deployed) | validation, urgency | 20 | 202 | 209 | 215 | 218 |
| few_shot | validation, both tasks | 40 | 372 | 388 | 415 | 419 |
| few_shot | validation, routing | 20 | 372 | 379 | 385 | 388 |
| few_shot | validation, urgency | 20 | 403 | 410 | 416 | 419 |

Synthetic tickets of exactly 500 characters (the input cap), routing / urgency:

| Candidate | `"x" * 500` | Arabic, 500 chars (validation texts joined, cut at 500) |
|---|---:|---:|
| zero_shot (deployed) | 224 / 254 | 361 / 391 |
| few_shot | 424 / 455 | 561 / 592 |

The validation ranges equal the table above. `"x" * 500` compresses to far fewer tokens than
Arabic text, so it understates a real ticket at the input cap.

**Chosen budget: 2048.** Rule B × (p100 deployed prompt + 24) with B = 8 and p100 = 218 (the
longest zero-shot validation prompt): 8 × (218 + 24) = 8 × 242 = 1936, rounded up to the next
multiple of 256 = **2048**. At 2048, 2048 // 242 = 8 rows of the longest measured prompt fit
(1536 fit 6).

- 6336 is the wrong number for this deployment: it sizes every row for a 768-token prompt that
  no zero-shot ticket produces, and at that size the budget would never limit batch occupancy,
  which hides the fact that the budget, not `max_batch_size`, is what limits it.
- Longer requests are still admitted, just fewer at once. A zero-shot Arabic ticket at the
  500-character cap reserves 391 + 24 = 415 tokens: 2048 // 415 = 4 fit together. A prompt at the
  768-token cap reserves 792: 2048 // 792 = 2. A request that does not fit in what remains of
  the budget is rejected at submit with `context_budget_exceeded`, which the client sees as
  HTTP 429; it may retry once earlier requests finish. Sizing for the input cap instead would
  be 8 × (391 + 24) = 3320 (3328 rounded).
- The budget counts queued requests too, so 2048 bounds active + queued reservations, not only
  rows in the current forward.

KV-cache cost, read from `worker.model.config` of the pinned model (FP32, itemsize 4):
`num_hidden_layers` 24, `num_key_value_heads` 2, `hidden_size` 896, `num_attention_heads` 14,
head_dim = 896 // 14 = 64.
bytes_per_token = 2 × 24 × 2 × 64 × 4 = **24,576 B (24 KiB)**.

- At the budget: 2048 × 24,576 = 50,331,648 B = **48 MiB**.
- Padded worst case at full occupancy: 8 × (768 + 24) × 24,576 = 6336 × 24,576 =
  155,713,536 B = **148.5 MiB**. Left padding makes each row as long as the longest row in its
  batch, so actual KV can exceed budget × bytes_per_token (e.g. one 768-token prompt batched
  with short ones); this padded figure is the bound.
- Process RSS also holds the model weights (and activations, allocator slack), so RSS is not a
  KV-only measurement and is not quoted here as the KV cost.

## Failure isolation: prefill yes, mid-decode no, worker always survives

When `max_batch_size` > 1, the kinds of failure behave differently
(`src/egy_ticket_serving/engine/batched.py`, `decode_batch`, and
`GenerationWorker._decode_batch` in `src/egy_ticket_serving/server/worker.py`):

- **Prefill failure: isolated.** If the batched prefill raises, the batch is split in half and
  each half is retried, down to single rows (lines 54–62). Only the row that still fails gets
  an error, before any of its neighbours has streamed a token.
  `test_one_bad_request_does_not_fail_the_rest_of_the_batch` covers this case.
- **Mid-decode forward failure: NOT isolated.** After prefill, every step runs one forward for
  the whole batch (`forward_batch_tokens`, line 88). If that forward raises, the same exception
  is stored on **every row still active** and decoding stops (lines 89–94). The worker then ends
  each of those requests with an `error` event, `error_code="model_error"`, after whatever
  tokens it has already streamed. There is no retry and no bisection.
  Rows that had already stopped (EOS, their own `max_new_tokens`, cancellation, or a failed
  token callback) keep their own result.
- **Any other exception in the batch path: contained to the batch.** Something can raise
  after a successful prefill outside the two cases above: the mixed constrained/unconstrained
  `ValueError`, `PrefixConstraintProcessor.from_attention_mask`, `BatchRow` construction, or
  the loop that turns outcomes into responses. `_decode_batch` catches it, logs
  `batch_decode_failed` with the traceback, and records it on **every live row in that batch**
  that has no error of its own, including rows whose result had already been built. Each of
  those clients gets an `error` event with `error_code="model_error"` and a message naming the
  exception (for example `RuntimeError: ...`), after whatever tokens it had already streamed.
  Rows are not re-run, because re-running would repeat `token` events and timing. The call in
  `_serve_batch` is wrapped as a backstop that fails every row in the batch the same way. The
  worker keeps serving: later requests are admitted and decoded normally. Before this was
  contained, the exception reached the worker loop, every in-flight request ended with
  `worker_stopped`, the worker thread exited, and every later submit was rejected.

Per-row failures stay per row: a failed `prefill_started` send or a failed token callback
fails only that row. A slow client whose event queue stays full ends with `client_too_slow`
instead of `model_error`.

What this means in practice:

- One forward failure during decode, or one contained batch-path exception, fails up to
  `max_batch_size` in-flight requests, not one. No batch failure stops the worker.
- At batch size 1 (started with `--max-batch-size 1`; the shipped default is 8, see Defaults): the single active request fails
  with `model_error` and the worker keeps serving.
- A client that receives `model_error` after partial tokens cannot tell whether its own
  input caused it. Retrying the request alone is the safe response.

Tests (`tests/test_worker_batching.py`):

- `test_one_bad_request_does_not_fail_the_rest_of_the_batch`: prefill failure, bisected.
- `test_mid_decode_forward_failure_fails_every_active_row_and_the_worker_keeps_serving`:
  three active rows, the decode-step forward raises, all three end `model_error`, the worker
  stays alive and the next request completes.
- `test_exception_raised_inside_the_batch_path_fails_the_batch_not_the_worker`: `decode_batch`
  raises with two rows, both end `model_error` (not `worker_stopped`), the worker stays alive
  and the next request completes.
- `test_single_row_decode_failure_is_a_model_error_and_the_worker_keeps_serving`: one row at
  `max_batch_rows` 1 and 8, `model_error`, worker alive.
