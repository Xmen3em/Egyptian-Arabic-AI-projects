# P0 smoke results

| Run | Path | Valid JSON | Canonical example (`BILLING` / `HIGH`) |
|---|---|---:|---|
| v1, 2026-11-30 | `generate`, unconstrained | 17 / 20 original parser; 0 / 20 `review-reason-v1` | wrong: `OTHER` / `LOW` |
| v2, 2026-12-01 | `generate`, constrained | 20 / 20 | wrong: `DELIVERY` / `LOW` |
| v3, 2026-12-24 | server, constrained, zero-shot | 20 / 20 | wrong: `DELIVERY` / `LOW` |

**Task adequacy is not established.** No run is a held-out benchmark.

## Current serving path — v3, 2026-12-24

```powershell
.venv\Scripts\python -m evaluation.run_serving_smoke --output artifacts/public/smoke-v3.jsonl --summary artifacts/public/smoke-v3-summary.json
```

Each prompt is one request to the FastAPI app, built from `configs/runtime-v1.yaml` with no overrides. The runner refuses to overwrite an existing file, so a new run needs new names. Records are in `artifacts/public/smoke-v3.jsonl`; `artifacts/public/smoke-v3-summary.json` holds the counts and the model, config and prompt hashes.

| Measure | Result |
|---|---:|
| Valid JSON | 20 / 20 |
| Invalid JSON / request errors | 0 / 0 |
| Canonical example, routing | wrong: `DELIVERY`, expected `BILLING` |
| Canonical example, urgency | wrong: `LOW`, expected `HIGH` |
| Routing accuracy | 4 / 10 |
| Urgency accuracy | 5 / 10 |
| Urgency HIGH recall | 0 / 3 |

The accuracy rows come from scoring the saved v3 answers, without running the model again:

```powershell
.venv\Scripts\python -m evaluation.rescore_serving_smoke --records artifacts/public/smoke-v3.jsonl --output artifacts/public/smoke-v3-summary-v2.json
```

- **Valid JSON says nothing about quality here.** The constraint only lets the model emit canonical decision JSON.
- **Urgency 5 / 10 equals a constant answer.** All 10 urgency prompts got `LOW`, and 5 of the 10 labels are `LOW`.
- **`BILLING` and `PRODUCT` are never predicted.** That accounts for 5 of the 6 routing errors.
- **The battery hazard is missed.** The policy requires `PRODUCT` / `HIGH` with human review; the model answered `OTHER` / `LOW` with no review.
- **Where the labels come from.** 3 of the 10 ticket texts are reviewed cases in `data/policy_cases.json`. The other 7 are in `data/smoke-labels-v1.json`: a model drafted them from similar reviewed cases after seeing the v3 answers, and `initial_user` approved them unchanged on 2026-12-25. This is a single-reviewer set with no agreement measure.
- **Two summaries exist for v3.** `smoke-v3-summary.json` came first and scores only the 6 prompts labelled at the time (routing 0 / 3, urgency 1 / 3). `smoke-v3-summary-v2.json` scores all 20.
- **The server matches `generate`.** All 20 raw answers are identical to v2.
- **Not tested:** batched decoding (requests were sent one at a time), few-shot prompting, other hardware.

## Why the two parser results for v1 differ

1. v1 ran without constraints, so the model could write anything in `review_reason`.
2. The original parser accepted any string there, so 17 of 20 outputs passed.
3. `review-reason-v1` allows only an empty string or four fixed reasons, and the reason must agree with `needs_review`.
4. Of those 17 outputs, 16 have a reason outside the list and 1 has a valid reason with `needs_review=false`. With the 3 original failures, that is 0 of 20.
5. Constrained decoding builds its token trie from the same rules, so every completed output now passes.

## Original run — v1, 2026-11-30

## Scope

This is a **20-prompt loading/formatting smoke run**, not a held-out benchmark, macro-F1 evaluation, or latency benchmark. The author-created fixture is in `evaluation/smoke_prompts.json`; all outputs, including failures, are preserved in `artifacts/public/smoke-v1.jsonl`.

## Reproduction

`evaluation.smoke` overwrites its output file, so give it a path that does not exist:

```powershell
.venv\Scripts\python -m evaluation.smoke --config configs/smoke-v1.yaml --output artifacts/public/smoke-v4.jsonl
```

The current runner writes `review-reason-v2` records, verifies the model manifest, requires a chat template before generation, and flushes every completed record to preserve partial results on cancellation. These paths are unit-tested. The v2 run used the same command with `--constrained`. The system prompts were reworded on 2026-12-01, so a run today does not reproduce v1 exactly.

- Model: `Qwen/Qwen2.5-0.5B-Instruct`
- Revision: `7ae557604adf67be50417f59c2c2f167def9a775`
- Runtime: Python 3.12.6, Torch 2.15.0+cpu, Transformers 5.24.1, FP32 CPU
- Decoding: explicit greedy, seed 42, EOS IDs `[151645, 151643]`, output cap 64 new tokens
- Prompts hash: `89c61f6631c0f7f2e51b0744bafd089d39c13fe03c664321cc50514b2d6ff1cd`
- Model/tokenizer metadata hashes: `configs/model-manifest.json`

## Parser-version note

The 17/20 count is the **original smoke-run parser result**, preserved exactly. A later P0 guard fix added the bounded review-reason vocabulary and flag/reason consistency check; it did not change or regenerate these historical outputs. A future evaluation must report its parser/contract version and must not silently substitute the old 85% count for the stricter contract.

A separate no-generation revalidation report is stored at `artifacts/public/smoke-v1-revalidation.json`. Under `review-reason-v1`, **0/20** of these raw responses are valid: all 17 originally accepted records have uncontrolled or inconsistent review reasons, alongside the original three failures. The original JSONL is intentionally unchanged; these are different parser-version results, not a claim that the model was rerun. The future smoke runner uses `review-reason-v2` and records its parser/config/environment hashes.

```powershell
.venv\Scripts\python -m evaluation.revalidate_smoke
```

The historical table below describes the initial parser, **not** the current frozen schema.

## Observed outcomes

| Measure | Observed |
|---|---:|
| Records | 20 |
| Initial-parser schema-valid task JSON | 17 / 20 (85%) |
| Initial-parser valid routing responses | 8 / 10 |
| Initial-parser valid urgency responses | 9 / 10 |
| Invalid enum (`RETURN` rather than `RETURNS`) | 1 |
| Truncated / non-JSON outputs | 2 |
| Responses hitting 64-token cap | 2 |
| Median per-prompt wall time | 4.783 s |
| Mean per-prompt wall time | 4.693 s |
| Maximum per-prompt wall time | 7.533 s |
| Actual new-token range | 26–64 |

Timing covers one unpinned-load first run after model initialization and is observational only. It must not be compared with a later warm benchmark without matched setup and repeated runs.

## Quality warning

The canonical duplicate-charge message returned `OTHER` / `LOW` rather than policy-required `BILLING` / `HIGH`. Eight of the ten schema-valid routing outputs selected `OTHER`; other outputs produced long uncontrolled reasons and some responses did not respect the bounded reason vocabulary.

Therefore **P0 task adequacy is not established**. JSON validity alone is not task quality. No macro-F1 is calculated because these 20 prompts are not a reviewed held-out benchmark.

## Decision gate

Preserve this output unchanged as the zero-shot baseline candidate. Before any model-size change:

1. ~~Review the written policy and initial 30 cases with the user.~~ **Completed 2026-11-30:** all 30 approved unchanged by `initial_user`; single-reviewer policy acceptance only.
2. Build a separate reviewed validation set and evaluate frozen zero-shot and few-shot prompts on it.
3. Document a validation-based comparison before selecting a different pinned model size; do not tune from the later frozen test set.
4. Record any new model commit, tokenizer/template hashes, package versions, and the complete baseline.

The next phase should not begin LoRA training merely to hide a weak baseline. Strong frozen prompting baselines and reviewed validation evidence come first.
