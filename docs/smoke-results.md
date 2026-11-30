# P0 smoke results — 2026-11-30

## Scope

This is a **20-prompt loading/formatting smoke run**, not a held-out benchmark, macro-F1 evaluation, or latency benchmark. The author-created fixture is in `evaluation/smoke_prompts.json`; all outputs, including failures, are preserved in `artifacts/public/smoke-v1.jsonl`.

## Reproduction

The reproduction command below uses a new output path, so it cannot overwrite the preserved historical artifact:

```powershell
.venv\Scripts\python -m evaluation.smoke --config configs/smoke-v1.yaml --output artifacts/public/smoke-v2.jsonl
```

The current runner writes `review-reason-v2` records, verifies the model manifest, requires a chat template before generation, and flushes every completed record to preserve partial results on cancellation. These paths are unit-tested; no second model generation run was made for the review fixes.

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
