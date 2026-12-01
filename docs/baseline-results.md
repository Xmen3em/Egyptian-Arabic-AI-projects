# P1 reviewed development baselines — 2026-11-30

## Scope

These are **validation-only** measurements on 20 original synthetic validation scenarios. The deterministic models fit on 20 separate original synthetic train scenarios. All 40 active records were explicitly approved unchanged by `initial_user`; there is one reviewer and no inter-reviewer agreement measurement. There are **zero test records**.

Artifacts:

- `data/development-v1.draft.json`: active source; the filename retains its original draft suffix but current records are reviewed.
- `artifacts/public/development-manifest-v1.json`: exact source/split/source-registry hashes, reviewer coverage, and near-duplicate candidate findings.
- `artifacts/public/baseline-validation-v1.json`: aggregate task-specific metrics, support, and package/config/data hashes.
- `artifacts/public/baseline-validation-v1.jsonl`: all 180 predictions (3 models × 3 targets × 20 validation scenarios).
- `artifacts/public/baseline-validation-v2.json` / `.jsonl`: same, with the train-only keyword baseline. Majority and TF-IDF metrics are identical to v1; v1 files are unchanged.

Reproduction:

```powershell
.venv\Scripts\python -m evaluation.validate_dataset data/development-v1.draft.json --manifest artifacts/public/development-manifest-v1.json
.venv\Scripts\python -m evaluation.run_baselines --data data/development-v1.draft.json --manifest artifacts/public/development-manifest-v1.json --config configs/baselines-v1.yaml --output artifacts/public/baseline-validation-v2.json --predictions artifacts/public/baseline-validation-v2.jsonl
```

## Deterministic configuration

- Majority: per-target most frequent reviewed-train label with deterministic ties.
- Keyword (v2, current): keywords are learned from reviewed **train** text only. A lower-cased word token is a keyword for a label when it occurs in a train record with that label and in no train record with another label; prediction counts distinct keyword hits per label, with ties and no-hit records falling back to the train majority order. `KeywordBaseline.fit` rejects any non-train record. It does not learn a review reason and does not establish semantic understanding.
- Keyword (v1, superseded): a hand-authored term list. 18 of its 40 terms occurred only in validation tickets (see `docs/quality-audit.md`), so its v1 scores below are contaminated and are kept only as the before value.
- TF-IDF: word 1–2-grams, original Unicode casing, L2 normalization, deterministic logistic regression (`random_state=42`, `max_iter=1000`), fit only on reviewed train.
- scikit-learn `1.9.1`, scipy `1.18.1`; exact third-party hashes are in `requirements-dev.lock`.
- Review decisions are independent for routing, urgency, and the dedicated review classifier. No OR/AND combination. Deterministic baselines do not predict review reasons; reason accuracy is not scored.
- Conditional task accuracy uses gold `needs_review=false`, not only records on which the model declined to abstain.

## Observed results

The table shows macro-F1 for routing/urgency, HIGH recall for urgency, review recall for the independent review classifier, and conditional task accuracy. Denominators and per-script results are in the JSON artifact.

| Model | Routing macro-F1 | Urgency macro-F1 | HIGH recall | Review recall | Conditional accuracy |
|---|---:|---:|---:|---:|---:|
| Majority | 0.0800 | 0.2366 | 0 / 4 = 0.0000 | 0 / 4 = 0.0000 | Routing 0.2500; urgency 0.5625 |
| Keyword v1 (contaminated, superseded) | 0.8592 | 0.8876 | 3 / 4 = 0.7500 | 4 / 4 = 1.0000 | Routing 0.9375; urgency 0.9375 |
| Keyword v2 (train-only) | 0.3905 | 0.4559 | 1 / 4 = 0.2500 | 0 / 4 = 0.0000 | Routing 0.5625; urgency 0.5625 |
| TF-IDF | 0.2889 | 0.2366 | 0 / 4 = 0.0000 | 0 / 4 = 0.0000 | Routing 0.3750; urgency 0.5625 |

The train-only keyword model (v2) finds 1 of 4 HIGH validation cases and none of the 4 review cases. The v1 figure (3 / 4) came from validation-only terms and is not a fair comparison. The majority and TF-IDF baselines miss all four. The Boolean review classifier uses the explicit `review_macro_f1` field; routing/urgency use task `macro_f1` and per-script macro-F1. No metrics were manually edited.

## Limitations and next gate

Twenty scenarios per split deliberately cover labels, review reasons, and scripts; this is not a natural frequency sample. The hand-authored keyword rules and fixture share policy vocabulary, so the keyword result is not an unbiased estimate on broader Egyptian Arabic tickets. The dataset has one initial surface per scenario, not matched four-form test groups. Review predictions and reason predictions are different capabilities; the deterministic baselines do not predict reasons.

These results do **not** establish frozen-test quality or justify LoRA training by themselves.

## Frozen prompt comparison

The predeclared comparison completed on the pinned Qwen2.5-0.5B-Instruct revision, CPU FP32, greedy decoding, with both EOS IDs and a 96-new-token cap. Candidate definitions were committed as `8ad1ceb` **before** generation. Four few-shot demonstrations are the fixed reviewed train IDs `dev_train_001` through `dev_train_004`; no validation record is a demonstration.

- `artifacts/public/prompt-validation-v1.json`: aggregate task-specific metrics and hashes.
- `artifacts/public/prompt-validation-v1.jsonl`: exactly 80 raw records (2 candidates × 2 tasks × 20 reviewed validation scenarios), including raw text/errors.
- Reproduction: `.venv\Scripts\python -m evaluation.run_prompt_baselines --data data/development-v1.draft.json --config configs/prompts-v1.yaml --output artifacts/public/prompt-validation-v1.json --predictions artifacts/public/prompt-validation-v1.jsonl`.

| Candidate | Routing macro-F1 | Valid routing | Urgency macro-F1 | Valid urgency | HIGH recall | Conditional accuracy (routing / urgency) |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot | 0.0000 | 0 / 20 | 0.0000 | 0 / 20 | 0 / 4 = 0.0000 | 0.0000 / 0.0000 |
| Few-shot | 0.3400 | 4 / 20 | 0.2143 | 17 / 20 | 0 / 4 = 0.0000 | 0.2500 / 0.4375 |

Zero-shot produced 38 schema-validation failures and two non-JSON errors; few-shot produced 19 schema-validation failures. Invalid responses remain in metric denominators. Few-shot parsing is better than zero-shot on this fixture, but its HIGH recall is **zero** and its task quality is below the keyword baseline. No generalized improvement or adapter-readiness claim follows.

Observed per-request wall-clock median across the 80 requests is 3.4618 seconds. This is an observational CPU run, not a warmed/repeated latency benchmark. Prompt/model/config/data hashes and exact reviewed counts are recorded in the aggregate artifact. This single comparison is not iterative prompt selection or unbiased test evidence; prompts were not modified after inspecting results.

## Step 2 constrained syntax comparison — 2026-12-01

The system prompts now explicitly require the JSON empty string for `needs_review=false`, one of the four enumerated reasons otherwise, and one compact valid example per task. A prefix trie enumerates only consistent policy outputs, with EOS allowed at a complete candidate. The runtime cap is 24 tokens; the longest canonical candidate is 19 tokens. Parser version remains `review-reason-v2`; policy labels and reviewed data are unchanged.

- New `artifacts/public/prompt-validation-v2.json` and `prompt-validation-v2.jsonl` preserve the 80-record constrained comparison; v1 files are unchanged.
- New `artifacts/public/smoke-v2.jsonl` contains 20 constrained smoke records.
- Valid JSON improved from the preserved **21/80** to **80/80**: zero-shot routing 20/20, zero-shot urgency 20/20, few-shot routing 20/20, few-shot urgency 20/20. Smoke is 20/20 valid.

This is a **schema-validity result, not evidence of task adequacy**. Few-shot HIGH urgency recall remains 0/4; few-shot routing macro-F1 is 0.4468 and urgency macro-F1 is 0.2444. No frozen-test or generalized quality improvement is claimed.
