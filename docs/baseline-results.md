# P1 reviewed development baselines — 2026-11-30

## Scope

These are **validation-only** measurements on 20 original synthetic validation scenarios. The deterministic models fit on 20 separate original synthetic train scenarios. All 40 active records were explicitly approved unchanged by `initial_user`; there is one reviewer and no inter-reviewer agreement measurement. There are **zero test records**.

Artifacts:

- `data/development-v1.draft.json`: active source; the filename retains its original draft suffix but current records are reviewed.
- `artifacts/public/development-manifest-v1.json`: exact source/split/source-registry hashes, reviewer coverage, and near-duplicate candidate findings.
- `artifacts/public/baseline-validation-v1.json`: aggregate task-specific metrics, support, and package/config/data hashes.
- `artifacts/public/baseline-validation-v1.jsonl`: all 180 predictions (3 models × 3 targets × 20 validation scenarios).

Reproduction:

```powershell
.venv\Scripts\python -m evaluation.validate_dataset data/development-v1.draft.json --manifest artifacts/public/development-manifest-v1.json
.venv\Scripts\python -m evaluation.run_baselines --data data/development-v1.draft.json --manifest artifacts/public/development-manifest-v1.json --config configs/baselines-v1.yaml --output artifacts/public/baseline-validation-v1.json --predictions artifacts/public/baseline-validation-v1.jsonl
```

## Deterministic configuration

- Majority: per-target most frequent reviewed-train label with deterministic ties.
- Keyword: hand-authored policy approximation using versioned terms. It does not learn a review reason and does not establish semantic understanding.
- TF-IDF: word 1–2-grams, original Unicode casing, L2 normalization, deterministic logistic regression (`random_state=42`, `max_iter=1000`), fit only on reviewed train.
- scikit-learn `1.9.1`, scipy `1.18.1`; exact third-party hashes are in `requirements-dev.lock`.
- Review decisions are independent for routing, urgency, and the dedicated review classifier. No OR/AND combination. Deterministic baselines do not predict review reasons; reason accuracy is not scored.
- Conditional task accuracy uses gold `needs_review=false`, not only records on which the model declined to abstain.

## Observed results

The table shows macro-F1 for routing/urgency, HIGH recall for urgency, review recall for the independent review classifier, and conditional task accuracy. Denominators and per-script results are in the JSON artifact.

| Model | Routing macro-F1 | Urgency macro-F1 | HIGH recall | Review recall | Conditional accuracy |
|---|---:|---:|---:|---:|---:|
| Majority | 0.0800 | 0.2366 | 0 / 4 = 0.0000 | 0 / 4 = 0.0000 | Routing 0.2500; urgency 0.5625 |
| Keyword | 0.8592 | 0.8876 | 3 / 4 = 0.7500 | 4 / 4 = 1.0000 | Routing 0.9375; urgency 0.9375 |
| TF-IDF | 0.2889 | 0.2366 | 0 / 4 = 0.0000 | 0 / 4 = 0.0000 | Routing 0.3750; urgency 0.5625 |

The keyword model has **no HIGH recall margin**: one of four HIGH validation cases is missed. The majority and TF-IDF baselines miss all four. The review-only Boolean macro-F1 and per-script macro-F1 are included in the JSON; a guard correction fixed review macro-F1 from incorrectly using routing classes. No metrics were manually edited.

## Limitations and next gate

Twenty scenarios per split deliberately cover labels, review reasons, and scripts; this is not a natural frequency sample. The hand-authored keyword rules and fixture share policy vocabulary, so the keyword result is not an unbiased estimate on broader Egyptian Arabic tickets. The dataset has one initial surface per scenario, not matched four-form test groups. Review predictions and reason predictions are different capabilities; the deterministic baselines do not predict reasons.

These results do **not** establish frozen-test quality or justify LoRA training by themselves. The remaining P1 comparison is the predeclared P0 zero-shot versus fixed reviewed-train few-shot prompts under the pinned model, with all raw outputs and failures preserved.
