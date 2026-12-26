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

## Dataset 2.0.0: both prompts on 149 validation tickets — 2026-12-25

Same frozen prompts, pinned model, constrained greedy decoding and baselines as above, on the 149 validation
tickets of [dataset 2.0.0](../data/development-v2.json) (34 HIGH, 47 needing review). Baselines still learn from
the same 20 train tickets. No prompt was changed after seeing these results, and no test ticket was used.

| System | Routing accuracy | Routing macro-F1 | Urgency accuracy | Urgency macro-F1 | HIGH recall |
|---|---:|---:|---:|---:|---:|
| Majority | 28 / 149 | 0.063 [0.045, 0.081] | 65 / 149 | 0.202 [0.175, 0.227] | 0 / 34 |
| Keyword (train-only) | 56 / 149 | 0.321 [0.250, 0.392] | 73 / 149 | 0.431 [0.347, 0.511] | 6 / 34 |
| TF-IDF | 42 / 149 | 0.243 [0.179, 0.301] | 65 / 149 | 0.202 [0.175, 0.227] | 0 / 34 |
| Zero-shot | 50 / 149 | 0.280 [0.205, 0.346] | 60 / 149 | 0.273 [0.209, 0.343] | 4 / 34 |
| Few-shot | 57 / 149 | 0.369 [0.291, 0.440] | 63 / 149 | 0.200 [0.172, 0.225] | 0 / 34 |

Paired differences on the same resampled tickets (95% interval, 10,000 resamples, seed 2026). The pairs were fixed
in code before any 2.0.0 prompt score was seen; the first pair is the main question.

| Difference | Routing macro-F1 | Urgency macro-F1 | HIGH recall |
|---|---:|---:|---:|
| Few-shot − zero-shot | **+0.089 [0.023, 0.162]** | **−0.073 [−0.141, −0.012]** | **−0.118 [−0.240, −0.026]** |
| Zero-shot − keyword | −0.041 [−0.141, 0.054] | **−0.158 [−0.253, −0.059]** | −0.059 [−0.222, 0.103] |
| Few-shot − keyword | +0.048 [−0.051, 0.143] | **−0.231 [−0.311, −0.148]** | **−0.176 [−0.310, −0.059]** |

Bold intervals exclude zero. They are not corrected for the nine comparisons, and the first row's routing and
urgency intervals end close to zero.

**What this shows**

- **Neither prompt is adequate.** Few-shot misses all 34 HIGH tickets and answers LOW 145 times out of 149. Zero-shot
  finds 4 of 34 and is wrong on 19 of its 23 HIGH answers.
- **The prompts trade off.** Few-shot routes better; zero-shot is better on urgency.
- **Neither prompt beats a keyword list learned from 20 tickets.** Routing is not distinguishable from it, and urgency is worse.
- **BILLING is the largest routing failure:** zero-shot finds 0 of 40 and few-shot 4 of 40, mostly sent to OTHER or DELIVERY.
- **Human review:** in the routing task both prompts flag 27 of the 47 tickets that need review, with 27 of 75
  (zero-shot) and 27 of 80 (few-shot) flags correct. In the urgency task they flag 2 and 0 of 47.

By label origin, macro-F1 (routing / urgency):

| Tickets | Zero-shot | Few-shot | Keyword |
|---|---:|---:|---:|
| Original 20 | 0.449 / 0.314 | 0.447 / 0.230 | 0.391 / 0.451 |
| New 129, model-drafted and human-approved | 0.237 / 0.265 | 0.355 / 0.195 | 0.309 / 0.429 |

The routing gap between the prompts comes from the new tickets; on the original 20 there is none. Those 20 are too few
to say whether that is chance or a real difference between the two groups. The original urgency figures differ from
the 1.0.0 results because `dev_validation_017` is NORMAL in 2.0.0.

**Limits:** synthetic tickets, one reviewer who approved the new labels with a model's proposal on screen, one model
wrote the 129 new tickets, one CPU run. This is validation, not test evidence.

**Artifacts:** [prompt report](../artifacts/public/prompt-validation-v3.json), [596 raw answers](../artifacts/public/prompt-validation-v3.jsonl),
[baseline report](../artifacts/public/baseline-validation-v3.json), [baseline predictions](../artifacts/public/baseline-validation-v3.jsonl),
[scores and intervals](../artifacts/public/quality-audit-v3.json).

**Consistency:** 596 of 596 answers were valid with 0 errors. Four workers shared one model with one torch thread each,
and the 80 answers on the original 20 tickets are identical to `prompt-validation-v2.jsonl`. The per-answer latency in
the raw file was measured under that load and is not a benchmark.

```powershell
.venv\Scripts\python -m evaluation.run_baselines --data data/development-v2.json --manifest artifacts/public/development-manifest-v2.json --splits configs/development-splits-v2.json --config configs/baselines-v1.yaml --output artifacts/public/baseline-validation-v3.json --predictions artifacts/public/baseline-validation-v3.jsonl
.venv\Scripts\python -m evaluation.run_prompt_baselines --data data/development-v2.json --manifest artifacts/public/development-manifest-v2.json --splits configs/development-splits-v2.json --config configs/prompts-v1.yaml --constrained --workers 4 --output artifacts/public/prompt-validation-v3.json --predictions artifacts/public/prompt-validation-v3.jsonl
.venv\Scripts\python -m evaluation.quality_audit --data data/development-v2.json --model-predictions artifacts/public/prompt-validation-v3.jsonl --output artifacts/public/quality-audit-v3.json
```

## Urgency prompt version 2: no improvement — 2026-12-26

Version 2 rewrites the urgency rules as an ordered checklist (HIGH, then NORMAL, then LOW), worded from
[the support policy](support-policy.md). Its few-shot variant uses four reviewed train tickets, two of them HIGH
(`dev_train_001`, `002`, `006`, `007`), picked by a fixed rule. The prompt, the demonstrations and the decision rule were
committed as `3855862` **before** any version 2 answer was generated. Same 149 validation tickets, model and constrained
greedy decoding as above. Routing was not changed or rerun.

| System | Urgency accuracy | Urgency macro-F1 | HIGH recall | NORMAL recall | LOW answers |
|---|---:|---:|---:|---:|---:|
| Version 1 zero-shot (default) | 60 / 149 | 0.273 [0.209, 0.343] | 4 / 34 | 3 / 50 | 121 / 149 |
| Version 1 few-shot | 63 / 149 | 0.200 [0.172, 0.225] | 0 / 34 | 0 / 50 | 145 / 149 |
| Version 2 zero-shot | 58 / 149 | 0.214 [0.169, 0.263] | 2 / 34 | 0 / 50 | 137 / 149 |
| Version 2 few-shot | 62 / 149 | 0.212 [0.173, 0.257] | 1 / 34 | 0 / 50 | 143 / 149 |
| Keyword baseline (train-only) | 73 / 149 | 0.431 [0.347, 0.511] | 6 / 34 | 22 / 50 | 89 / 149 |

Paired differences on the same resampled tickets (95% interval, 10,000 scenario-level resamples, seed 2026):

| Difference | Urgency macro-F1 | HIGH recall |
|---|---:|---:|
| **Deciding:** version 2 zero-shot − version 1 zero-shot | −0.059 [−0.126, 0.003] | −0.059 [−0.179, 0.051] |
| **Deciding:** version 2 few-shot − version 1 zero-shot | −0.061 [−0.124, −0.003] | −0.088 [−0.194, 0.000] |
| Version 2 few-shot − version 1 few-shot | 0.012 [−0.011, 0.050] | 0.029 [0.000, 0.097] |
| Version 2 zero-shot − keyword | −0.217 [−0.308, −0.122] | −0.118 [−0.277, 0.034] |
| Version 2 few-shot − keyword | −0.219 [−0.307, −0.127] | −0.147 [−0.294, 0.000] |

**Decision: version 1 zero-shot stays the default.** The rule was to change it only if the whole 95% interval of the
urgency macro-F1 difference was above zero. Neither variant meets it: both point estimates are below zero, and the
few-shot interval is entirely below zero, though only just.

**What this shows:** clearer rules and HIGH examples did not stop the model from answering LOW. Neither version 2 variant
ever answers NORMAL. No prompt tried so far beats the keyword baseline on urgency. This is evidence about these two
prompts on this model, not proof that no prompt can work.

**Limits:** the same model family wrote this prompt and drafted 129 of the 149 tickets, so the two are not independent;
one reviewer; those 129 labels are not blind; one CPU run; intervals are not corrected for two candidates. The few-shot
variant changes the rules and the demonstrations together, so their effects cannot be separated.

**Artifacts:** [comparison and decision](../artifacts/public/urgency-prompt-comparison-v1.json),
[version 2 report](../artifacts/public/prompt-validation-v4.json), [298 raw answers](../artifacts/public/prompt-validation-v4.jsonl)
(all valid, 0 errors), [version 1 answers](../artifacts/public/prompt-validation-v3.jsonl).

```powershell
.venv\Scripts\python -m evaluation.run_prompt_baselines --data data/development-v2.json --manifest artifacts/public/development-manifest-v2.json --splits configs/development-splits-v2.json --config configs/prompts-v2.yaml --tasks urgency --constrained --workers 4 --output artifacts/public/prompt-validation-v4.json --predictions artifacts/public/prompt-validation-v4.jsonl
.venv\Scripts\python -m evaluation.compare_prompts --data data/development-v2.json --v1-predictions artifacts/public/prompt-validation-v3.jsonl --v2-predictions artifacts/public/prompt-validation-v4.jsonl --output artifacts/public/urgency-prompt-comparison-v1.json
```

## Dataset 3.0.0: baselines on 233 train tickets instead of 20 — 2026-12-26

[Dataset 3.0.0](../data/development-v3.json) adds the 213 approved train scenarios. The 149 validation tickets and the
baseline settings (`configs/baselines-v1.yaml`) are unchanged, and the prompt answers are the ones already published.
The pairs and metrics were committed as `8e7aaa9` before any retrained baseline was scored.

| System | Routing correct | Routing macro-F1 | Urgency correct | Urgency macro-F1 | HIGH recall |
|---|---:|---:|---:|---:|---:|
| Keyword, 20 train tickets | 56 / 149 | 0.321 [0.250, 0.392] | 73 / 149 | 0.431 [0.347, 0.511] | 6 / 34 |
| **Keyword, 233 train tickets** | 79 / 149 | **0.492 [0.405, 0.571]** | 84 / 149 | **0.546 [0.458, 0.628]** | **13 / 34** |
| TF-IDF, 20 train tickets | 42 / 149 | 0.243 [0.179, 0.301] | 65 / 149 | 0.202 [0.175, 0.227] | 0 / 34 |
| TF-IDF, 233 train tickets | 45 / 149 | 0.145 [0.099, 0.189] | 80 / 149 | 0.393 [0.337, 0.446] | 0 / 34 |
| Version 1 zero-shot prompt (served) | 50 / 149 | 0.280 [0.205, 0.346] | 60 / 149 | 0.273 [0.209, 0.343] | 4 / 34 |
| Version 1 few-shot prompt | 57 / 149 | 0.369 [0.291, 0.440] | 63 / 149 | 0.200 [0.172, 0.225] | 0 / 34 |

Paired differences (95% interval, 10,000 scenario-level resamples, seed 2026). Bold intervals exclude zero. They are not
corrected for the twelve comparisons.

| Difference | Routing macro-F1 | Urgency macro-F1 | HIGH recall |
|---|---:|---:|---:|
| Keyword 233 − keyword 20 | **0.172 [0.062, 0.274]** | 0.116 [−0.006, 0.232] | 0.206 [−0.030, 0.432] |
| Keyword 233 − zero-shot prompt | **0.213 [0.105, 0.324]** | **0.273 [0.155, 0.385]** | **0.265 [0.034, 0.486]** |
| TF-IDF 233 − TF-IDF 20 | **−0.098 [−0.176, −0.017]** | **0.191 [0.135, 0.242]** | 0.000 [0.000, 0.000] |
| TF-IDF 233 − zero-shot prompt | **−0.135 [−0.221, −0.042]** | **0.120 [0.034, 0.200]** | **−0.118 [−0.240, −0.026]** |

**What this shows**

- **The keyword list from 233 tickets beats the served prompt on routing, urgency and HIGH recall.** It is now the score a
  trained model has to beat. It still misses 21 of 34 HIGH tickets, so it is not adequate either.
- **More labels clearly helped keyword routing.** Its urgency and HIGH recall also rose, but those intervals include zero.
- **TF-IDF routing got worse, and this is not a bug.** BILLING is the largest train group (71 of 233) and a validation ticket
  matches a median of 5 known features, so the classifier answers BILLING for 142 of 149 tickets. Five-fold prediction inside
  the train split does the same (220 of 233). The frozen settings do not weight classes. They were not changed after this result.

**Limits:** one model wrote most of the train and validation tickets (213 of 233 and 129 of 149), so they share vocabulary and a keyword list benefits from that.
Expect lower scores on real tickets. One reviewer approved the labels with the proposals on screen. Two validation tickets
are spelled close to a train ticket (`v2_validation_085`, `v2_validation_092`); without them the keyword scores are 0.501
and 0.548. This is validation, not test evidence, and no test ticket was used.

**Artifacts:** [comparison](../artifacts/public/training-size-comparison-v1.json),
[baseline report](../artifacts/public/baseline-validation-v4.json), [predictions](../artifacts/public/baseline-validation-v4.jsonl),
[manifest](../artifacts/public/development-manifest-v3.json).

```powershell
.venv\Scripts\python -m evaluation.promote_candidates --base data/development-v2.json --candidates data/development-v2.candidates.json --split train --dataset-version 3.0.0 --output data/development-v3.json --splits-output configs/development-splits-v3.json --manifest artifacts/public/development-manifest-v3.json
.venv\Scripts\python -m evaluation.validate_dataset data/development-v3.json --manifest artifacts/public/development-manifest-v3.json --splits configs/development-splits-v3.json
.venv\Scripts\python -m evaluation.run_baselines --data data/development-v3.json --manifest artifacts/public/development-manifest-v3.json --splits configs/development-splits-v3.json --config configs/baselines-v1.yaml --output artifacts/public/baseline-validation-v4.json --predictions artifacts/public/baseline-validation-v4.jsonl
.venv\Scripts\python -m evaluation.compare_training_size --data data/development-v3.json --small artifacts/public/baseline-validation-v3.jsonl --large artifacts/public/baseline-validation-v4.jsonl --prompts artifacts/public/prompt-validation-v3.jsonl --output artifacts/public/training-size-comparison-v1.json
```

## Character n-gram classifier — 2026-12-26

TF-IDF and logistic regression with balanced class weights, trained on the 233 train tickets of dataset 3.0.0. The grid,
the choosing rule and the success rule were committed as `e4b23df` in [the evidence file](evidence.md) before any run, and
the selected settings as `b36ad36` before validation was scored. The chosen model was scored on validation once.

**Choosing settings, train tickets only** (`GroupKFold` by scenario, 5 folds, 5 shuffles, mean scores):

| System | Routing macro-F1 | BILLING recall | Urgency macro-F1 | HIGH recall |
|---|---:|---:|---:|---:|
| **Character n-grams (chosen)** | **0.410** | 0.701 | **0.557** | 0.425 |
| Word n-grams | 0.330 | 0.656 | 0.541 | 0.454 |
| Keyword list, same folds | 0.310 | 0.817 | 0.413 | 0.142 |

Chosen settings: `char_wb` 2–4 for both tasks, C 30 for routing and C 10 for urgency. The routing choice is at the edge of
the grid. The grid was not extended.

**The single validation run, 149 tickets** (95% bootstrap intervals):

| System | Urgency macro-F1 | HIGH recall | Routing macro-F1 | BILLING recall |
|---|---:|---:|---:|---:|
| **Character classifier** | **0.707 [0.629, 0.776]** | **24 / 34 = 0.706 [0.543, 0.853]** | **0.677 [0.595, 0.748]** | 35 / 40 = 0.875 [0.763, 0.971] |
| Keyword list, 233 train tickets | 0.546 [0.458, 0.628] | 13 / 34 = 0.382 [0.219, 0.552] | 0.492 [0.405, 0.571] | 38 / 40 = 0.950 [0.871, 1.000] |
| Version 1 zero-shot prompt (served) | 0.273 [0.209, 0.343] | 4 / 34 = 0.118 [0.026, 0.240] | 0.280 [0.205, 0.346] | 0 / 40 = 0.000 |

| Paired difference | Urgency macro-F1 | HIGH recall | Routing macro-F1 | BILLING recall |
|---|---:|---:|---:|---:|
| Classifier − keyword list | **0.160 [0.061, 0.261]** | **0.324 [0.125, 0.517]** | **0.184 [0.086, 0.283]** | −0.075 [−0.209, 0.053] |
| Classifier − version 1 prompt | **0.434 [0.326, 0.535]** | **0.588 [0.371, 0.786]** | **0.397 [0.295, 0.498]** | **0.875 [0.763, 0.971]** |

**Decision: both tasks pass the success rule.** The character classifier replaces the keyword list as the score a trained
model must beat. The served prompt does not change.

- **HIGH:** 24 of 34 found, and 24 of its 27 HIGH answers are correct. It still misses 10.
- **BILLING:** recall is slightly lower than the keyword list, not distinguishably so, and precision is higher (0.66 against
  0.46). The keyword list reaches its recall by answering BILLING too often.
- **Weakest group:** OTHER recall is 0.40.

**The validation level is probably too optimistic.** The same model scores much lower on held-out train tickets: 0.410
against 0.677 on routing, and 0.557 against 0.707 on urgency. Usually it is the other way round.

- A smaller training set does not explain it. Fitted on fold-sized parts of train, validation still scores 0.615 and 0.693.
- Validation tickets are closer to train than train tickets are to each other: median closest similarity 0.243 against 0.212.
  One model wrote most of both splits. That fits the gap but does not prove it is the whole cause.
- The advantage over the keyword list appears on both the train folds and validation. The size of the scores is what is uncertain.
- For new tickets, the train-fold scores are the more cautious guide, and real customer messages may score lower than both.

**Limits:** single reviewer, labels not blind for 213 train and 129 validation tickets, validation used for earlier comparisons,
intervals not corrected for eight comparisons. The classifier does not predict human review. No test ticket was loaded.

**Artifacts:** [selection](../artifacts/public/classifier-selection-v1.json), [validation comparison](../artifacts/public/classifier-comparison-v1.json),
[predictions](../artifacts/public/classifier-validation-v1.jsonl), [gap diagnostic](../artifacts/public/classifier-gap-v1.json).

```powershell
.venv\Scripts\python -m evaluation.run_classifier select --data data/development-v3.json --manifest artifacts/public/development-manifest-v3.json --splits configs/development-splits-v3.json --config configs/classifier-v1.yaml --output artifacts/public/classifier-selection-v1.json
.venv\Scripts\python -m evaluation.run_classifier score --data data/development-v3.json --config configs/classifier-v1.yaml --selection artifacts/public/classifier-selection-v1.json --predictions artifacts/public/classifier-validation-v1.jsonl --output artifacts/public/classifier-comparison-v1.json
.venv\Scripts\python -m evaluation.classifier_gap --data data/development-v3.json --config configs/classifier-v1.yaml --selection artifacts/public/classifier-selection-v1.json --predictions artifacts/public/classifier-validation-v1.jsonl --output artifacts/public/classifier-gap-v1.json
```

## Human-review rule v1 — 2026-12-26

With `clf-v1`, the server sets `needs_review` from a frozen rule. It is true when the urgency classifier predicts HIGH,
when its top probability is below 0.56, when the gap to its second label is below 0.27, or when the keyword list predicts
HIGH and the classifier does not. The rule and its target were committed as `11f5e9d` in [the evidence file](evidence.md)
before any cut-off was chosen, and the frozen rule as `1f6ae90` before it was run on validation.

**Target:** at least 90% of HIGH tickets predicted HIGH or flagged, with the fewest flags.

| | HIGH tickets caught or flagged | All tickets flagged |
|---|---:|---:|
| Train folds, without the cut-offs | 118 / 240 = 49% | 22% |
| Train folds, chosen cut-offs (48 HIGH tickets, 5 repeats) | 216 / 240 = 90% | 809 / 1165 = 69% |
| **Validation, one run** | **32 / 34 = 94% [85%, 100%]** | **97 / 149 = 65% [57%, 72%]** |

**The target is met on validation, at a high price: about two of every three tickets go to a person.**

- The classifier finds 24 of the 34 HIGH tickets itself. The rule flags 8 of the 10 it misses, and to do that it also flags
  62 of the other 112 tickets that were not predicted HIGH.
- The interval reaches down to 85%, so a new set could fall below the target. Validation is also probably easier than
  new tickets (see the classifier section above). The train folds are the more cautious guide.
- **The rule does not find the policy's own review cases.** It flags 30 of the 47 tickets that need review under the policy
  (64%), about the same as its rate for all tickets (65%). It should not be read as a check for requests outside the
  policy, missing information or several requests at once.
- Doubt about the route alone does not flag a ticket.

**Artifacts:** [frozen rule](../artifacts/public/review-rule-v1.json), [manifest](../configs/review-rule-v1-manifest.json),
[choice on train folds](../artifacts/public/review-rule-selection-v1.json), [validation report](../artifacts/public/review-rule-validation-v1.json),
[flags per ticket](../artifacts/public/review-rule-validation-v1.jsonl). No test or external ticket was used.

```powershell
.venv\Scripts\python -m evaluation.review_rule choose --rule artifacts/public/review-rule-v1.json --manifest configs/review-rule-v1-manifest.json --output artifacts/public/review-rule-selection-v1.json
.venv\Scripts\python -m evaluation.review_rule report --output artifacts/public/review-rule-validation-v1.json --flags artifacts/public/review-rule-validation-v1.jsonl
```
