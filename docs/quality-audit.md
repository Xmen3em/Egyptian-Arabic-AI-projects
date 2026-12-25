# Quality track: label audit, review, and fair baselines

Branch `quality/labels-eval` (off `4edb1b0`). No serving code changes; no labels changed.
All numbers come from:

```powershell
$env:PYTHONPATH="src;."; .venv\Scripts\python -m evaluation.quality_audit --output artifacts/public/quality-audit-v2.json
```

It reads `data/development-v1.draft.json` and the committed constrained predictions
`artifacts/public/prompt-validation-v2.jsonl`, reruns the three deterministic baselines, and
scores every system with the same `quality_metrics` code on the same 20 validation scenarios.
CIs: percentile bootstrap over `scenario_id`, 10,000 resamples, seed 2026 (from
`configs/evaluation-v1.yaml`).

## 1. Audit

Per-class counts (records; each record is labelled for both tasks):

| Split | Routing BILLING / DELIVERY / OTHER / PRODUCT / RETURNS | Urgency HIGH / LOW / NORMAL | needs_review true |
|---|---|---|---|
| train (20) | 4 / 3 / 4 / 5 / 4 | 3 / 11 / 6 | 4 |
| validation (20) | 5 / 3 / 4 / 5 / 3 | 4 / 11 / 5 | 4 |

Each review reason (multiple_intents, insufficient_information, outside_policy, safety_hazard)
has exactly one example per split. Classes have 3–5 validation examples, so one changed
prediction moves a class F1 by roughly 0.1–0.3.

Model confusion matrices (constrained, 20 validation scenarios):

Few-shot routing
| gold \ predicted | BILLING | DELIVERY | RETURNS | PRODUCT | OTHER | INVALID |
|---|---:|---:|---:|---:|---:|---:|
| BILLING | 0 | 2 | 0 | 1 | 2 | 0 |
| DELIVERY | 0 | 3 | 0 | 0 | 0 | 0 |
| RETURNS | 0 | 0 | 2 | 1 | 0 | 0 |
| PRODUCT | 0 | 0 | 0 | 1 | 4 | 0 |
| OTHER | 0 | 0 | 0 | 1 | 3 | 0 |

Few-shot urgency
| gold \ predicted | LOW | NORMAL | HIGH | INVALID |
|---|---:|---:|---:|---:|
| LOW | 11 | 0 | 0 | 0 |
| NORMAL | 4 | 0 | 1 | 0 |
| HIGH | 4 | 0 | 0 | 0 |

Zero-shot routing
| gold \ predicted | BILLING | DELIVERY | RETURNS | PRODUCT | OTHER | INVALID |
|---|---:|---:|---:|---:|---:|---:|
| BILLING | 0 | 5 | 0 | 0 | 0 | 0 |
| DELIVERY | 0 | 3 | 0 | 0 | 0 | 0 |
| RETURNS | 0 | 1 | 2 | 0 | 0 | 0 |
| PRODUCT | 0 | 0 | 0 | 2 | 3 | 0 |
| OTHER | 0 | 2 | 0 | 0 | 2 | 0 |

Zero-shot urgency
| gold \ predicted | LOW | NORMAL | HIGH | INVALID |
|---|---:|---:|---:|---:|
| LOW | 10 | 0 | 1 | 0 |
| NORMAL | 2 | 0 | 3 | 0 |
| HIGH | 3 | 0 | 1 | 0 |

Observations: few-shot predicts LOW for every HIGH and 4 of 5 NORMAL tickets; zero-shot routes
all 5 BILLING tickets to DELIVERY and calls 3 of 5 NORMAL tickets HIGH. Both under-use
BILLING; PRODUCT questions drift to OTHER.

The four HIGH validation tickets:

| Scenario | Ticket | Gold routing / review | Predicted urgency |
|---|---|---|---|
| dev_validation_001 | كشف البطاقة فيه خصمين لنفس الأوردر، ممكن تتحققوا؟ | BILLING, review=false  | majority=LOW, keyword=HIGH, tfidf=LOW, zero_shot=LOW, few_shot=LOW |
| dev_validation_003 | لقيت خصم على الكارت من متجركم وأنا ماطلبتش حاجة. | BILLING, review=false  | majority=LOW, keyword=HIGH, tfidf=LOW, zero_shot=LOW, few_shot=LOW |
| dev_validation_004 | عايز أعرف الشحنة وصلت فين، وكمان الدفع اتسحب مرتين عندي. | BILLING, review=true multiple_intents | majority=LOW, keyword=LOW, tfidf=LOW, zero_shot=LOW, few_shot=LOW |
| dev_validation_006 | شاحن اللابتوب بيصدر شرر من الكابل، أوقف استخدامه؟ | PRODUCT, review=true safety_hazard | majority=LOW, keyword=HIGH, tfidf=LOW, zero_shot=HIGH, few_shot=LOW |

## 2. Label review (all 40 records, both tasks; no labels changed)

Read against `docs/support-policy.md`. Decision is the project owner's.

**Conflicts with the written policy**
1. `dev_validation_004` routing `BILLING`: "where did the shipment get to, **and also** the payment was taken twice". Policy: "select the first clearly requested dominant intent". The first request is DELIVERY; BILLING matches "dominant" only if HIGH severity defines dominance. The policy text does not say which wins. Clarify the rule, then confirm the label.
   **Resolved:** `docs/support-policy.md` now says the tie-break is *dominant*, with HIGH-triggering intents first, and mention order only as the last resort. That is what all three reviewed `multiple_intents` labels already do (no code implements a tie-break). Applied here: the double payment is a duplicate charge, which triggers HIGH; shipment tracking without a reported failure is LOW. Rule 1 makes BILLING dominant, so the label stays `BILLING` / `HIGH` / `needs_review=true` / `multiple_intents`. No label changed.
2. `dev_train_009` urgency `NORMAL`: "the courier hasn't called and the order has been out for delivery since morning". No failure is reported; policy puts "ordinary tracking without a reported failure" under LOW.

**Ambiguous under the policy (reasonable people could differ)**
3. `dev_train_007` / `dev_validation_007` urgency `NORMAL`: receipt or shipping fee higher than shown. NORMAL fits "service failure", but an unexplained extra amount is close to "unrecognized charge" (HIGH).
4. `dev_train_004` routing `RETURNS`: a refund status question plus a missing return pickup. Already `multiple_intents`; BILLING is equally first.
5. `dev_validation_019` `OTHER`/LOW, `needs_review=false`: asks for internet-subscription offers, which the shop doesn't sell. LOW/OTHER is policy-consistent; `outside_policy` review is arguable.
6. `dev_validation_017` `PRODUCT`/LOW: warranty coverage for a damaged power button. A question, so LOW/PRODUCT fits, but the item is damaged (RETURNS/NORMAL if a repair or exchange is wanted).

**Metadata (script) errors, not task labels**
7. `dev_train_002` script `msa`: "لوحة المفاتيح دي بتدعم" is Egyptian Arabic.
8. `dev_train_013` script `msa`: "فيه كسر في العلبة وعايز إرجاع" is Egyptian Arabic.

Checked and consistent with the policy: the other 32 records, including all HIGH, safety, and outside-policy cases.

## 3. A bigger validation set (proposal; nothing generated)

**Update 2026-12-25:** drafts now exist in `data/development-v2.candidates.json` (see P1-01 and P1-04 in
[evidence](evidence.md)). One reviewer approved the 129 validation scenarios with the proposed labels on screen.
By the user's decision they entered development dataset 2.0.0 as single-reviewer labels, marked
`model_drafted_human_approved_not_blind`. The two blind human labellers below have not started, so there is no
Cohen's κ. Sections 1, 2 and 4 describe dataset 1.0.0.

Target ≥100 validation scenarios per task, with HIGH ≥20 and each review reason ≥10:
- **Write new original synthetic tickets** by stratified quota: route × urgency × script × review reason, at least 20 HIGH spread across duplicate charge, unrecognized charge, captured payment with no order, and safety hazard, plus near-miss negatives (overcharge, refund delay, polite double-charge wording).
- **Two independent human labellers per ticket**, blind to model output, then adjudication. Report Cohen's κ per task; only adjudicated agreements enter gold.
- **Model-assisted drafting is allowed only as `reviewer_status=draft`** with `label_source=model_assisted` in a separate file. It stays out of the gold manifest until you approve and a human has relabelled it.
- **Freeze the split first** (scenario-level, de-duplicated against train by near-duplicate text) and keep a separate frozen test set that tuning never touches.
- **Rewrite the keyword baseline from train text only** before using it as a comparison (done; see §4).

## 4. Baselines and model on the same validation set (with 95% bootstrap CIs)

| System | Routing macro-F1 | Urgency macro-F1 | HIGH recall (n=4) |
|---|---|---|---|
| baseline_majority | 0.080 [0.036, 0.124] | 0.237 [0.173, 0.286] | 0.000 [0.000, 0.000] |
| baseline_keyword v1 (contaminated) | 0.859 [0.610, 1.000] | 0.888 [0.601, 1.000] | 0.750 [0.000, 1.000] |
| baseline_keyword v2 (train-only) | 0.391 [0.187, 0.562] | 0.456 [0.236, 0.663] | 0.250 [0.000, 1.000] |
| baseline_tfidf | 0.289 [0.113, 0.422] | 0.237 [0.173, 0.286] | 0.000 [0.000, 0.000] |
| model_zero_shot_constrained | 0.449 [0.194, 0.607] | 0.330 [0.203, 0.475] | 0.250 [0.000, 0.800] |
| model_few_shot_constrained | 0.447 [0.213, 0.585] | 0.244 [0.173, 0.294] | 0.000 [0.000, 0.000] |

**The keyword baseline is contaminated by validation data.** 18 of its 40 keywords occur only
in validation tickets, never in train. They include every term behind its HIGH and review hits:
`خصمين` (val_001), `ماطلبتش` (val_003), `شرر` (val_006), `شخصي` (val_020), `كمان` (val_004),
`عدى`/`لسه عند` (val_009), `mesh 3aref` (val_005). They were added in `6ee1c79`. Its 0.859
routing and 0.888 urgency scores are therefore not evidence that keywords beat the model. A
train-only keyword baseline is needed before that comparison means anything.

**Fixed:** the keyword baseline now learns its keywords from train text only (`KeywordBaseline`, tests in `tests/test_baselines.py`). Re-run: routing 0.391, urgency 0.456, HIGH recall 1/4, review recall 0/4. Majority, TF-IDF and model rows are unchanged. `quality-audit-v1.json` keeps the old numbers; `quality-audit-v2.json` has the new ones. With train-only keywords, the keyword baseline is below both prompt candidates on routing (0.391 vs 0.449 / 0.447) and above both on urgency (0.456 vs 0.330 / 0.244); every interval still overlaps.

**Update 2026-12-25:** the same systems on the 149 validation tickets of dataset 2.0.0 are in
[baseline results](baseline-results.md). The two prompts now differ: few-shot is better on routing and worse on
urgency, and neither is adequate. The paragraph below describes the 20-ticket set only.

With n=20 every interval is wide. The two prompt candidates are indistinguishable on routing
(0.449 vs 0.447), and HIGH recall rests on 4 tickets: one hit moves it by 0.25.

## 5. Proposed changes and how to measure them (not implemented)

1. **Fix the measurement first:** a train-only keyword baseline, plus a ≥100-per-task validation set (§3). Expected effect: honest baselines and CIs roughly half as wide.
2. **Urgency rules in the prompt as a decision list**, checked in order (unrecognized/duplicate charge → HIGH; safety hazard → HIGH; failure → NORMAL; else LOW), plus a few-shot set that includes HIGH examples. Today's 4 demonstrations (`dev_train_001`–`004`) contain 2 HIGH, but few-shot still predicts LOW for all HIGH. Measure HIGH recall and urgency macro-F1 with paired bootstrap against zero-shot on the new validation set. **Done 2026-12-26, no improvement:** see [baseline results](baseline-results.md).
3. **Routing BILLING collapse in zero-shot:** add BILLING-specific cues (charge, deducted, card, receipt) to the route definitions. Measure BILLING recall and the BILLING→DELIVERY confusion count.
4. **If the prompt plateaus,** compare against a small fine-tuned classifier head or LoRA trained on the expanded train split only. Only adjudicated gold counts; success is a paired-bootstrap CI excluding zero on the frozen validation set.

Each change is tested one at a time against the frozen validation set, never the test set, with the paired scenario-level bootstrap defined in `configs/evaluation-v1.yaml`.
