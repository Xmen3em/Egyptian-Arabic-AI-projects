# P1 reviewed development data and quality baselines — design

**Status:** approved direction, 2026-11-30. User approved the reviewed-first increment with “ok” after the design was presented.

## Intent

Turn the approved support policy into small, reproducible development evidence before any adapter training. Establish whether simple and prompted baselines can perform the two explicit tasks without treating JSON validity as task quality.

## Scope and constraints

- Author **40 new original synthetic scenarios**: 20 train and 20 validation. Each has **one initial surface form**, so this increment contains 40 records, not up to 160. Do not copy policy acceptance cases, smoke prompts, or future test scenarios.
- No frozen test records are created in this increment. Future test custody remains separate, private during development, and aggregate-only after evaluation.
- Begin every scenario as `draft` with no reviewer ID. Only explicit user review can change it to `reviewed` using the non-personal reviewer ID `initial_user`. **All 40 records must be reviewed before P1 quality evidence is reported.** Draft records may be used only for pipeline/debug checks, never for quality claims or adapter training.
- Initial scenarios use Egyptian Arabic, MSA, code-switching, or Arabizi as appropriate. Four matched forms per scenario are required for the later test set, not for this small development increment. Report scenario and surface-form counts separately.
- Keep all variants of one scenario in one split. Check exact raw hashes and normalized duplicates before accepting records. No Internet collection, external source claims, real customer tickets, paid Jobs, LoRA training, or publication.
- Reports disclose one reviewer and the actual reviewed denominator. Quality metrics require 40 reviewed records; draft/rejected records may appear only in pipeline/debug checks with their ineligible status explicit.

## Approaches

1. **Selected: reviewed-first small increment.** Build 40 new scenarios, review them in explicit batches, and measure baselines. Fast feedback and bounded review effort; it does not prove broad Egyptian Arabic quality.
2. **Full 600-scenario target first.** Matches the long-term target but delays evidence and requires substantially more review before evaluating the policy.
3. **Unreviewed automatic labels at scale.** Cheaper collection but cannot support the project's reviewed-data claims. Automatic labels remain drafts and are not a substitute for review.

## Dataset and review workflow

- Add a UTF-8 JSON/JSONL source using the existing `ScenarioRecord` contract: scenario/surface IDs, exact text, script/dialect, both labels, review outcome/reason, split, original-synthetic provenance, generation method, reviewer status/ID, policy version, and exact content hash.
- Add deterministic authoring/import tooling to compute raw SHA-256 hashes from file contents, validate uniqueness and split isolation, and produce a versioned dataset manifest. Never pass Arabic text through shell interpolation.
- Add a review workflow that accepts explicit case decisions and refuses unknown IDs, silent status changes, or missing reviewer IDs. Preserve rejected/changed cases rather than erasing history.
- Validate reviewed status separately from structural validity. A release/report may contain drafts only when clearly labeled and excluded from any “reviewed data” claim.
- Cover the written policy's difficult constructions and opposing intents. Include the canonical duplicate-charge policy as a newly authored development scenario only if its wording is not copied from the policy/smoke fixtures.
- Each split deliberately contains all five routes, all three urgency levels, positive HIGH examples, review/no-review examples, every declared review reason, and all four scripts. With 20 records per split, these are coverage fixtures rather than a natural frequency estimate; report support counts prominently and do not infer population prevalence.

## Review and version semantics

- `reviewed` is atomic for the complete record: text, routing, urgency, needs-review outcome/reason, and script/dialect metadata. The schema does not support partial field-level approval. Rejected or still-draft records are ineligible for baseline fitting, reported quality evaluation, and training.
- The active dataset source contains exactly one current record per scenario. Before user review, the source remains draft. When a reviewer requests a correction, append the old record and the corrected draft to a local review-history JSONL with UTC timestamp, reviewer ID, and changed fields; then update the active record to the corrected draft. The correction must be explicitly reviewed again before it becomes eligible.
- Rejections remain in the active source with `rejected` status and are excluded from eligible counts and baseline fitting/evaluation. A replacement gets a new scenario ID and its own draft review. No rejected or superseded record is silently deleted.
- The manifest hashes the exact active source, split assignments, empty source registry, policy version, reviewer coverage, and complete split declarations. The reproduction command selects the same active manifest; historical drafts are not evaluation inputs.

## Baselines and evaluation

- Implement deterministic majority, explicit keyword, and TF-IDF baselines for **three targets independently: routing, urgency, and `needs_review`**. Fit only on reviewed train records; evaluate on reviewed validation records. Deterministic baselines do not predict `review_reason`; it is `null` in their internal prediction records, reason accuracy is not scored, and that limitation is reported. The strict generative model-output schema is unchanged.
- Implement routing and urgency macro-F1, HIGH recall with numerator/denominator, review coverage/recall/precision, and conditional task accuracy on gold `needs_review=false`. Invalid/missing predictions remain errors in the denominator.
- Report review metrics **separately for routing, urgency, and the deterministic review classifier**. Do not combine separate routing/urgency review predictions with OR or AND. Each task's conditional task accuracy uses only gold records with `needs_review=false`, as frozen in the evaluation contract; it does not mean conditional-on-not-abstaining.
- The baseline report defines its denominator explicitly: all 40 records reviewed, 20 reviewed train, and 20 reviewed validation. Empty classes/zero denominators are reported as `null` with numerator/denominator, never silently converted to zero.
- Report per-script counts and metrics. Pair comparisons by `scenario_id`; do not treat language variants as independent scenarios.
- Add a small unit-checked fixture with known metric values and a deterministic TF-IDF fixture. Dependency choice must remain hash-locked; prefer a small documented implementation only if it does not compromise reproducibility.
- Persist raw validation predictions and an aggregate JSON report with dataset/model/config hashes, reviewer coverage, package versions, and command identity. No individual frozen-test data is involved.
- Evaluate exactly two prompt candidates after all 40 records are reviewed: (1) the unchanged P0 `ROUTING_SYSTEM`/`URGENCY_SYSTEM` zero-shot prompts; (2) those unchanged system prompts plus a deterministic set of reviewed train demonstrations. Few-shot uses four train records chosen by stable scenario-ID order from a versioned, coverage-checked allowlist; validation records are never demonstrations. Both candidate definitions and their hashes are committed before the comparative run.
- This is one validation comparison, not iterative prompt tuning or unbiased test performance. Report validation reuse/selection limitations explicitly. Any later prompt candidate requires a new version and validation-only experiment; no test output may select it.
- Explicit greedy decoding, pinned model/tokenizer/template, and the existing strict task schemas remain mandatory. Each request performs only routing or urgency, with its own review decision.

## Deliverables and gates

1. Dataset source/review/manifest commands and regression tests, with 40 draft scenarios and documented provenance.
2. User-reviewed scenarios with actual review counts recorded in evidence. Draft data may support engineering checks but not a reviewed-quality claim.
3. Deterministic baseline runner, known-answer metric tests, raw validation predictions, and aggregate report.
4. Pinned validation prompt comparison if the reviewed data supports it; otherwise record the blocked quality gate without inventing results.
5. Documentation of counts, limitations, negative results, exact reproduction commands, and the remaining lack of a frozen test set.

P1 does not complete merely because schemas or metrics exist. A quality claim requires reviewed evaluation records and reproducible results. P2 generation/KV caching remains a separate implementation phase.
