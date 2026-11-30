# P1 Reviewed Development Data and Quality Baselines Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce 40 user-reviewed original development scenarios and reproducible routing/urgency/review baselines without touching a frozen test set.

**Architecture:** A versioned UTF-8 JSON source owns active `ScenarioRecord`s; review decisions update draft records with an append-only history and recompute the manifest. Deterministic baseline models fit only reviewed train records and emit task-specific validation predictions and aggregate metrics. Frozen prompt candidates reuse the pinned Qwen runner only after complete review.

**Tech Stack:** Python 3.12, Pydantic v2, PyYAML, pytest, scikit-learn (hash-locked), existing Torch/Transformers model stack.

**Spec:** `docs/superpowers/specs/2026-11-30-p1-reviewed-data-and-baselines-design.md`

## Global Constraints

- Exactly 40 new original scenarios: 20 train / 20 validation, one initial surface form each; all start `draft` and all require user review before quality claims or training.
- No policy/smoke text reuse, real tickets, Internet collection, frozen-test creation, paid Jobs, LoRA training, or publication.
- Review is atomic over text, routing, urgency, review outcome/reason, script, and dialect. Corrections return to draft and require explicit re-review; superseded records are not evaluation inputs.
- No `test` records. Dataset manifests and reports distinguish scenarios, surface forms, reviewer coverage, and reviewed denominators.
- Metrics follow `configs/evaluation-v1.yaml`; empty denominators are `null`, never zero. Separate review predictions for routing, urgency, and deterministic review classifiers; no OR/AND combination.
- Baselines fit only reviewed train and evaluate only reviewed validation. Raw validation predictions are allowed; no individual frozen-test outputs exist.
- Only two committed prompt candidates: P0 zero-shot and the same system prompts with deterministic reviewed-train demonstrations. No iterative test-driven selection.

## Review Focus

- Draft/rejected records leaking into fit or reported metrics — require eligibility filters and complete-review gates; test in Tasks 1, 2, and 4.
- Cross-split near-duplicates not caught by NFC/whitespace normalization — flag deterministic candidate pairs for human review without treating normalized text as semantic equivalence; test in Task 1.
- Missing review/reason coverage making metrics uninformative — validate the designed coverage matrix and report support/zero denominators; test in Tasks 1 and 3.
- TF-IDF feature/token choices changing multilingual results — freeze preprocessing/n-gram configuration and known-answer vectors; test in Task 3.
- Few-shot demonstrations accidentally copied from validation — select only stable reviewed-train IDs and validate before generation; test in Task 5.

---

### Task 1: Dataset source, manifest, and leakage gates

**Files:**
- Create: `src/egy_ticket_serving/datasets/__init__.py`, `src/egy_ticket_serving/datasets/manifest.py`
- Modify: `evaluation/validate_dataset.py`, `configs/dataset-v1.yaml`
- Create: `data/development-v1.draft.json`, `configs/development-splits-v1.json`, `artifacts/public/development-manifest-v1.json`
- Test: `tests/test_development_dataset.py` (leaky variants are generated from real records; no separate fixture needed)

**Interfaces:**
- Produces: `load_records(path: Path) -> list[ScenarioRecord]`, `eligible_records(records: Sequence[ScenarioRecord], split: Split) -> list[ScenarioRecord]`.
- Produces: `build_manifest(records_path: Path, splits_path: Path, sources_path: Path, created_at: str) -> DatasetManifest`.
- Produces: `validate_development(records, manifest, records_path: Path, splits_path: Path, sources_path: Path, expected_groups: int = 20) -> list[str]`.

- [ ] **Step 1: Write failing manifest and eligibility tests**

Test 40 authored records parse as draft, have unique scenario/surface IDs, and contain exactly 20 train/20 validation. Assert no test records, original-synthetic provenance, raw UTF-8 content hashes, and all required route/urgency/review-reason/script coverage in each split. Test draft/rejected exclusion, a scenario crossing splits, and an active manifest hash mismatch. Test a deterministic Unicode-normalized near-duplicate candidate is flagged for review without being declared semantically equivalent.

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv\Scripts\python -m pytest tests/test_development_dataset.py -v`
Expected: FAIL because development loader/manifest validation does not exist.

- [ ] **Step 3: Implement manifest, eligibility, and source**

Before implementation, create an isolated `p1/reviewed-baselines` branch from the current local `main` policy-review commit. Use the existing native project workspace as previously approved for this repository; do not push or add a remote.

Use existing `ScenarioRecord`, `DatasetManifest`, and `validate_records`. `eligible_records` returns only reviewed records in the requested split. Validate complete train/validation groups independently and do not require four forms for this development increment. Compute hashes from file bytes, never shell-interpolated Arabic. Add near-duplicate candidates to the manifest for reviewer inspection rather than auto-merging them. Author 40 new scenarios with balanced policy/script coverage; do not copy any policy/smoke text.

- [ ] **Step 4: Run validator and tests**

Run:
```powershell
.venv\Scripts\python -m pytest tests/test_development_dataset.py tests/test_dataset_contracts.py -v
.venv\Scripts\python -m evaluation.validate_dataset data/development-v1.draft.json --manifest artifacts/public/development-manifest-v1.json
```
Expected: PASS; report `surface_forms=40 scenarios=40 reviewed=0 draft=40 train=20 validation=20 test=0`. Any near-duplicate candidate is reported for review, not silently resolved.

- [ ] **Step 5: Commit**

```bash
git add docs/superpowers/specs/2026-11-30-p1-reviewed-data-and-baselines-design.md docs/superpowers/plans/2026-11-30-p1-reviewed-data-and-baselines.md src/egy_ticket_serving/datasets src/egy_ticket_serving/contracts/manifest.py evaluation/validate_dataset.py configs/dataset-v1.yaml configs/development-splits-v1.json data/development-v1.draft.json artifacts/public/development-manifest-v1.json tests/test_development_dataset.py
git commit -m "feat: add draft development dataset and manifest"
```

### Task 2: Explicit review decisions and correction history

**Files:**
- Create: `src/egy_ticket_serving/datasets/review.py`, `evaluation/review_dataset.py`
- Create: `data/review-decisions-v1.example.json`, `artifacts/private/review-history-v1.jsonl` (git-ignored)
- Test: `tests/test_dataset_review.py`

**Interfaces:**
- Consumes: `load_records`, `eligible_records`, manifest builder from Task 1.
- Produces: `apply_review_decisions(source: Path, decisions: Path, history: Path) -> ReviewSummary`.
- Decision: `{scenario_id, decision: reviewed|rejected|correct, reviewer_id, corrections?: {field: value}}`; exact known IDs and allowed editable fields only. `correct` requires corrections and always returns the record to draft; it never approves the corrected record.

- [ ] **Step 1: Write failing review-transition tests**

Assert explicit review changes only selected draft IDs and adds `reviewer_id`. Unknown IDs, missing reviewer ID, invalid labels, and attempts to alter scenario ID/split/provenance are errors. Corrections append old/new records with UTC timestamp and changed fields, recompute content hash, reset to draft, and require a second explicit review. Rejected records never enter eligible train/validation. A changed active source invalidates the prior manifest.

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv\Scripts\python -m pytest tests/test_dataset_review.py -v`
Expected: FAIL because review transitions do not exist.

- [ ] **Step 3: Implement atomic review workflow**

Validate each decision against `ScenarioRecord`; apply a batch only after every decision is valid. Preserve UTF-8, raw text, and append-only history outside public artifacts. Never infer approval from schema validity. Regenerate the manifest after changes. Keep user review interactive; the agent never self-approves a scenario.

- [ ] **Step 4: Run tests and dry-run validation**

Run:
```powershell
.venv\Scripts\python -m pytest tests/test_dataset_review.py tests/test_development_dataset.py -v
.venv\Scripts\python -m evaluation.review_dataset --help
```
Expected: PASS; CLI exposes `--source`, `--decisions`, `--history` and documents that decisions require explicit user approval.

- [ ] **Step 5: Commit**

```bash
git add src/egy_ticket_serving/datasets/review.py evaluation/review_dataset.py data/review-decisions-v1.example.json .gitignore tests/test_dataset_review.py
git commit -m "feat: add explicit dataset review workflow"
```

### Task 3: Frozen metrics and deterministic baselines

**Files:**
- Modify: `requirements-dev.in`, `requirements-dev.lock`, `pyproject.toml` if needed for an evaluation extra
- Create: `src/egy_ticket_serving/evaluation/__init__.py`, `src/egy_ticket_serving/evaluation/metrics.py`, `src/egy_ticket_serving/evaluation/baselines.py`
- Create: `configs/baselines-v1.yaml`, `evaluation/run_baselines.py`
- Test: `tests/test_quality_metrics.py`, `tests/test_baselines.py`

**Interfaces:**
- Consumes: `eligible_records(records, Split.TRAIN|VALIDATION)` from Task 1.
- Produces: `Prediction` with scenario/surface/script, `task: routing|urgency|review`, predicted label, gold label, `needs_review`, review reason, validity.
- Produces: `quality_metrics(predictions: Sequence[Prediction]) -> dict` with support, macro-F1, HIGH recall where applicable, review coverage/recall/precision, conditional accuracy, and per-script results.
- Produces: `run_baselines(train: Sequence[ScenarioRecord], validation: Sequence[ScenarioRecord], config: BaselineConfig) -> BaselineReport`.

- [ ] **Step 1: Write known-answer metric and model tests**

Assert macro-F1 over all five routes/three urgency classes including absent predictions, explicit HIGH recall numerator/denominator, invalid prediction retention, review precision/recall denominators, conditional accuracy on gold `needs_review=false`, and `null` for zero denominators. Assert deterministic review predictions remain separate per task. For TF-IDF, assert reproducible vocabulary/vectors on a tiny Arabic/Latin fixture and no validation record influences fitted vocabulary or IDF. Majority and keyword review predictions are explicit and deterministic.

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv\Scripts\python -m pytest tests/test_quality_metrics.py tests/test_baselines.py -v`
Expected: FAIL because metrics/baselines do not exist.

- [ ] **Step 3: Pin scikit-learn and implement baselines**

Add `scikit-learn` to the development/evaluation requirements, regenerate hashes with pip-tools `--allow-unsafe --generate-hashes`, install only from the updated lock, and record the resolved version. Use a documented TF-IDF configuration with Unicode-preserving preprocessing, frozen n-gram range, deterministic vocabulary, and no random fitting. Fit independent routing/urgency/review classifiers only on eligible train. Emit per-record validation predictions and task-specific aggregate metrics. Keyword rules are a versioned policy approximation, not learned truth.

- [ ] **Step 4: Verify known answers and full suite**

Run:
```powershell
.venv\Scripts\python -m pytest tests/test_quality_metrics.py tests/test_baselines.py -v
.venv\Scripts\python -m pytest -q
```
Expected: PASS, including exact known metric values and unchanged fit across validation reorderings.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml requirements-dev.in requirements-dev.lock src/egy_ticket_serving/evaluation evaluation/run_baselines.py configs/baselines-v1.yaml tests/test_quality_metrics.py tests/test_baselines.py
git commit -m "feat: add deterministic quality baselines"
```

### Task 4: User review and reported baseline evidence

**Files:**
- Modify: `data/development-v1.draft.json`, `artifacts/public/development-manifest-v1.json`
- Create: `artifacts/public/baseline-validation-v1.json`, `artifacts/public/baseline-validation-v1.jsonl`
- Modify: `docs/evidence.md`, `docs/commands.md`
- Create: `docs/baseline-results.md`
- Test: `tests/test_baseline_evidence.py`

**Interfaces:**
- Consumes: explicit user-approved review decisions and reviewed-only baselines from Tasks 1–3.
- Produces: a versioned validation report containing hashes, package versions, reviewed counts, task-specific metrics/support, and draft exclusions.

- [ ] **Step 1: Write failing evidence-gate test**

Attempt `run_baselines` with a draft/rejected validation record and require an explicit error before writing a quality report. Assert output includes dataset/manifest/config hashes, exact reviewed denominators, no test data, and a `validation_not_frozen_test` label. Assert no reviewed-quality claim exists while `reviewed < 40`.

- [ ] **Step 2: Run test to verify failure**

Run: `.venv\Scripts\python -m pytest tests/test_baseline_evidence.py -v`
Expected: FAIL because the CLI/evidence gate does not exist.

- [ ] **Step 3: Implement evidence gate, then review all 40 records**

Present each scenario and labels in small batches. Apply only explicit user decisions through Task 2. Do not silently change labels or self-approve. Stop for corrections/re-review as needed. Run the baseline CLI only after `reviewed=40 draft=0 rejected=0` and manifest validation succeeds.

- [ ] **Step 4: Run real baseline and record negative results**

Run:
```powershell
.venv\Scripts\python -m evaluation.review_dataset --help
.venv\Scripts\python -m evaluation.validate_dataset data/development-v1.draft.json --manifest artifacts/public/development-manifest-v1.json
.venv\Scripts\python -m evaluation.run_baselines --data data/development-v1.draft.json --manifest artifacts/public/development-manifest-v1.json --config configs/baselines-v1.yaml --output artifacts/public/baseline-validation-v1.json --predictions artifacts/public/baseline-validation-v1.jsonl
.venv\Scripts\python -m pytest -q
```
Expected: 40 reviewed, 20 train/20 validation, zero test; raw validation predictions plus aggregate task-specific metrics. Actual results may be weak and must not be rewritten.

- [ ] **Step 5: Commit**

```bash
git add data/development-v1.draft.json artifacts/public/development-manifest-v1.json artifacts/public/baseline-validation-v1.json artifacts/public/baseline-validation-v1.jsonl evaluation/run_baselines.py docs/evidence.md docs/commands.md docs/baseline-results.md tests/test_baseline_evidence.py
git commit -m "test: record reviewed validation baselines"
```

### Task 5: Frozen zero-shot/few-shot validation comparison

**Files:**
- Create: `configs/prompts-v1.yaml`, `evaluation/run_prompt_baselines.py`
- Create: `artifacts/public/prompt-validation-v1.json`, `artifacts/public/prompt-validation-v1.jsonl`
- Modify: `docs/baseline-results.md`, `docs/evidence.md`, `docs/commands.md`
- Test: `tests/test_prompt_baselines.py`

**Interfaces:**
- Consumes: reviewed train/validation records, existing strict output parsers, model manifest/environment pin, and quality metrics.
- Produces: deterministic prompt rendering and two explicitly identified candidate reports; no API/service implementation.

- [ ] **Step 1: Write failing prompt-candidate tests**

Assert zero-shot messages exactly preserve the existing P0 system prompts and few-shot changes only the user message by adding demonstrations. Four demonstrations are selected by stable scenario-ID order from the committed reviewed-train allowlist. Validation IDs and draft/rejected train records are rejected as demonstrations. Both tasks produce only their own strict schema; no two-call orchestration. Candidate configuration and prompt hashes are recorded.

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv\Scripts\python -m pytest tests/test_prompt_baselines.py -v`
Expected: FAIL because candidate selection/rendering does not exist.

- [ ] **Step 3: Implement and freeze candidate configuration**

Commit `prompts-v1.yaml` with P0 prompt identity/hash, four reviewed-train demonstration IDs, explicit greedy generation, both EOS IDs, output/input limits, and two candidates only. Reuse `parse_routing`/`parse_urgency`; invalid generations remain errors. Do not run comparative generation before committing the candidate definitions and confirming complete review.

- [ ] **Step 4: Run pinned validation comparison**

Run:
```powershell
.venv\Scripts\python -m pytest tests/test_prompt_baselines.py -v
.venv\Scripts\python -m evaluation.run_prompt_baselines --data data/development-v1.draft.json --config configs/prompts-v1.yaml --output artifacts/public/prompt-validation-v1.json --predictions artifacts/public/prompt-validation-v1.jsonl
```
Expected: exactly two candidates × two tasks × 20 reviewed validation records, plus generation errors if any. Preserve raw outputs and label validation reuse/selection limitations. Do not overwrite P0 smoke artifacts.

- [ ] **Step 5: Verify, document, and commit**

Run full tests and validators; document actual macro-F1/HIGH recall/review/validity metrics, support, prompt hashes, and negative outcomes. No test-set or generalized Egyptian Arabic quality claim.

```bash
git add configs/prompts-v1.yaml evaluation/run_prompt_baselines.py artifacts/public/prompt-validation-v1.json artifacts/public/prompt-validation-v1.jsonl docs/baseline-results.md docs/evidence.md docs/commands.md tests/test_prompt_baselines.py
git commit -m "test: compare frozen validation prompt baselines"
```

## Completion gate

P1 is complete only when all 40 active records are explicitly reviewed, the manifest/leakage checks pass, deterministic and two-candidate validation results are preserved with exact reproduction commands, and limitations are documented. If review or model quality blocks completion, mark it honestly and do not start LoRA training to conceal the gap. P2 is separately planned and reviewed.
