# P0 Scope and Reproducibility Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a reproducible P0 repository with a written support policy, reviewable data contracts, an exact environment/model manifest, and a 20-prompt smoke result without making unsupported quality claims.

**Architecture:** A dependency-light Python package owns policy, dataset schemas, and manifests. A separate smoke runner uses the pinned Transformers model and chat template, while tests and evaluation remain usable with a small fixture model. Internet ingestion and training are outside P0; provenance schemas and a source-approval gate prepare them.

**Tech Stack:** Python 3.12, Pydantic, PyYAML, pytest, PyTorch, Transformers, huggingface_hub, JSON/JSONL, Git.

**Spec:** `docs/superpowers/specs/2026-11-29-egy-ticket-serving-design.md`

## Global Constraints

- Work only inside `E:\Egyptian Arabic AI projects`; use a new `.venv`, never another project's environment.
- Routing labels are exactly `BILLING`, `DELIVERY`, `RETURNS`, `PRODUCT`, `OTHER`; urgency labels are `LOW`, `NORMAL`, `HIGH`.
- One scenario group's variants never cross splits. Initial targets are 400/100/100 scenario groups, not inflated surface-form counts.
- Every test scenario eventually has Egyptian Arabic, MSA, code-switched, and Arabizi forms. P0 creates only a small reviewed-policy fixture and does not claim dataset completion.
- Initial labels are `draft`; only the user's review can make them `reviewed`. Generated/Internet-derived provenance is explicit.
- No real customer tickets or Internet collection in P0. Add source-registry validation only; sources need separate approval before fetching.
- The model candidate is `Qwen/Qwen2.5-0.5B-Instruct`; freeze its resolved SHA and tokenizer/chat-template hashes only after a successful smoke run.
- The model's sampling defaults are not the benchmark contract. Use greedy decoding and EOS IDs `[151645, 151643]` explicitly.
- Public Space/training/publication are not part of P0. No billable Jobs, external uploads, or public repository creation.
- Test custody is aggregate-only after the full test set is reviewed. P0 uses smoke fixtures, never the later hidden test set.

## Review Focus

- Negated, quoted, or multi-intent tickets: the policy must not turn keywords into labels; pinned by policy fixture tests in Task 2.
- Unicode/Arabic whitespace and visually similar text: exact-content hashes and normalized duplicate comparisons must be distinct; tested in Task 3.
- Scenario leakage across splits and repeated surface IDs: reject even when text differs; tested in Task 3.
- Unapproved source URLs or unclear licenses: reject before any HTTP operation; tested in Task 3.
- Missing tokenizer template, changed model revision, or sampling defaults: fail loudly rather than run an unreproducible smoke test; tested in Task 4/5.
- Incomplete/cancelled/failed smoke generations: record errors and actual new-token counts instead of pretending every response is valid JSON; tested in Task 5.

---

### Task 1: Repository, license, environment, and verification commands

**Files:**
- Create: `pyproject.toml`
- Create: `requirements-dev.in`, `requirements-model.in`
- Create: `.gitignore`, `.gitattributes`, `LICENSE`, `NOTICE.md`
- Create: `README.md`, `CONTRIBUTING.md`
- Create: `Makefile` (optional convenience, not required on Windows; omit if PowerShell commands are canonical)
- Create: `src/egy_ticket_serving/__init__.py`
- Create: `tests/__init__.py`, `tests/test_project.py`
- Create: `configs/runtime-v1.yaml`, `docs/commands.md`

**Interfaces:**
- Produces: importable `egy_ticket_serving`, `pytest` test discovery, `python -m pip install -e ".[dev]"`, and deterministic paths for later tasks.
- Dependency separation: core `pydantic>=2,<3`, `PyYAML>=6,<7`; dev `pytest>=8,<10`, `pip-tools>=7,<8`; model extra `torch`, `transformers`, `huggingface_hub`, `safetensors`, `accelerate`. Resolve exact compatible versions during Task 4 and lock them; do not guess a Transformers cache API now.

- [ ] **Step 1: Write the failing project-metadata test**

`tests/test_project.py` asserts `importlib.metadata.version("egy-ticket-serving") == "0.1.0"`, `LICENSE` exists, README contains `P0`, `Qwen2.5-0.5B-Instruct`, `single-reviewer`, and no checked-in `.env`/model-cache files exist.

- [ ] **Step 2: Run the test and verify it fails**

Run: `python -m pytest tests/test_project.py -v`
Expected: collection/metadata failure because the package/project metadata does not exist.

- [ ] **Step 3: Create minimal packaging and repository files**

Use `pyproject.toml` with setuptools and `package-dir={"": "src"}`. Include `README`, contribution/review policy, MIT code license, separate Qwen Apache-2.0 attribution, and placeholder-free commands. Ignore `.venv/`, `.env*`, `__pycache__/`, `.pytest_cache/`, model caches, `artifacts/private/`, raw credentials, and generated benchmark outputs. `runtime-v1.yaml` declares initial limits: 500 characters, 64 new tokens, bounded queue/active slots (initially 32/4 for API design only), policy version `1.0.0`, and no prompt logging.

- [ ] **Step 4: Create a fresh environment and run the test**

Run:
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip pip-tools
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest tests/test_project.py -v
```
Expected: PASS. Record Python/platform details; do not repair global Python.

- [ ] **Step 5: Commit**

```bash
git init
git add pyproject.toml requirements-dev.in requirements-model.in .gitignore .gitattributes LICENSE NOTICE.md README.md CONTRIBUTING.md Makefile src tests configs docs
git commit -m "chore: establish reproducible project skeleton"
```

### Task 2: Written support policy and 30 policy-acceptance cases

**Files:**
- Create: `docs/support-policy.md`
- Create: `data/policy_cases.json`
- Create: `src/egy_ticket_serving/contracts/policy.py`
- Create: `tests/test_policy.py`
- Create: `evaluation/validate_policy.py`

**Interfaces:**
- Produces: `RoutingLabel(StrEnum)`, `UrgencyLabel(StrEnum)`, `load_policy_cases(path: Path) -> list[PolicyCase]`, `validate_policy_cases(cases: Sequence[PolicyCase]) -> list[str]`.
- Each case: `case_id`, Arabic/Arabizi `text`, expected `routing`, `urgency`, `needs_review`, `review_reason`, `rationale`, optional `counterexample_of`, `review_status`.
- All 30 begin `draft`; no `reviewed` status is inferred. CLI returns nonzero for structural errors or fewer than 30 cases, but prints review coverage separately without treating draft cases as malformed.

- [ ] **Step 1: Write failing policy fixtures/tests**

Test exactly 30 unique cases, at least five examples per route, all urgency values, at least six negation/ambiguous/counterexample cases, and the canonical duplicate-charge text mapped to `BILLING`/`HIGH`. Test that quoted requests and `مش عايز ألغي` are not automatically RETURNS/HIGH, and duplicate-charge review is not forced when the message is otherwise clear. Test an unknown label and duplicate ID are rejected.

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv\Scripts\python -m pytest tests/test_policy.py -v`
Expected: FAIL because policy module/data do not exist.

- [ ] **Step 3: Implement policy, fixtures, and validator**

Write explicit precedence and counterexamples from the design, including multi-intent handling and human review. Use typed Pydantic validation; keep policy text separate from label enums. Include the canonical example and matched Arabic/Arabizi forms without claiming four-form test coverage. `validate_policy_cases` returns human-readable structural/coverage errors.

- [ ] **Step 4: Run validator and tests**

Run:
```powershell
.venv\Scripts\python -m pytest tests/test_policy.py -v
.venv\Scripts\python -m evaluation.validate_policy data/policy_cases.json
```
Expected: PASS; CLI prints `cases=30`, `reviewed=0`, `draft=30` and exits successfully.

- [ ] **Step 5: Commit**

```bash
git add docs/support-policy.md data/policy_cases.json src/egy_ticket_serving/contracts tests/test_policy.py evaluation/validate_policy.py
git commit -m "docs: define ticket policy and acceptance cases"
```

### Task 3: Dataset, provenance, review, and leakage contracts

**Files:**
- Create: `src/egy_ticket_serving/contracts/dataset.py`
- Create: `src/egy_ticket_serving/contracts/provenance.py`
- Create: `src/egy_ticket_serving/contracts/manifest.py`
- Create: `configs/dataset-v1.yaml`, `configs/sources-v1.yaml`
- Create: `evaluation/validate_dataset.py`
- Create: `tests/test_dataset_contracts.py`, `tests/fixtures/scenarios_valid.json`, `tests/fixtures/scenarios_leaky.json`

**Interfaces:**
- `ScenarioRecord`: `scenario_id`, `surface_id`, `text`, `script`, `dialect`, `routing`, `urgency`, `needs_review`, `review_reason`, `split`, `provenance`, `generation_method`, `reviewer_status`, `reviewer_id`, `policy_version`, `source_id?`, `content_sha256`.
- `Split` is `train|validation|test`; `Script` is `egyptian_arabic|msa|code_switch|arabizi`; `ReviewerStatus` is `draft|reviewed|rejected`.
- `validate_records(records: Sequence[ScenarioRecord]) -> list[str]`: unique IDs, nonempty text, hashes, review provenance, group split isolation, duplicate surface text, and test four-form coverage only when a manifest declares the split complete.
- `SourceApproval`: `source_id`, `url`, `owner`, `license`, `retrieved_at?`, `redistribution`, `approved`, `approval_note`; `approved_for_fetch(source) -> bool` is true only with explicit approval and redistribution status `allowed|deny|derived_only`.
- `DatasetManifest`: `dataset_version`, `policy_version`, `records_sha256`, `split_manifest_sha256`, `complete_splits`, `created_at`, `reviewer_count`, `source_registry_sha256`.

- [ ] **Step 1: Write failing contract and leakage tests**

Use a two-scenario fixture with valid hashes and draft status. Assert a rewritten surface in another split is rejected, duplicate normalized text across splits is rejected, identical normalized text within one scenario is allowed only with different surface IDs, unknown source IDs are rejected, and `approved=false` never permits fetching. Assert incomplete test forms are accepted when `complete_splits=[]` but rejected when `complete_splits=["test"]`. Assert a `reviewed` record without reviewer ID is rejected.

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv\Scripts\python -m pytest tests/test_dataset_contracts.py -v`
Expected: FAIL because contracts do not exist.

- [ ] **Step 3: Implement typed records and validators**

Use `hashlib.sha256(text.encode("utf-8")).hexdigest()` for content identity. Use a separate NFC/whitespace normalization for duplicate detection only. No HTTP client or scraping. `sources-v1.yaml` starts with an empty `sources` list and a comment that adding a source does not imply approval. Manifests distinguish scenario counts from surface counts and reviewer count from reviewer ID.

- [ ] **Step 4: Run tests and fixture validator**

Run:
```powershell
.venv\Scripts\python -m pytest tests/test_dataset_contracts.py -v
.venv\Scripts\python -m evaluation.validate_dataset tests/fixtures/scenarios_valid.json --incomplete
```
Expected: PASS and no leakage errors. The leaky fixture must fail in its test, not be presented as valid output.

- [ ] **Step 5: Commit**

```bash
git add src/egy_ticket_serving/contracts configs evaluation tests/test_dataset_contracts.py tests/fixtures
git commit -m "feat: add dataset provenance and leakage contracts"
```

### Task 4: Pin a compatible model environment and record hardware

**Files:**
- Create: `evaluation/environment.py`, `evaluation/resolve_model.py`
- Create: `configs/model-candidate.yaml`, `requirements-dev.lock`, `requirements-model.lock`
- Create: `docs/environment.md`
- Create: `tests/test_environment.py`
- Modify: `pyproject.toml` if version resolution requires a bound.

**Interfaces:**
- `collect_environment() -> dict`: Python, package versions, OS, CPU, RAM when available, Torch dtype/device/CUDA status; no usernames, tokens, paths containing username, or environment-variable dumps.
- `resolve_model_manifest(model_id: str, revision: str = "main") -> dict`: exact model SHA and SHA-256 for `config.json`, `generation_config.json`, `tokenizer_config.json`, `tokenizer.json`, and chat template if separate; `trust_remote_code=False` always.
- Model candidate config explicitly sets `do_sample=false`, EOS `[151645,151643]`, dtype `float32`, device `cpu`, and maximum prompt/output bounds for smoke.

- [ ] **Step 1: Write failing environment tests**

Mock Hub metadata/download functions. Assert `main` is never stored as the final revision, required files are hashed, missing tokenizer metadata raises a clear error, and environment output does not contain `HF_TOKEN`, home paths, or the current username. Assert model config rejects `do_sample=true` and an EOS list other than `[151645,151643]` for the pinned Qwen candidate.

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv\Scripts\python -m pytest tests/test_environment.py -v`
Expected: FAIL because environment/model modules do not exist.

- [ ] **Step 3: Implement manifest/environment collection and install model dependencies**

Use Hub APIs without printing tokens. Read Qwen's actual model config and generation config. Choose a stable Transformers version compatible with the pinned model and Python 3.12; the custom decoder in P2 will validate its cache API then. Generate hashes-locked requirements with `pip-compile`; separate lightweight dev locks from the larger model lock. Do not install TorchAO or TRL in P0.

- [ ] **Step 4: Resolve the model and run tests**

Run:
```powershell
.venv\Scripts\python -m pip install -r requirements-model.lock
.venv\Scripts\python -m evaluation.environment --output artifacts/public/environment.json
.venv\Scripts\python -m evaluation.resolve_model --config configs/model-candidate.yaml
.venv\Scripts\python -m pytest tests/test_environment.py -v
```
Expected: exact Qwen SHA, hashes, FP32 CPU environment, no credential leakage. Downloading public model metadata/files is permitted; no private repos.

- [ ] **Step 5: Commit**

```bash
git add evaluation configs requirements-dev.lock requirements-model.lock docs/environment.md tests/test_environment.py pyproject.toml
git commit -m "build: pin model candidate and environment manifest"
```

### Task 5: Run and preserve the 20-prompt greedy smoke evaluation

**Files:**
- Create: `evaluation/smoke.py`, `evaluation/smoke_prompts.json`
- Create: `configs/smoke-v1.yaml`, `docs/smoke-results.md`
- Create: `tests/test_smoke.py`
- Create: `artifacts/public/.gitkeep`

**Interfaces:**
- `SmokeCase`: `id`, `task`, `text`; exactly 20 task-specific, author-created smoke cases, not the future hidden test set.
- `render_prompt(tokenizer, task: str, text: str) -> str`: frozen system prompt and user ticket via `tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=True)`.
- `run_smoke(model, tokenizer, cases, config) -> list[dict]`: each record has prompt ID, raw generated text, parsed JSON or error, actual new-token count, latency, model SHA/config hash, and seed; no quality-improvement conclusion.
- `parse_routing(text)` returns `{"route": RoutingLabel, "needs_review": bool, "review_reason": str}`; `parse_urgency(text)` returns `{"urgency": UrgencyLabel, "needs_review": bool, "review_reason": str}`. Reject extra fields/non-JSON instead of salvaging a plausible label.

- [ ] **Step 1: Write failing parser and smoke-loop tests**

Use a tiny local/mock causal-LM interface rather than downloading a model during unit tests. Test strict valid/invalid JSON for both tasks, exact prompt task distinction, EOS on first generated step, output-cap handling, generation exceptions captured per prompt, and 20-case fixture coverage. Assert explicit `do_sample=False` and both EOS IDs reach generation, and result records contain actual new-token counts rather than the cap.

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv\Scripts\python -m pytest tests/test_smoke.py -v`
Expected: FAIL because smoke module/fixture do not exist.

- [ ] **Step 3: Implement frozen prompts and smoke runner**

Load the exact SHA resolved in Task 4, `dtype=torch.float32`, `device_map=None`, `trust_remote_code=False`, eval mode. Use `generate` only as the P0 baseline oracle, with `do_sample=False`, `temperature=None`, `top_p=None`, `top_k=None`, `repetition_penalty=1.0`, both EOS IDs, `max_new_tokens=64`, and no prompt truncation that drops the ticket. Require a present chat template. Record wall-clock timing as smoke observation, not a benchmark.

- [ ] **Step 4: Run unit tests and actual 20-prompt smoke**

Run:
```powershell
.venv\Scripts\python -m pytest tests/test_smoke.py -v
.venv\Scripts\python -m evaluation.smoke --config configs/smoke-v1.yaml --output artifacts/public/smoke-v1.jsonl
```
Expected: tests PASS and exactly 20 smoke result records with model/environment hashes. Generation failures remain recorded as failures; do not rerun selectively until outputs look better.

- [ ] **Step 5: Summarize without overclaiming and commit**

In `docs/smoke-results.md`, report JSON-valid rate, actual token/latency summary, errors, model/environment revision, and whether P0 baseline adequacy is supported. Do not report macro-F1 from these prompts or silently change model size. If quality is inadequate, record a documented validation-based decision gate before a new pinned comparison.

```bash
git add evaluation configs docs/smoke-results.md tests/test_smoke.py artifacts/public/.gitkeep artifacts/public/smoke-v1.jsonl artifacts/public/environment.json
git commit -m "test: record pinned twenty-prompt smoke evaluation"
```

### Task 6: Freeze comparison rules and close the P0 evidence record

**Files:**
- Create: `docs/evaluation-contract.md`, `docs/evidence.md`
- Create: `configs/evaluation-v1.yaml`, `configs/workloads-v1.yaml`
- Create: `src/egy_ticket_serving/contracts/evaluation.py`
- Create: `evaluation/validate_contract.py`
- Create: `tests/test_evaluation_contract.py`

**Interfaces:**
- `EvaluationContract`: seed `42`, deterministic greedy decoding, validation-only tuning, paired unit `scenario_id`, bootstrap seed `2026`, resamples `10000`, test reporting aggregate-only, and metric names `routing_macro_f1`, `urgency_macro_f1`, `high_recall`, `json_validity`, `review_coverage`.
- `Workload`: prompt lengths `[32,128,256]`, output budgets `[8,32,64]`, concurrency `[1,2,4,8]`, repetitions `5`, task/stress workload distinction.
- `validate_contract(contract) -> list[str]` rejects sampling, undefined metric denominators, test-based tuning, group-level split violations, or claimed speed/quality thresholds unsupported by baseline observations.

- [ ] **Step 1: Write failing frozen-contract tests**

Assert exact seeds, prompt/output/concurrency grids, five repetitions, HIGH recall denominator definition, scenario-level pairing, cold-start separation, no test-driven selection, and preservation of the full baseline when adapters fail. Assert the 20-prompt smoke fixture is not referenced as the test-set manifest.

- [ ] **Step 2: Run test to verify failure**

Run: `.venv\Scripts\python -m pytest tests/test_evaluation_contract.py -v`
Expected: FAIL because evaluation contract does not exist.

- [ ] **Step 3: Implement contract, workload definitions, and evidence tracker**

Define formulas in prose and structured configuration, including invalid/missing outputs counted in reliability, review coverage/accuracy separately, and no unsupported threshold invented from smoke results. `docs/evidence.md` lists every P0–P8 item with status, artifact link, command/result, owner (user/project), and date when actually completed. Only P0 items with evidence may be marked Verified; reviewed-label acceptance remains Needs user review.

- [ ] **Step 4: Run full P0 verification**

Run:
```powershell
.venv\Scripts\python -m pytest -v
.venv\Scripts\python -m evaluation.validate_policy data/policy_cases.json
.venv\Scripts\python -m evaluation.validate_dataset tests/fixtures/scenarios_valid.json --incomplete
.venv\Scripts\python -m evaluation.validate_contract configs/evaluation-v1.yaml
```
Expected: all checks PASS. Verify smoke output has 20 lines, the model manifest has a full commit SHA, and no secret/test/private file is tracked with `git status --short` and secret scanning.

- [ ] **Step 5: Commit**

```bash
git add docs configs src evaluation tests
git commit -m "docs: freeze evaluation contract and P0 evidence"
```

## P0 completion evidence

P0 is complete only when:
- The clean environment installs from committed locks and all tests pass.
- The 30 policy cases validate and remain clearly marked draft until user review.
- Data/source contracts reject leakage and unapproved Internet collection without making network calls.
- Model revision/tokenizer/template hashes and environment are recorded.
- Exactly 20 smoke outcomes, including failures, are preserved.
- Evaluation formulas/seeds/workloads and aggregate-only test custody are frozen before later model comparisons.
- README/evidence does not claim trained adapters, a huge reviewed dataset, Spaces deployment, or benchmark speedups.
