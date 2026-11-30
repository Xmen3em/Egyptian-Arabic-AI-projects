# Reproducible commands

These commands use the project-local Python 3.12 virtual environment on Windows PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements-dev.lock
.venv\Scripts\python -m pip install -r requirements-model.lock
.venv\Scripts\python -m pip install --no-deps -e .
.venv\Scripts\python -m pytest -v
```

A failed test or model smoke run must be reported, not hidden by selecting only successful examples. No Hugging Face Jobs or public uploads are part of P0.

## Model smoke environment

After both locks and the local package are installed:

```powershell
.venv\Scripts\python -m evaluation.environment --output artifacts/public/environment.json
.venv\Scripts\python -m evaluation.resolve_model --config configs/model-candidate.yaml
```

`resolve_model` downloads public model metadata, records an immutable revision, and never enables remote model code. The later smoke command uses only the resulting pinned revision.

## P1 development data and baselines

Validate the active reviewed development increment and reproduce its deterministic baselines:

```powershell
.venv\Scripts\python -m evaluation.validate_dataset data/development-v1.draft.json --manifest artifacts/public/development-manifest-v1.json
.venv\Scripts\python -m evaluation.run_baselines --data data/development-v1.draft.json --manifest artifacts/public/development-manifest-v1.json --config configs/baselines-v1.yaml --output artifacts/public/baseline-validation-v1.json --predictions artifacts/public/baseline-validation-v1.jsonl
```

The report requires 40 explicitly reviewed records: 20 train / 20 validation, no test. Review decisions must be supplied explicitly; draft schema validity never grants approval. See [baseline results](baseline-results.md) for actual metrics and limitations.

Reproduce the frozen two-candidate prompt comparison after the reviewed manifest passes:

```powershell
.venv\Scripts\python -m evaluation.run_prompt_baselines --data data/development-v1.draft.json --config configs/prompts-v1.yaml --output artifacts/public/prompt-validation-v1.json --predictions artifacts/public/prompt-validation-v1.jsonl
```

The pinned CPU model run is local and can take several minutes. It preserves raw outputs/errors incrementally and is a validation experiment, not a serving benchmark or test-set evaluation.
