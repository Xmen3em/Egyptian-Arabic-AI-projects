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
