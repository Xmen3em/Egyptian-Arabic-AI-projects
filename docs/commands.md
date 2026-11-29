# Reproducible commands

These commands use the project-local Python 3.12 virtual environment on Windows PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip pip-tools
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest -v
```

A failed test or model smoke run must be reported, not hidden by selecting only successful examples. No Hugging Face Jobs or public uploads are part of P0.
