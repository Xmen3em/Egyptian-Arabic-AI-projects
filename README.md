# Egy Ticket Serving

An open-source, evidence-driven playground for **Egyptian Arabic e-commerce ticket triage** and educational LLM serving. It studies task-specific routing and policy-based urgency, then measures the serving cost of producing those outputs.

> **Status: P0 implemented and verified; task adequacy is not established.** The original pinned smoke run produced 17/20 schema-valid responses under its initial parser but misclassified the canonical example. A later guard fix tightened review-reason validation; the historical output is unchanged. No trained adapters, quality improvement, production readiness, or Hugging Face deployment is claimed yet.

## Why this project

Example: `الفلوس اتخصمت مرتين والـ order لسه مش ظاهر` is `BILLING` / `HIGH` under the project's proposed duplicate-charge policy. The dataset will measure Egyptian Arabic, MSA, code-switching, and Arabizi. All review claims disclose their reviewer count; the initial review is **single-reviewer**.

The serving work will cover full-context and KV-cached decoding, static and continuous batching, quantization, LoRA, and per-request Multi-LoRA. Correctness and held-out evidence come before performance claims.

## Current candidate

`Qwen/Qwen2.5-0.5B-Instruct`, to be pinned by immutable commit and tokenizer/template hashes after the P0 smoke test. The initial local target is Python 3.12, FP32 CPU inference, and a clean `.venv`.

## Setup (P0)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip pip-tools
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest -v
```

The model environment uses hash-locked third-party dependencies, followed by the local package installed without hash checking:

```powershell
.venv\Scripts\python -m pip install -r requirements-model.lock
.venv\Scripts\python -m pip install --no-deps -e .
```

The lock is generated for Python 3.12 and pins the model-serving candidate stack. Do not use global Python packages.

## Evidence and documentation

- [Approved design](docs/superpowers/specs/2026-11-29-egy-ticket-serving-design.md)
- [P0 implementation plan](docs/superpowers/plans/2026-11-29-p0-scope-and-reproducibility.md)
- [Research notes](docs/research.md)
- [Commands](docs/commands.md)
- [P0 evidence and results](docs/evidence.md)
- [Smoke results and limitations](docs/smoke-results.md)
- [Evaluation contract](docs/evaluation-contract.md)

Later phases remain pending until their artifacts and verification commands/results exist. See `NOTICE.md` for model and DeepLearning.AI course attribution. Original code is MIT-licensed; model/data terms are separate.
