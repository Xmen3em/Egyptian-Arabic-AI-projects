# Egy Ticket Serving

An open-source, evidence-driven playground for **Egyptian Arabic e-commerce ticket triage** and educational LLM serving. It studies task-specific routing and policy-based urgency, then measures the serving cost of producing those outputs.

> **Status: P0 engineering checks; task adequacy is not established.** The original pinned smoke run produced 17/20 schema-valid responses under its initial parser but misclassified the canonical example. Under the later `review-reason-v1` parser, cheap revalidation of the same raw outputs yields **0/20 valid**. The historical JSONL is unchanged. No trained adapters, quality improvement, production readiness, or Hugging Face deployment is claimed yet.

## Why this project

Example: `الفلوس اتخصمت مرتين والـ order لسه مش ظاهر` is `BILLING` / `HIGH` under the project's proposed duplicate-charge policy. The dataset will measure Egyptian Arabic, MSA, code-switching, and Arabizi. All review claims disclose their reviewer count; the initial review is **single-reviewer**.

The serving work will cover full-context and KV-cached decoding, static and continuous batching, quantization, LoRA, and per-request Multi-LoRA. Correctness and held-out evidence come before performance claims.

## Current candidate

`Qwen/Qwen2.5-0.5B-Instruct`, pinned at `7ae557604adf67be50417f59c2c2f167def9a775` with tokenizer/metadata hashes in `configs/model-manifest.json`. The initial local target is Python 3.12, FP32 CPU inference, and a clean `.venv`. The baseline is preserved for comparison; task adequacy is not established.

## Setup (P0)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements-dev.lock
.venv\Scripts\python -m pip install -r requirements-model.lock
.venv\Scripts\python -m pip install --no-deps -e .
.venv\Scripts\python -m pytest -v
```

The two lockfiles install hash-verified third-party dependencies; the local editable package is installed separately because a local directory has no distributable hash. The model lock contains Torch, Transformers, and Hub; the dev lock contains pytest and schema tooling.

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
