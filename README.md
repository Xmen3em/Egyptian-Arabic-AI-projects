# Egy Ticket Serving

An open-source, evidence-driven playground for **Egyptian Arabic e-commerce ticket triage** and educational LLM serving. It studies task-specific routing and policy-based urgency, then measures the serving cost of producing those outputs.

> **Status: P2 generation and single-worker streaming verified locally; task adequacy is not established.** The 20 smoke prompts, re-run on 2026-12-24 through the current server (constrained decoding, zero-shot), give **20/20 valid JSON**, which the constraint guarantees, but the canonical example is **still wrong**: `DELIVERY` / `LOW` instead of `BILLING` / `HIGH`. Against single-reviewer labels, routing is **4/10** correct and urgency **5/10**; the model answered `LOW` to every urgency prompt, so it missed all three `HIGH` cases. See [smoke results](docs/smoke-results.md) for the commands and the older unconstrained run (17/20 valid under its original parser, 0/20 under `review-reason-v1`). P1 validation missed all four HIGH urgency examples. No trained adapters, quality improvement, production readiness, or Hugging Face deployment is claimed yet.

## Why this project

Example: `الفلوس اتخصمت مرتين والـ order لسه مش ظاهر` is `BILLING` / `HIGH` under the project's proposed duplicate-charge policy. The dataset will measure Egyptian Arabic, MSA, code-switching, and Arabizi. All review claims disclose their reviewer count; the initial review is **single-reviewer**.

The serving work will cover full-context and KV-cached decoding, static and continuous batching, quantization, LoRA, and per-request Multi-LoRA. Correctness and held-out evidence come before performance claims.

## Current candidate

`Qwen/Qwen2.5-0.5B-Instruct`, pinned at `7ae557604adf67be50417f59c2c2f167def9a775` with tokenizer/metadata hashes in `configs/model-manifest.json`. The initial local target is Python 3.12, FP32 CPU inference, and a clean `.venv`. The baseline is preserved for comparison; task adequacy is not established.

## Setup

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

## P2 generation and local streaming

Six original development prompts matched full-context, KV-cached, and Transformers `generate` token sequences exactly under the pinned CPU FP32 configuration. The set includes a real left-padded case and a synthetic EOS probe; the padded case matched its isolated run and the EOS probe stopped on EOS. This is a small correctness comparison, not a quality or speed benchmark. [Generation results](docs/generation-results.md) include actual timings, numerical tolerance, and superseded timing evidence.

**The server labels tickets with the frozen `clf-v1` classifier by default.** It loads one pinned model file, never retrains, and does not load the language model. `needs_review` is true or false, from a frozen rule that flags urgent or uncertain tickets; `review_triggers` lists why, and `review_reason` is `null`. On validation the rule covers 32 of 34 HIGH tickets and flags 97 of 149 tickets. It does not find the policy's other review cases ([results](docs/baseline-results.md)). Set `label_model: prompt-v1` in `configs/runtime-v2.yaml`, or pass `--label-model prompt-v1`, to serve the version 1 prompt instead. The rest of this section describes that prompt path. [Measured latency and memory](docs/benchmark-results.md).

The local FastAPI service accepts one explicit task (`routing` or `urgency`) with `adapter_id=base`; other adapters are rejected before generation. `src/egy_ticket_serving/config.py` is the single source for the pinned model identity, EOS ids, and numeric limits (500-character input cap, 768-token rendered-prompt cap, 24-token output cap); `configs/runtime-v1.yaml` holds only deployment choices such as enabling constrained canonical JSON decoding. Its `prompt_candidate` selects zero-shot or the four reviewed train demonstrations for few-shot prompting. One worker owns model/cache state, with a bounded pending queue and cancellation between model forwards. Prompt logging is disabled. SSE completion identifies prompt/parser/policy configuration and distinguishes invalid model JSON from a model/transport error.

```powershell
$env:EGY_TICKET_API_KEY = [guid]::NewGuid().ToString("N")
.venv\Scripts\python -m egy_ticket_serving.server.app
```

The server does not start without an API key in `EGY_TICKET_API_KEY`. Send the same key in the `X-API-Key` header of every request; only `/healthz` and `/readyz` answer without it. The server binds `127.0.0.1:8000` with one Uvicorn worker. With `prompt-v1` it loads the pinned model from the local Hugging Face cache. Use synthetic tickets only; do not enter customer, order, or payment data. `POST /v1/triage:stream` accepts `request_id?`, `text`, `task`, `adapter_id`, `max_output_tokens`, and `policy_version`. `POST /v1/requests/{request_id}:cancel` requests cancellation. `/healthz`, `/readyz`, and `/v1/versions` expose service metadata.

```powershell
.venv\Scripts\python -m evaluation.check_generation_parity --config configs/generation-parity-v1.yaml --output artifacts/public/generation-parity-v5.json
.venv\Scripts\python -m evaluation.check_streaming --output artifacts/public/streaming-real-smoke-v4.json
```

P3 static batching ships on: up to 8 requests decode together (`max_batch_size = 8` in `config.py`; `--max-batch-size 1` restores one request at a time), see [P3 batching results](docs/p3-batching-results.md). Continuous batching, cache merging, fairness, quantization, and Multi-LoRA remain P3–P6 work.

### Run it in a container

The [Dockerfile](Dockerfile) builds the `clf-v1` server for Intel and Arm processors. The [Render guide](docs/deploy-render.md) explains, step by step, how to run it on Render's free plan, without a card. Render adds HTTPS, and the server sleeps after 15 minutes without visitors. The [Oracle guide](docs/deploy-oracle.md) is for a free Arm VM with Caddy in front, but Oracle asks for a card. The containers were checked on one Windows computer: the Intel build with the limits of Render's free plan, and the Arm build emulated. **Nothing is deployed yet**, and there is no rate limit.

### Pre-P3 KV-cache mechanics

A separate local experiment measures five alternating full/cached pairs at exact 20- and 200-token synthetic tensor lengths after one warmup per path. The median full/cached wall-time ratio is **1.386x** at 20 tokens and **3.246x** at 200 tokens on the pinned FP32 CPU model. All ten pairs matched token IDs, stop reasons, and logits within tolerance; tracing overhead is included. These are single-request local measurements, not task-quality, throughput, or production-performance results. [Shapes, mutation failure, raw evidence, and limitations](docs/cache-mechanics.md) are documented.

## Evidence and documentation

- [Approved design](docs/superpowers/specs/2026-11-29-egy-ticket-serving-design.md)
- [P0 implementation plan](docs/superpowers/plans/2026-11-29-p0-scope-and-reproducibility.md)
- [Research notes](docs/research.md)
- [Commands](docs/commands.md)
- [Project evidence tracker](docs/evidence.md)
- [Run the server on Render's free plan](docs/deploy-render.md)
- [Run the server on an Oracle Always Free Arm VM](docs/deploy-oracle.md) (needs a card)
- [P2 implementation plan](docs/superpowers/plans/2026-11-30-p2-generation-and-streaming.md)
- [Generation and KV-cache results](docs/generation-results.md)
- [Development baselines and limitations](docs/baseline-results.md)
- [Smoke results and limitations](docs/smoke-results.md)
- [Evaluation contract](docs/evaluation-contract.md)

Later phases remain pending until their artifacts and verification commands/results exist. See `NOTICE.md` for model and DeepLearning.AI course attribution. Original code is MIT-licensed; model/data terms are separate.
