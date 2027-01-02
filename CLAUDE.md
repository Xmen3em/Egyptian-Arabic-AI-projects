# CLAUDE.md

## What this project is

Egyptian Arabic e-commerce ticket triage. Each request runs one task, routing or urgency, and
returns a label. Our own FastAPI/SSE server labels with the frozen `clf-v1` classifier by default.
`label_model: prompt-v1` in `configs/runtime-v2.yaml` switches to the version 1 prompt on
`Qwen/Qwen2.5-0.5B-Instruct` at a pinned revision, FP32 on CPU. With `clf-v1`, `needs_review` comes
from a frozen rule that flags urgent or uncertain tickets. There is no external serving engine. A separate page, the store assistant (P9), drafts replies for an invented store; words are in `GLOSSARY.md` and work is in `.scratch/store-assistant/`. Label meanings are in `docs/support-policy.md`; task adequacy is not established.

## Module map

| Path | Role |
|---|---|
| `src/egy_ticket_serving/config.py` | Pinned model identity and every numeric limit |
| `src/egy_ticket_serving/server/app.py` | FastAPI routes, SSE responses, body-size guard, CLI entry point, choice of label model |
| `src/egy_ticket_serving/server/api_key.py` | The `X-API-Key` check on every endpoint except `/healthz` and `/readyz`; the key comes from `EGY_TICKET_API_KEY` |
| `src/egy_ticket_serving/server/classifier_worker.py` | Serves `clf-v1` behind the worker interface; imports no torch |
| `src/egy_ticket_serving/frozen_classifier.py` | Loads the pinned `clf-v1` file and labels text in plain Python; cannot train |
| `src/egy_ticket_serving/review_rule.py` | Frozen human-review rule used with `clf-v1`: two cut-offs and a keyword list |
| `src/egy_ticket_serving/server/worker.py` | `prompt-v1` only: the one thread that owns the language model: admission, batching, deadlines, cancellation, events |
| `src/egy_ticket_serving/assistant/assist.py` | Store assistant: from one ticket, one order, the support agent's corrections and a writer to everything this person sees; code decides every fact. Only `no_danger` may switch the safety reply off |
| `src/egy_ticket_serving/assistant/writer.py` | What a model writer gets and must send back. No model is connected yet |
| `src/egy_ticket_serving/assistant/prompt.py` | Turns what a model writer gets into chat messages. The words are in `configs/store-writer-prompts-v1.yaml`; a change needs a new version |
| `src/egy_ticket_serving/assistant/draft_checks.py` | The checks that every model draft must pass; one problem gives the template reply |
| `src/egy_ticket_serving/assistant/figures.py` | Finds numbers, amounts, periods and days in Arabic text, in digits or words, for the draft checks |
| `src/egy_ticket_serving/assistant/store.py` | Contracts and loaders for the invented orders, store policies and template replies |
| `src/egy_ticket_serving/assistant/danger.py` | Finds the danger words of `configs/store-danger-words-v1.yaml` in a ticket. A changed list needs a new measurement with `evaluation/check_safety_reply.py` |
| `src/egy_ticket_serving/assistant/page_server.py`, `page/` | The support agent's page, for this computer only, without a key; separate from the triage server |
| `src/egy_ticket_serving/engine/generation.py` | Full-context greedy decode (the correctness oracle) and the shared decode types |
| `src/egy_ticket_serving/engine/cached.py` | KV-cache prefill and one-token forwards; `decode_cached` is the parity reference |
| `src/egy_ticket_serving/engine/batch.py` | Single-row scheduler (`BatchState`), used when one request decodes alone |
| `src/egy_ticket_serving/engine/batched.py` | Static left-padded batch decode (`decode_batch`), used for two or more rows |
| `src/egy_ticket_serving/engine/constraints.py` | Token trie that limits output to canonical decision JSON |
| `evaluation/` | Command-line runners and validators, run as `python -m evaluation.<name>` |
| `evaluation/store_tickets.py`, `run_store_writer.py`, `reading_sheet.py` | Store assistant tests: the 100 validation tickets and the 40 to read, one writer on all of them, and the page for the reader. Never show the reader the key of a sheet |
| `evaluation/store_writer_job.py`, `store_job_files.py` | The paid Hugging Face job that lets a model write drafts, which cannot import the project, and the files that go to it and come back |
| `src/egy_ticket_serving/evaluation/` | Metric and baseline code those runners import; not the same as `evaluation/` |
| `training/` | `upload_data.py` sends train and validation to a private Hugging Face repo; `finetune_encoder.py` is a paid Hugging Face job and cannot import the project |
| `Dockerfile`, `.dockerignore` | The `clf-v1` container. The ignore file is an allow list; a new runtime file must be added to both |
| `render.yaml` | Render blueprint, the current deploy plan: `plan` stays `free`, and the key stays `sync: false`, never a value |
| `deploy/oracle/` | Compose file and Caddy settings for the Oracle VM, which needs a card; the app must never get a `ports` entry |
| `configs/` | Runtime choices, prompts, evaluation contract, workloads, model manifest |
| `artifacts/public/` | Published, versioned evidence; append-only |

## Hard rules

1. **`src/egy_ticket_serving/config.py` is the only source of numeric limits.** Read them with
   `get_settings()` at use time. Do not repeat a limit in code, in `configs/runtime-v1.yaml` or
   here. Evidence YAML files keep hash-pinned copies, which loaders check against that module.
2. **Never edit or overwrite a published artifact.** Write a new `-vN` file.
   - Runners overwrite `--output` without asking, so check that the path is new.
   - Commands copied from `README.md` or `docs/commands.md` name published files. Change the version.
   - `evaluation/measure_prompt_lengths.py` and `evaluation/revalidate_smoke.py` default to a
     published file. Always pass `--output`.
3. **Never tune on the test split.** Prompts, adapters, checkpoints and model choice use validation
   only. Test results are aggregate-only. See `docs/evaluation-contract.md`.
4. **Model-drafted labels stay `reviewer_status=draft`.** Only a decision from a named human
   reviewer changes that. Passing a validator is not a review.
5. **Every claim needs three things:** the command, an artifact path and a row in
   `docs/evidence.md`. Without all three, do not state it as a result.
6. **Report negative results.** Keep failed runs, invalid outputs, errors and timeouts in the record
   and in the denominators.
7. **Synthetic tickets only.** Never commit real customer data, credentials or private test material.

## Workflow

1. Write a failing test and run it. Confirm it fails for the reason you expect.
2. Write the code that makes it pass.
3. Run the full suite: `python -m pytest -q`.
4. Run the three validators: `validate_policy`, `validate_dataset`, `validate_contract`.
5. Update `docs/evidence.md`, unless the task says not to.

`tests/test_generation_evidence.py` checks links and exact wording in `README.md` and `docs/`, so a
documentation edit can fail the suite.

## Commands

Run from the repo root with Python 3.12. Use the project `.venv`, never global packages.

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.lock
.venv\Scripts\python -m pip install -r requirements-model.lock
.venv\Scripts\python -m pip install --no-deps -e .

.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m evaluation.validate_policy data/policy_cases.json
.venv\Scripts\python -m evaluation.validate_dataset data/development-v1.draft.json --manifest artifacts/public/development-manifest-v1.json
.venv\Scripts\python -m evaluation.validate_contract configs/evaluation-v1.yaml

$env:EGY_TICKET_API_KEY = [guid]::NewGuid().ToString("N")
.venv\Scripts\python -m egy_ticket_serving.server.app
```

Linux bash (not yet run; `docs/environment.md` lists Windows CPU as the supported target):

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.lock
.venv/bin/python -m pip install -r requirements-model.lock
.venv/bin/python -m pip install --no-deps -e .

.venv/bin/python -m pytest -q
.venv/bin/python -m evaluation.validate_policy data/policy_cases.json
.venv/bin/python -m evaluation.validate_dataset data/development-v1.draft.json --manifest artifacts/public/development-manifest-v1.json
.venv/bin/python -m evaluation.validate_contract configs/evaluation-v1.yaml

export EGY_TICKET_API_KEY=$(openssl rand -hex 32)
.venv/bin/python -m egy_ticket_serving.server.app
```

The server does not start without `EGY_TICKET_API_KEY`. It binds to localhost unless `--host` says otherwise. By default it loads only the pinned `clf-v1` file. With
`--label-model prompt-v1` it loads the language model from the local Hugging Face cache.
Other runner commands are in `docs/commands.md`.

## Definition of done

- The full test suite and all three validators exit 0.
- The task's row in `docs/evidence.md` is updated with:
  - the exact command and its exit status;
  - the artifact path, which is a new `-vN` file if anything was measured;
  - the limitations: sample size, hardware, and what was not tested.
- The row's status is one of the values that file defines. Use Verified only when the output link and
  the command result are both there.
- Failures and negative results from the task are recorded, not dropped.
