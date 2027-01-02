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

A failed test or model run must be reported, not hidden by selecting only successful examples. No Hugging Face Jobs or public uploads are part of P0–P2.

## Model smoke environment

After both locks and the local package are installed:

```powershell
.venv\Scripts\python -m evaluation.environment --output artifacts/public/environment.json
.venv\Scripts\python -m evaluation.resolve_model --config configs/model-candidate.yaml
```

`resolve_model` downloads public model metadata, records an immutable revision, and never enables remote model code. The later smoke command uses only the resulting pinned revision.

Run the 20 smoke prompts through the production app with the local pinned model:

```powershell
.venv\Scripts\python -m evaluation.run_serving_smoke --output artifacts/public/smoke-v3.jsonl --summary artifacts/public/smoke-v3-summary.json
```

Score saved answers against the reviewed labels without running the model:

```powershell
.venv\Scripts\python -m evaluation.rescore_serving_smoke --records artifacts/public/smoke-v3.jsonl --output artifacts/public/smoke-v3-summary-v2.json
```

These files are published, and both commands refuse to overwrite them; use new `-vN` names. See [smoke results](smoke-results.md).

## P1 development data and baselines

Validate the active reviewed development increment and reproduce its deterministic baselines:

```powershell
.venv\Scripts\python -m evaluation.validate_dataset data/development-v1.draft.json --manifest artifacts/public/development-manifest-v1.json
.venv\Scripts\python -m evaluation.run_baselines --data data/development-v1.draft.json --manifest artifacts/public/development-manifest-v1.json --config configs/baselines-v1.yaml --output artifacts/public/baseline-validation-v1.json --predictions artifacts/public/baseline-validation-v1.jsonl
```

Draft the unreviewed v2 candidates. Both output files must be new:

```powershell
.venv\Scripts\python -m evaluation.draft_scenarios --output data/development-v2.candidates.json --report artifacts/public/development-v2-candidates-report-v1.json
```

Write a blind labelling page for one split. It shows ticket text only, never the drafted labels, and approves nothing:

```powershell
.venv\Scripts\python -m evaluation.labelling_sheet --split validation --output artifacts/private/labelling-sheet-validation-v2.html
```

Write a faster approval page that shows the draft beside a second model's labels, disagreements first. Results from it are model-drafted and human-approved, not blind:

```powershell
.venv\Scripts\python -m evaluation.labelling_sheet --split validation --agent-labels artifacts/private/agent-labels-validation-v2.json --output artifacts/private/approval-sheet-validation-v2.html
```

Prepare tickets from outside writers. Send each writer [the guide](external-writers-guide.md) as text, not as a repository link, because the repository shows the project's tickets. Save each writer's messages in `data/external-v1.source/writer_a.txt`, `writer_b.txt` and so on, one message per line. Record each writer's yes or no about publishing in `data/external-v1.source/consent.csv`, not in the message files. No answer means no. Then import them and write the blind sheet. Both outputs must be new and stay out of Git:

```powershell
.venv\Scripts\python -m evaluation.import_external --output data/external-v1.json
.venv\Scripts\python -m evaluation.labelling_sheet --split external --output artifacts/private/labelling-sheet-external-v1.html
```

Apply your own review decisions to the candidates. This changes the candidate file and never writes a gold manifest:

```powershell
.venv\Scripts\python -m evaluation.review_dataset --candidates --source data/development-v2.candidates.json --decisions artifacts/private/review-decisions-v2.json --history artifacts/private/review-history-v2.jsonl
```

Add a fully reviewed split to a new dataset version. All three output files must be new, so change the version in their names:

```powershell
.venv\Scripts\python -m evaluation.promote_candidates --base data/development-v1.draft.json --candidates data/development-v2.candidates.json --split validation --dataset-version 2.0.0 --output data/development-v2.json --splits-output configs/development-splits-v2.json --manifest artifacts/public/development-manifest-v2.json
```

Commands that load a gold dataset refuse a file with test tickets. `run_baselines`, `run_prompt_baselines` and `validate_dataset` accept `--final-test` to unlock it, only for the one final evaluation. Never use it while tuning.

Validate dataset 2.0.0:

```powershell
.venv\Scripts\python -m evaluation.validate_dataset data/development-v2.json --manifest artifacts/public/development-manifest-v2.json --splits configs/development-splits-v2.json
```

The baseline report requires 40 explicitly reviewed records: 20 train / 20 validation, no test. Review decisions must be supplied explicitly; draft schema validity never grants approval. See [baseline results](baseline-results.md) for actual metrics and limitations.

Reproduce the frozen two-candidate prompt comparison after the reviewed manifest passes:

```powershell
.venv\Scripts\python -m evaluation.run_prompt_baselines --data data/development-v1.draft.json --config configs/prompts-v1.yaml --output artifacts/public/prompt-validation-v1.json --predictions artifacts/public/prompt-validation-v1.jsonl
```

The pinned CPU model run is local and can take several minutes. It preserves raw outputs/errors incrementally and is a validation experiment, not a serving benchmark or test-set evaluation.

## Pre-P3 cache mechanics exercise

These commands reuse the pinned local model and do not modify production decoding source. The mutation replaces the cached next-token position function only within its experiment process.

```powershell
.venv\Scripts\python -m pytest tests/test_cache_mechanics.py tests/test_generation_parity.py -q
.venv\Scripts\python -m evaluation.cache_mechanics parity --config configs/cache-mechanics-v1.yaml --output artifacts/public/cache-mechanics-parity-v1.json
.venv\Scripts\python -m evaluation.cache_mechanics mutation --config configs/cache-mechanics-v1.yaml --output artifacts/public/cache-position-mutation-v1.json
.venv\Scripts\python -m evaluation.cache_mechanics timing --config configs/cache-mechanics-v1.yaml --output artifacts/public/cache-timing-v1.json
```

Parity covers one rendered development prompt. Timing uses synthetic exact-length 20/200-token tensors, not shortened chat prompts. It performs one unreported warmup per path and five alternating pairs per length, with correctness checks before every summary. The mutation command intentionally produces failed position/parity evidence; its successful experiment exit does not make the mutated decoder correct. See [cache mechanics results](cache-mechanics.md).

## P2 generation and streaming

Run the generation correctness tests and the pinned-model comparison:

```powershell
.venv\Scripts\python -m pytest tests/test_generation.py tests/test_cached_generation.py tests/test_generation_parity.py -v
.venv\Scripts\python -m evaluation.check_generation_parity --config configs/generation-parity-v1.yaml --output artifacts/public/generation-parity-v5.json
```

The comparison uses the existing local pinned model snapshot, unchanged P0 zero-shot prompts, and original synthetic development cases. It verifies file/prompt/template hashes, environment identity, and the actual `model.safetensors` bytes. Six cases matched exact token sequences, including one real left-padded case and one EOS probe; its single-run timings are not a speed benchmark. See [generation results](generation-results.md).

Exercise the actual FastAPI SSE service with the pinned model, without opening a network listener:

```powershell
.venv\Scripts\python -m pytest tests/test_worker.py tests/test_api.py tests/test_api_streaming.py -v
.venv\Scripts\python -m evaluation.check_streaming --output artifacts/public/streaming-real-smoke-v4.json
```

This runner pins `max_batch_rows=1`, so re-running it reproduces the single-row configuration the published smokes were measured under, even though the serving default is now 8.

The v4 smoke uses one original synthetic development routing request with the runtime's 24-token cap. It completes canonical constrained JSON with `valid_json=true`; v3 is the preceding full-output proof, and the retained eight-token v1/v2 runs demonstrate incomplete JSON at an inadequate cap. None is a model-quality result. The output artifact stores a hash of the input, not the input text.

The service bounds each request's data-event queue and body size (32 events and 8192 bytes by default, set in `src/egy_ticket_serving/config.py`), enforces request deadlines, and sends heartbeat SSE comments only while pending. App/library calls require explicit runtime and prompt configuration paths; only the CLI entry point resolves the checkout defaults. See [generation results](generation-results.md) for lifecycle and failure policies.

Start a local service separately when needed. It needs an API key of at least 32 characters, and this makes a random one:

```powershell
$env:EGY_TICKET_API_KEY = [guid]::NewGuid().ToString("N")
.venv\Scripts\python -m egy_ticket_serving.server.app
```

Every endpoint except `/healthz` and `/readyz` answers `401` unless the request has the same key in the `X-API-Key` header. In another window, set the same value first, then:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/v1/versions -Headers @{"X-API-Key" = $env:EGY_TICKET_API_KEY}
```

The benchmark runners that start their own server make their own key.

The server binds `127.0.0.1:8000`, loads the pinned `clf-v1` classifier file, and labels tickets without the language model. `needs_review` is true or false, from the pinned `review-rule-v1`. `review_triggers` lists why, and `review_reason` is `null`. If either file is missing or changed, the server does not start.

To serve the version 1 prompt instead, set `label_model: prompt-v1` in `configs/runtime-v2.yaml`, or start it with:

```powershell
.venv\Scripts\python -m egy_ticket_serving.server.app --label-model prompt-v1
```

That loads the local pinned language model and runs one Uvicorn process with one model-owning worker thread. Synthetic tickets only; prompt logging is disabled. Do not supply real customer/order/payment data.

`--host` changes the address the server listens on. The default is this computer only. The server itself has no HTTPS, so use `0.0.0.0` only inside a container, with something in front that adds HTTPS: Render does, and so does Caddy.

`--port` changes the port. The default is the `PORT` environment variable, which Render sets, or 8000 without it.

## Container

Build the `clf-v1` image, start it with the limits of Render's free plan, check that it refuses callers without the right key, compare its 298 answers with the published ones, and remove it. Docker must be running, and the report must be a new file:

```powershell
docker buildx build --platform linux/amd64 -t egy-ticket-serving:render-amd64 --load .
.venv\Scripts\python -m evaluation.check_deployment --image egy-ticket-serving:render-amd64 --host render --output artifacts/public/container-check-render-amd64-v2.json
```

The same for Arm, with the options of the Oracle guide, which are the default:

```powershell
docker buildx build --platform linux/arm64 -t egy-ticket-serving:clf-v1-arm64 --load .
.venv\Scripts\python -m evaluation.check_deployment --image egy-ticket-serving:clf-v1-arm64 --output artifacts/public/container-check-arm64-v4.json
```

Check a server that is already running, for example the one from the [Render guide](deploy-render.md) or the [Oracle guide](deploy-oracle.md). It waits up to two minutes for a sleeping server. Put its key in `EGY_TICKET_API_KEY` first. The key is sent only after the server has refused callers without it:

```powershell
.venv\Scripts\python -m evaluation.check_deployment --base-url https://YOUR_SERVICE.onrender.com --output artifacts/public/deployment-check-render-v1.json
```

Both exit with 1 when the server answers without the right key, or when any answer, the model file or the review rule differs from the published version.

## Encoder fine-tuning on Hugging Face Jobs

**These jobs cost money.** The grid, the seeds and the success rule are fixed in [the plan](evidence.md#p1-08-encoder-plan-fixed-before-any-run-2026-12-26). Log in with `hf auth login` and a token that can write repos and run jobs. An `HF_TOKEN` environment variable is used instead of that login, so remove an old one from this window first:

```powershell
Remove-Item Env:HF_TOKEN -ErrorAction SilentlyContinue
```

Upload the train and validation tickets to a private dataset repo. The command refuses test and external tickets, and a repo that is not private. It prints the `data_revision` that the job needs:

```powershell
.venv\Scripts\python -m training.upload_data --repo YOUR_NAME/egy-ticket-dev
```

Start the smoke job. It reads a few train tickets only, and writes to a private model repo. `--timeout` limits what it can cost:

```powershell
.venv\Scripts\hf jobs uv run --flavor t4-small --timeout 20m --secrets HF_TOKEN --detach training/finetune_encoder.py --config configs/encoder-smoke-v1.yaml --data-repo YOUR_NAME/egy-ticket-dev --data-revision DATA_REVISION --model-repo YOUR_NAME/egy-ticket-encoder-smoke
```

`--model-repo` is the start of a name: each encoder gets its own repo, ending in `-marbertv2` or `-camelbert-da`.

The full run is the same command with `configs/encoder-v1.yaml`, another repo name and a longer timeout. Start it only after its cost is approved. Then download the `predictions.jsonl` of each encoder and score it once:

```powershell
.venv\Scripts\python -m evaluation.score_encoder --answers PATH\predictions.jsonl --output artifacts/public/encoder-comparison-marbertv2-v2.json
```

## Store assistant page

```powershell
.venv\Scripts\python -m egy_ticket_serving.assistant.page_server
```

Then open `http://127.0.0.1:8010`. The page needs no key, because it listens only on this computer. `--port` changes the port. It uses template replies and invented orders, and it loads no language model. The [plan](superpowers/specs/2026-12-26-store-assistant-design.md) says what comes next.

Count which tickets get the safety reply, by the sorting alone and with the danger word list. Run it again, with a new version in the name, after every change of `configs/store-danger-words-v1.yaml`. The command refuses an existing file:

```powershell
.venv\Scripts\python -m evaluation.check_safety_reply --list-changed-after-validation --output artifacts/public/store-safety-validation-v3.json
```

### Compare writers on the 100 validation tickets

Every command refuses an existing file. Published files end in `-v1`, so use a new version in the name.

Check the tickets after a change, and choose the 40 that a person reads. The choice was made once, with seed 42, before any model wrote a reply. Do not make a new one for the same tickets:

```powershell
.venv\Scripts\python -X utf8 -m evaluation.store_tickets check --output artifacts/public/store-tickets-check-v2.json
.venv\Scripts\python -X utf8 -m evaluation.store_tickets choose --seed 42 --output artifacts/private/store-tickets-to-read-again.json
```

Answer all tickets with the template replies:

```powershell
.venv\Scripts\python -X utf8 -m evaluation.run_store_writer templates --output artifacts/public/store-writer-templates-v2.jsonl --report artifacts/public/store-writer-templates-v2.json
```

For a model on another computer, save its inputs, run the job, and check the raw texts that come back. The job sends back one JSON line for each input with `ticket_id`, `input_sha256`, and either `raw` or `error`. `cut_off: true` marks a text that reached the length limit. The next section has such a job. The file names are examples:

```powershell
.venv\Scripts\python -X utf8 -m evaluation.run_store_writer collect --output artifacts/private/store-writer-inputs.jsonl
.venv\Scripts\python -X utf8 -m evaluation.run_store_writer replay --writer qwen3.5-4b --raw artifacts/private/qwen3.5-4b-raw.jsonl --output artifacts/public/store-writer-qwen3.5-4b-v1.jsonl --report artifacts/public/store-writer-qwen3.5-4b-v1.json
```

### A paid job that lets a language model write drafts

**This job costs money.** Nobody starts it before the user said yes to its cost. The prompt is in [store-writer-prompts-v1.yaml](../configs/store-writer-prompts-v1.yaml), and [the job](../evaluation/store_writer_job.py) is one file with its own packages.

Count the tokens of every prompt. This needs the two tokenizers in the local Hugging Face cache, and no weights:

```powershell
.venv\Scripts\python -X utf8 -m evaluation.store_job_files count --output artifacts/public/store-prompt-tokens-v2.json
```

Choose the 12 tickets of the small job, from the 60 that nobody reads. The choice was made once, with seed 42, before any model wrote a reply:

```powershell
.venv\Scripts\python -X utf8 -m evaluation.store_tickets choose-small-job --seed 42 --output artifacts/private/store-tickets-small-job-again.json
```

Write the finished prompts. A run is a prompt (`rules` or `examples`) and a way to write (`plain`, or `json` for a forced format). Without `--tickets`, all 93 tickets that reach a writer are used:

```powershell
.venv\Scripts\python -X utf8 -m evaluation.store_job_files prepare --tickets data/store-tickets-small-job-v1.json --runs rules-plain examples-plain rules-json examples-json --output artifacts/private/store-small-job-requests-v1.jsonl
```

Try the same script here first, for free. It needs `xgrammar`, which is not a package of this project, so install it into a folder of its own and name that folder in `PYTHONPATH`. Use a request file with two or three tickets, because a CPU is slow:

```powershell
.venv\Scripts\python evaluation/store_writer_job.py --model Qwen/Qwen2.5-0.5B-Instruct --requests FEW_REQUESTS.jsonl --minutes 5 --device cpu
```

Start the paid job. `--timeout` limits what it can cost, `--scheduling-timeout` limits the waiting for a GPU (`huggingface_hub` 2.8.0 has it, and the project's 2.5.0 does not), and no new reply starts after `--minutes`. The job needs no token. The script and the prompts go to a private bucket of the account:

```powershell
Remove-Item Env:HF_TOKEN -ErrorAction SilentlyContinue
uvx --from huggingface_hub==2.8.0 hf jobs uv run --flavor l4x1 --timeout 30m --scheduling-timeout 15m --name store-small-qwen --label project=store-assistant --env HF_HUB_DISABLE_PROGRESS_BARS=1 --detach evaluation/store_writer_job.py --model Qwen/Qwen3.5-4B --requests artifacts/private/store-small-job-requests-v1.jsonl --minutes 24
```

Save the log, take the replies out of it, and check them as the page would. `read` writes one file for each run, which `run_store_writer replay` can read too:

```powershell
uvx --from huggingface_hub==2.8.0 hf jobs logs JOB_ID > artifacts/private/store-small-job.log
.venv\Scripts\python -X utf8 -m evaluation.store_job_files read --log artifacts/private/store-small-job.log --requests artifacts/private/store-small-job-requests-v1.jsonl --folder artifacts/private/store-small-job
.venv\Scripts\python -X utf8 -m evaluation.store_job_files report --folder artifacts/private/store-small-job --lines artifacts/public/store-small-job-v2.jsonl --report artifacts/public/store-small-job-v2.json
```

### The page for the reader

Make the page for the reader from the lines of several writers, and read the saved answers back. The key says who wrote each reply, so the reader must not open it before all answers are saved:

```powershell
.venv\Scripts\python -X utf8 -m evaluation.reading_sheet make --lines artifacts/public/store-writer-templates-v1.jsonl artifacts/public/store-writer-qwen3.5-4b-v1.jsonl --seed 42 --output artifacts/private/reading-sheet-v1.html --key artifacts/private/reading-sheet-key-v1.json
.venv\Scripts\python -X utf8 -m evaluation.reading_sheet import --answers artifacts/private/reading-answers-initial_user.json --key artifacts/private/reading-sheet-key-v1.json --output artifacts/public/store-judgements-v1.json
```
