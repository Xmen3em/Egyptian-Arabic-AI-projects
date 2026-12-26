# Environment and model reproducibility

## Supported P0 target

Python 3.12 on the local Windows CPU, with `float32` inference. The local CUDA GPU is not assumed to work. The project uses a fresh `.venv`, not another project's environment.

For new pre-P3 evidence, `configs/runtime-v1.yaml` and `configs/prompts-v1.yaml` both pin `attn_implementation=eager` and `torch_num_threads=1`; every model entry point applies the thread count. The new `artifacts/public/environment-v1.json` records these settings with the package snapshot. The original `environment.json` and historical baseline outputs remain preserved.

## Locks

`requirements-dev.lock` contains lightweight test/schema dependencies. `requirements-model.lock` adds the pinned model stack and package hashes. Both are generated with pip-tools for Python 3.12 using `--allow-unsafe` to include the required hashed `setuptools` package; pip-tools otherwise comments it out and a fresh hash-enforcing install fails. The local editable project is installed separately with `--no-deps`, because an editable local directory has no distributable hash and should not appear as an absolute path in a lockfile.

`requirements-server.lock` holds only what the `clf-v1` container needs, at the versions in `requirements-dev.lock`. It is generated on Linux, because a lock made on Windows adds Windows-only packages. The same lock installs on Arm and Intel. Regenerate it in PowerShell from the repo root after changing `requirements-server.in` or the dev lock:

```powershell
docker run --rm -v "${PWD}:/repo" -w /repo python:3.12.16-slim-trixie sh -c "pip install -q pip-tools==7.7.0 && pip-compile --generate-hashes --strip-extras --no-emit-index-url --output-file=requirements-server.lock requirements-server.in"
```

Model candidate versions resolved for P0:

- `torch==2.15.0`
- `transformers==5.24.1`
- `huggingface_hub==2.5.0`

P2 must inspect this Transformers version's cache API; P0 does not implement a custom cached decoder.

## Privacy

The environment report includes operating system, processor, RAM when available, package versions, and CPU/CUDA status. It deliberately excludes access tokens, environment-variable dumps, user/home paths, and GPU hostnames. No real customer data is part of the environment manifest.

## Model metadata

`evaluation.resolve_model` resolves `main` to a complete Hub commit SHA and hashes the model config, generation config, tokenizer config, and tokenizer JSON. An optional standalone chat-template file is hashed if present. A template embedded in tokenizer config is inspected by the smoke runner. `trust_remote_code` is always false.

The final model selection is not frozen until the 20-prompt smoke result is recorded. Model-size changes require a new pinned validation comparison.
