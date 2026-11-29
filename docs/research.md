# Research notes — 2026-11-29

These are primary-source findings used to plan the project. They are not benchmark results or claims that the implementation has been verified.

## Hub account and publication

- `hf auth whoami` succeeds for `MenemAI`. The authenticated Hub API reports `isPro=false`, `canPay=true`.
- Current Spaces documentation says Static Spaces are free; Gradio/Docker compute Spaces require a paid plan, except eligible free personal accounts can host up to two ZeroGPU Gradio Spaces. `cpu-basic` has no hourly charge but is not automatically available to a free non-PRO account.
- Docker is appropriate for the canonical FastAPI service but cannot use ZeroGPU. A paid plan/hardware decision is separate from Jobs credits.
- Gradio ZeroGPU workers are separate, eventually reclaimed processes. Keep the complete scheduler/cache lifecycle in one bounded `@spaces.GPU` invocation; never assume cross-call cache/scheduler persistence.
- A static Space can play checksummed recorded traces without live inference and must label them as replay.

Sources: https://huggingface.co/docs/hub/spaces-overview, https://huggingface.co/docs/hub/spaces-zerogpu, https://huggingface.co/docs/hub/spaces-sdks-docker, https://huggingface.co/docs/hub/spaces-sdks-static

## Jobs and training

- Jobs require a positive credit balance and bill per minute while Starting/Running. Default timeout is 30 minutes; explicit timeout is required for longer runs.
- Official hardware API at research time reported `t4-small` at about $0.40002/hour and `cpu-basic` at about $0.01002/hour. Refresh immediately before every proposed run.
- Jobs are ephemeral. Upload checkpoints/adapters before termination, inspect the final status and logs, and include failed-run costs in the project ledger.
- The installed local `hf` CLI is older than the current Jobs/Spaces command reference. Upgrade in an isolated environment before using `hf jobs hardware`, `hf spaces ...`, or `--dry-run`.
- Use a dedicated fine-grained token scoped to the intended repos, passed as a Job secret, not a broad token in source.

Sources: https://huggingface.co/docs/hub/jobs-quickstart, https://huggingface.co/docs/hub/jobs-pricing, https://huggingface.co/docs/hub/jobs-training, https://huggingface.co/api/jobs/hardware, https://huggingface.co/docs/hub/security-tokens

## Model and decoding

- Public Hub metadata reported candidate Qwen commit `7ae557604adf67be50417f59c2c2f167def9a775`, Apache-2.0, ungated. Re-resolve and smoke-test before final manifest freeze.
- Model configuration: 24 layers, 14 query heads, 2 KV heads, hidden size 896, head dimension 64, 32768 model context. Tokenizer metadata may expose 131072; use model config plus a much smaller explicit serving limit.
- Qwen's saved generation config enables sampling (`do_sample=true`) and has EOS IDs `[151645,151643]`. Explicitly use greedy decoding for comparisons.
- Qwen2.5's chat template does not contain `{% generation %}`/`{% endgeneration %}`; TRL conversational prompt-completion with `completion_only_loss=True` is preferable to relying on `assistant_only_loss=True`.
- Transformers cache APIs changed across v4/v5. Pin one version, inspect its Qwen forward/cache implementation, and use its public cache operations. Do not infer left-padded logical positions from a batch-wide physical cache length.
- Transformers' production continuous batching is a separate paged/manager system, not evidence that a custom DynamicCache/PEFT scheduler is correct.

Sources: https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct, https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct, https://huggingface.co/docs/transformers/main/en/cache_explanation, https://huggingface.co/docs/transformers/main/en/generation_strategies, https://huggingface.co/docs/transformers/main/en/continuous_batching, https://huggingface.co/docs/trl/main/en/sft_trainer

## PEFT and quantization

- PEFT supports inference with different LoRA adapters in one batch via per-row `adapter_names`; `__base__` selects base for that row. It is inference-only, incompatible with merged adapters, and has overhead/subbatching caveats.
- Validate unknown adapter names before forward; lower layers may skip them silently and produce base output. Never use global adapter switching for per-request serving.
- TorchAO integration documents CPU support, but that is not proof of an optimized Windows/x86 INT8 kernel or faster inference. Inspect actual installed operators and measure compressed weights, process RSS, conversion peak, KV memory, latency, and quality independently.

Sources: https://huggingface.co/docs/peft/main/en/developer_guides/lora, https://huggingface.co/docs/peft/main/en/developer_guides/quantization, https://huggingface.co/docs/transformers/main/en/quantization/torchao

## Dataset search and policy

- Searches for Egyptian Arabic e-commerce/support-ticket datasets did not locate a suitable ready-made source with this project's policy labels and matched Egyptian/MSA/code-switch/Arabizi scenarios.
- Related public resources such as Arabic reviews and Arabizi transliteration corpora may support source-approved external validation or language research; they do not supply this business policy's routing/urgency labels.
- Hybrid approach: original authored scenarios plus separately approved licensed Internet-derived examples. Preserve source/license/provenance, minimize PII, deduplicate before group-based splitting, and have the user review every claimed reviewed example. Automatic labels remain drafts.
- Examples found during search (not automatically approved for training): https://huggingface.co/datasets/Ruqiya/Arabic_Reviews_of_SHEIN, https://huggingface.co/datasets/arbml/arabic_100k_reviews, https://huggingface.co/datasets/arbml/Arabizi_Transliteration

## Local starting conditions

- Target directory was empty at project start.
- Default Python 3.12 has a broken NumPy/Torch combination; use a fresh `.venv`.
- A separate existing project environment has CPU Torch and older libraries, but the project must not depend on it.
- Local GTX 1650 has 4 GiB VRAM and no verified CUDA PyTorch setup; CPU is the initial baseline.
- Docker CLI exists but its Linux engine was not running.
- Git is installed; `gh` is absent. GitHub MCP authorization is malformed. Use authenticated Git or install/authenticate `gh` before publication; do not treat the connector as available.
