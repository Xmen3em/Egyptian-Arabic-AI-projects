# Store assistant: documentation notes

Read on 2026-12-29; every link was opened again on 2026-12-30. These are findings from documentation, model files and source code, not measurements.

"Local check" means I ran the pinned tokenizer or config code on this computer, without model weights. "My arithmetic" means I computed it from published numbers.

## What changes the plan

1. **TRL's defaults can spoil the paid training run without an error.**
   - `max_length` is 1024 and only the start is kept, so a long prompt cuts off the reply. Examples with no reply left are dropped. Set `max_length` from a real token count. ([config](https://github.com/huggingface/trl/blob/v1.21.0/trl/trainer/sft_config.py), [trainer](https://github.com/huggingface/trl/blob/v1.21.0/trl/trainer/sft_trainer.py))
   - If the model is given as a name, TRL loads it in `float32` and picks the image-and-text class. Load the text model yourself in `bfloat16` and pass it in. ([trainer](https://github.com/huggingface/trl/blob/v1.21.0/trl/trainer/sft_trainer.py), [loader](https://github.com/huggingface/trl/blob/v1.21.0/trl/trainer/utils.py))
2. **By its config, untrained Qwen3.5-4B would not stop at the end of its reply in plain `generate`.** The config names only token 248044 as the end, but the chat template ends a turn with 248046. TRL adds the missing token during training, so a comparison without a fix would be unfair. Pass `eos_token_id=[248046, 248044]` for both. ([config](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/config.json), [tokenizer](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/tokenizer_config.json), [trainer](https://github.com/huggingface/trl/blob/v1.21.0/trl/trainer/sft_trainer.py))
3. **There is no fixed Shopify token to copy into a secret.** Custom apps can no longer be created in the Shopify admin. A Dev Dashboard app exchanges a client ID and secret for a token that lasts 24 hours. Store the ID and secret, and let the code request the token. ([access tokens](https://shopify.dev/docs/apps/build/authentication-authorization/access-tokens))
4. **The free demo cannot run the FastAPI page unchanged.** ZeroGPU accepts only the Gradio SDK ([ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu)). `gradio.Server` can serve our own HTML, but on ZeroGPU the browser must call it through `@gradio/client` ([Server mode](https://github.com/gradio-app/gradio/blob/gradio@6.34.0/guides/09_gradio-clients-and-lite/08_server-mode.md)). The newest torch in the ZeroGPU list is 2.13.0, and the project pins 2.15.0.
5. **The app needs the delivery date, and the order status does not have it.** `RET-14` and `DEF-30` count days from receipt. The order-level status has no "delivered" value ([enum](https://shopify.dev/docs/api/admin-graphql/2026-10/enums/OrderDisplayFulfillmentStatus)). Read `fulfillments { deliveredAt }` too ([Fulfillment](https://shopify.dev/docs/api/admin-graphql/2026-10/objects/Fulfillment)).
6. **Test orders will disappear from the demo after 60 days** unless the app also has `read_all_orders` ([scopes](https://shopify.dev/docs/api/usage/access-scopes)). Keep the invented order file as the default source.
7. **LoRA needs a written list of target layers.** PEFT 0.22.0 has no default for this model ([constants](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/utils/constants.py)). The usual `q_proj` and `v_proj` exist in only 8 of its 32 layers.
8. **Never put Nile-Chat replies in the training data.** Under the Gemma terms, a model trained on Gemma outputs to perform like Gemma is a "Model Derivative" ([terms](https://ai.google.dev/gemma/terms)). Using it only for comparison is fine.
9. **The comparison with Nile-Chat may be unfair to it.** It was trained with at most 2,048 tokens per example ([card](https://huggingface.co/MBZUAI-Paris/Nile-Chat-4B)). Count the tokens of the 20-policy prompt first, and report it as a limit.
10. **Cheaper drafting:** the official FP8 weights of Qwen3.8-27B are 30.9 GB ([files](https://huggingface.co/Qwen/Qwen3.8-27B-FP8)). They should fit one L40S (48 GB) at $1.80 an hour. The full weights are 55.6 GB and need an A100 at $2.50 ([prices](https://huggingface.co/docs/hub/jobs-pricing)).
11. **vLLM needs its own environment.** Version 0.36.0 requires torch 2.14.0, FastAPI below 0.137 and `huggingface_hub` 2.6.0 or newer. All three conflict with the project's pins. ([PyPI](https://pypi.org/pypi/vllm/0.36.0/json))
12. **Write Arabic JSON with `ensure_ascii=False`.** Python escapes non-ASCII text by default ([docs](https://docs.python.org/3.12/library/json.html)). Local check on the plan's own example reply: 128 tokens unescaped, 1,063 escaped.
13. **OWASP now has a 2026 list.** The numbers changed, and it advises removing invisible characters from inputs and outputs ([list](https://genai.owasp.org/top-10-for-llm-applications-2026/), [LLM01](https://genai.owasp.org/llm2026/llm012026-prompt-injection/)).
14. **The existing API key check blocks the new page.** It refuses every path except `/healthz` and `/readyz` (`src/egy_ticket_serving/server/api_key.py`). If that server also serves the page, the page's own files must be added to `OPEN_PATHS`. A separate small app for the page avoids this.

## 1. Qwen3.5-4B

- Not gated, Apache 2.0. The planned commit is still the newest one ([API](https://huggingface.co/api/models/Qwen/Qwen3.5-4B)).
- It is multimodal. `config.json` names `Qwen3_5ForConditionalGeneration` and has a vision part ([config](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/config.json)).
- For text, use `Qwen3_5ForCausalLM` ([docs](https://huggingface.co/docs/transformers/v5.24.1/en/model_doc/qwen3_5)). `AutoModelForCausalLM` picks it ([mapping](https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/models/auto/modeling_auto.py)). It skips the vision and `mtp` weights ([source](https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py)).
- The model code first appears in transformers [5.2.0](https://github.com/huggingface/transformers/blob/v5.2.0/src/transformers/models/qwen3_5/__init__.py); the same file is missing at the 5.1.0 tag. So 5.24.1 supports it.
- 32 layers: 24 use linear attention and 8 use full attention ([config](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/config.json)).
- Without the packages `causal_conv1d` and `fla`, it silently uses slower code that needs more memory ([docs](https://huggingface.co/docs/transformers/v5.24.1/en/model_doc/qwen3_5)).
- **Thinking off:** pass `enable_thinking=False` to `apply_chat_template`. The prompt then ends with an empty `<think></think>` block ([template](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/chat_template.jinja)). `/think` and `/nothink` are not officially supported ([card](https://huggingface.co/Qwen/Qwen3.5-4B)).
- **Recommended settings, thinking off:** `temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5` ([card](https://huggingface.co/Qwen/Qwen3.5-4B)).
  - The card warns that a high `presence_penalty` can mix languages. That matters for Arabic, so test a lower value.
  - `presence_penalty` is not in the transformers [generation config](https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/generation/configuration_utils.py). vLLM has it.
- **End tokens:** `<|im_end|>` is 248046 and `<|endoftext|>` is 248044 ([tokenizer](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/tokenizer_config.json)). The repo has no `generation_config.json`. Local check: transformers 5.24.1 then uses only 248044.
- **Size:** 4.66 billion parameters, almost all `bfloat16`, 9.32 GB ([API](https://huggingface.co/api/models/Qwen/Qwen3.5-4B)). The text part alone is 4.21 billion and 8.41 GB, from the safetensors headers.
- **Memory, my arithmetic:** 8.4 GB for the text weights in `bfloat16`, 16.8 GB in `float32`, and about 0.13 GB of attention cache for each 4,096 tokens.
- Batches need left padding ([docs](https://huggingface.co/docs/transformers/v5.24.1/en/model_doc/qwen3_5)).

**Not confirmed:** an official memory figure for inference or LoRA. LoRA should fit 24 GB, but the small test job must show it.

## 2. Qwen3.8-27B and Nile-Chat-4B

**Qwen3.8-27B**

- Not gated, Apache 2.0 ([API](https://huggingface.co/api/models/Qwen/Qwen3.8-27B)). The [licence file](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/LICENSE) does not mention model outputs.
- Same class as the 4B model ([config](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)). The same `enable_thinking=False` and the same thinking-off settings apply ([card](https://huggingface.co/Qwen/Qwen3.8-27B)).
- Its `generation_config.json` lists both end tokens ([file](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/generation_config.json)).
- Qwen publishes [Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8). It has 30.9 GB of weights, against 55.6 GB.
- vLLM runs full FP8 on Ada, Hopper and Blackwell cards. Older Ampere cards, such as the A100, use FP8 for the weights only ([vLLM](https://github.com/vllm-project/vllm/blob/v0.36.0/docs/features/quantization/llm_compressor/fp8.md)). The [L40S](https://www.nvidia.com/en-us/data-center/l40s/) is Ada.
- **Recommendation:** FP8 on `l40sx1`, text only. That leaves about 17 GB for the cache and working memory (my arithmetic). The vLLM recipe asks for transformers 5.8.0 or newer ([recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-27B)).

**Nile-Chat-4B**

- Not gated, licence `gemma` ([API](https://huggingface.co/api/models/MBZUAI-Paris/Nile-Chat-4B)). Text only, class `Gemma3ForCausalLM` ([config](https://huggingface.co/MBZUAI-Paris/Nile-Chat-4B/blob/main/config.json)). 3.88 billion parameters, 7.76 GB.
- It stops at tokens 1 and 106 ([file](https://huggingface.co/MBZUAI-Paris/Nile-Chat-4B/blob/main/generation_config.json)). Its template has no thinking switch. It joins the system text to the first user message ([tokenizer](https://huggingface.co/MBZUAI-Paris/Nile-Chat-4B/raw/main/tokenizer_config.json)).
- **Gemma terms, changed 2026-04-01** ([terms](https://ai.google.dev/gemma/terms)):
  - Google claims no rights in outputs, and outputs are not "Model Derivatives".
  - A model trained on Gemma outputs to perform similarly is one, and the terms then cover it.
  - Offering Gemma as a hosted service counts as distribution, with conditions. Keep Nile-Chat out of the public demo.

**Not confirmed:** generation speed of the 27B model on any of these cards.

## 3. Training with TRL and PEFT

- **Versions:** TRL 1.21.0 (2026-12-29) accepts transformers 4.56.2 or newer except 5.25.0, so 5.24.1 is fine ([PyPI](https://pypi.org/pypi/trl/1.21.0/json)). PEFT 0.22.0 is from 2026-11-19 and sets no transformers version ([PyPI](https://pypi.org/pypi/peft/0.22.0/json)).
- **Format:** use conversational `prompt` and `completion` columns. The loss then covers only the reply ([SFT docs](https://huggingface.co/docs/trl/v1.21.0/en/sft_trainer)).
- `assistant_only_loss=True` would also work. TRL swaps in a training template when it recognises the original, and Qwen3.5-4B is covered ([templates](https://github.com/huggingface/trl/blob/v1.21.0/docs/source/chat_templates.md)). It adds nothing for one reply per example.
- **Thinking off:** add a column `chat_template_kwargs` with `{"enable_thinking": False}` to every row. TRL passes it to the template ([source](https://github.com/huggingface/trl/blob/v1.21.0/trl/trainer/sft_trainer.py)). Local check: prompt and full text then match token for token. Without it they do not.
- **Length:** `max_length=1024` and `truncation_mode="keep_start"` are the defaults. `max_length=None` turns cutting off ([config](https://github.com/huggingface/trl/blob/v1.21.0/trl/trainer/sft_config.py)).
- **Packing:** off by default. Leave it off. TRL flattens packed rows for this model and relies on special kernels ([source](https://github.com/huggingface/trl/blob/v1.21.0/trl/trainer/sft_trainer.py)). The plain PyTorch fallback ignores the row limits it is given ([source](https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py)), so examples could leak into each other. That last step is my reading of the code.
- **Target layers:** no source gives a recommended list for this model. PEFT documents `target_modules="all-linear"` as the QLoRA-style choice ([guide](https://huggingface.co/docs/peft/main/en/developer_guides/lora)). On the text class, this list covers both kinds of attention and the MLP:
  - `q_proj, k_proj, v_proj, o_proj, in_proj_qkv, in_proj_z, out_proj, gate_proj, up_proj, down_proj`
  - Names are from the [weight index](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/model.safetensors.index.json).
- **Other defaults:** `bf16=True`, `gradient_checkpointing=True`, `learning_rate=2e-5` ([config](https://github.com/huggingface/trl/blob/v1.21.0/trl/trainer/sft_config.py)). For adapters TRL suggests about `1e-4` ([SFT docs](https://huggingface.co/docs/trl/v1.21.0/en/sft_trainer)).
- **Save and load:** `trainer.save_model(path)`, then `PeftModel.from_pretrained(base_model, path)`, then optionally `merge_and_unload()` ([TRL](https://github.com/huggingface/trl/blob/v1.21.0/docs/source/peft_integration.md)). A merged model is much larger but a bit faster ([PEFT](https://huggingface.co/docs/peft/v0.22.0/en/developer_guides/checkpoint)).
- Load the base with the same class as in training. The two classes name their layers differently.
- **Repeatable runs:** set `seed`, `data_seed` and, if the slowdown is acceptable, `full_determinism=True` ([docs](https://huggingface.co/docs/transformers/v5.24.1/en/main_classes/trainer)). TRL sets the seed before it creates the adapter only when it builds the adapter itself, so pass `peft_config`. Pin the image, package versions, model commit and GPU type.

**Not confirmed:** whether the fast kernels give identical results between runs. The docs say some kernels differ slightly from PyTorch ([kernels](https://huggingface.co/docs/transformers/v5.24.1/en/kernel_doc/overview)).

## 4. Valid JSON output

- **vLLM 0.36.0:** `SamplingParams(structured_outputs=StructuredOutputsParams(json=schema))`. The old `guided_json` names were removed in 0.12.0 ([docs](https://github.com/vllm-project/vllm/blob/v0.36.0/docs/features/structured_outputs.md)).
  - `LLM.chat` accepts `chat_template_kwargs`, so thinking can be turned off there ([source](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/entrypoints/llm.py)).
  - `language_model_only=True` skips the image part ([source](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/engine/arg_utils.py)).
  - Qwen3.5 and Gemma 3 text models are both supported, also with LoRA ([models](https://github.com/vllm-project/vllm/blob/v0.36.0/docs/models/supported_models.md)).
- **Plain transformers:** its generation docs list no JSON schema option ([docs](https://huggingface.co/docs/transformers/v5.24.1/en/internal/generation_utils)). XGrammar 0.2.9 adds one: `xgr.contrib.hf.LogitsProcessor(compiled_grammar)`, passed as `logits_processor=[...]`. Create a new one for each `generate` call ([source](https://github.com/mlc-ai/xgrammar/blob/v0.2.9/python/xgrammar/contrib/hf.py)).
  - Pass `config.text_config.vocab_size` (248320) as the vocabulary size, because the tokenizer is smaller.
- **Quality:** vLLM advises describing the schema and its fields in the prompt too, because it can improve results a lot ([docs](https://github.com/vllm-project/vllm/blob/v0.36.0/docs/features/structured_outputs.md)).
- **Arabic:** XGrammar's rule for strings allows both direct Arabic and `\uXXXX` escapes ([source](https://github.com/mlc-ai/xgrammar/blob/v0.2.9/cpp/json_schema_converter.cc)). `json.loads` reads both. Unescaped training examples should keep the output short.
- **Suggestion:** make `policy_ids` an `enum` list of the real IDs. The model then cannot invent one.
- A schema does not stop a cut-off reply. If the token limit is reached first, parsing fails and the template reply is used.

**Not confirmed:** measured effect of constrained output on Arabic quality, and XGrammar running on ZeroGPU.

## 5. Hugging Face Jobs

Prices read 2026-12-29 from the [hardware API](https://huggingface.co/api/jobs/hardware) and the [price page](https://huggingface.co/docs/hub/jobs-pricing):

| Flavor | GPU memory | Per hour | Use here |
|---|---|---|---|
| `t4-small` | 16 GB | $0.40 | Small models only |
| `l4x1` | 24 GB | $0.80 | Cheapest for LoRA; availability was "low" |
| `a10g-small` | 24 GB | $1.00 | LoRA and step 2 |
| `a10g-large` | 24 GB | $1.50 | Only more CPU and RAM |
| `l40sx1` | 48 GB | $1.80 | 27B in FP8 |
| `a100-large` | 80 GB | $2.50 | 27B in full, faster training |
| `rtx-pro-6000` | 96 GB | $2.75 | Not needed |

- My arithmetic: the plan's $4 for step 3 is 2.2 hours on `l40sx1`. Its $5 for step 4 is 5 hours on `a10g-small`, or 1.6 hours for each of 3 seeds.
- Billing is per minute while Starting or Running, and build time is free. The default timeout is 30 minutes ([prices](https://huggingface.co/docs/hub/jobs-pricing)).
- Waiting for hardware has its own limit, `--scheduling-timeout`, 24 hours by default ([configuration](https://huggingface.co/docs/hub/jobs-configuration)).
- Jobs get no token by default. `-s HF_TOKEN` sends one as an encrypted secret ([training](https://huggingface.co/docs/hub/jobs-training)). Use a fine-grained token for named repos ([tokens](https://huggingface.co/docs/hub/security-tokens)).
- **The disk is deleted when a job ends**, also after a failure or timeout ([training](https://huggingface.co/docs/hub/jobs-training)). Push checkpoints with `push_to_hub=True` and `hub_strategy="checkpoint"` ([TRL](https://huggingface.co/docs/trl/v1.21.0/en/jobs_training)), or write to a bucket: `-v hf://buckets/<user>/<name>:/out`.
- Buckets are read-write. Model and dataset mounts are read-only ([configuration](https://huggingface.co/docs/hub/jobs-configuration)).
- `hf jobs uv run script.py` uploads only that file. To use the project package, mount its folder with `-v ./folder:/code` ([training](https://huggingface.co/docs/hub/jobs-training)).
- A script can carry its packages, flavor, timeout and secret names in its header. `--dry-run` prints the result without starting ([configuration](https://huggingface.co/docs/hub/jobs-configuration)).

## 6. Spaces with ZeroGPU

From the [ZeroGPU page](https://huggingface.co/docs/hub/spaces-zerogpu) unless another link is given:

- A free personal account can host 2 ZeroGPU Spaces, if the email is verified and the account is older than 30 days. A Docker Space needs a paid plan ([overview](https://huggingface.co/docs/hub/spaces-overview)).
- Gradio SDK only, Gradio 4 or newer. Python 3.12.12 or 3.10.13. Listed torch versions: 2.8.0 to 2.13.0.
- `@spaces.GPU(duration=60, size="large")` are the defaults. `duration` can be a number of seconds or a function. `large` has 48 GB, and `xlarge` has 96 GB at double the quota.
- **Daily GPU time:** 2 minutes without login, 5 minutes for a free account, 40 minutes for PRO. A free owner gets the same 5 minutes.
- Load the model on `cuda` at module level. Loading inside the GPU function is discouraged. `torch.compile` is not supported.
- **Own page:** `gradio.Server` is a FastAPI app, so `@app.get("/")` can return our HTML. Mark the model function with `@app.api(name=...)` ([Server mode](https://github.com/gradio-app/gradio/blob/gradio@6.34.0/guides/09_gradio-clients-and-lite/08_server-mode.md)).
  - A plain `fetch` to our own JSON route would lose the visitor's quota information, so the page needs a second way to call the model.
  - The official demo loads the client from a CDN ([demo](https://github.com/gradio-app/gradio/blob/gradio@6.34.0/demo/server_app/run.py)). A strict content policy must allow that, or the file must be hosted with the page.
- Gradio 6.34.0 accepts FastAPI 0.165.0 and `huggingface_hub` 2.5.0 ([PyPI](https://pypi.org/pypi/gradio/6.34.0/json)).
- **Private Space:** only the owner and collaborators can open the app. "Protected" (public app, private code) needs PRO ([overview](https://huggingface.co/docs/hub/spaces-overview)). A company can try the free demo only when it is public, code included.
- Secrets are set in the Space settings and arrive as environment variables. Outgoing requests work only on ports 80, 443 and 8080 ([overview](https://huggingface.co/docs/hub/spaces-overview)).

**Not confirmed:** whether torch 2.15.0 works on ZeroGPU, whether a request is refused when its `duration` is longer than the quota left, and whether private ZeroGPU Spaces have extra limits.

## 7. Shopify

- **Version:** `2026-10` is the latest stable version, supported until 2027-10-16. `2027-01` becomes stable on 2027-01-01 ([versions](https://shopify.dev/docs/api/usage/versioning)).
- **Token:** create an app in the Dev Dashboard, release a version with the scopes, and install it on the dev store ([steps](https://shopify.dev/docs/apps/build/dev-dashboard/create-apps-using-dev-dashboard)). Then send `grant_type=client_credentials`, `client_id` and `client_secret`. The token lasts 86,399 seconds. The app and store must be in the same organization ([guide](https://shopify.dev/docs/apps/build/authentication-authorization/client-credentials-grant)).
- **Scopes:** `read_orders` covers the last 60 days. `read_all_orders` extends it and does nothing alone. It needs Shopify's approval if the app belongs to a Partner organization, but not for a merchant organization's own app. `read_products` covers products ([scopes](https://shopify.dev/docs/api/usage/access-scopes)).
- **Protected customer data:** the `Order` object needs this access even without names ([Order](https://shopify.dev/docs/api/admin-graphql/2026-10/objects/Order)). In the Dev Dashboard, open Settings, then Access requests, and select only "Customer data", not name, address, phone or email. An app used only on a dev store needs no review ([rules](https://shopify.dev/docs/apps/launch/protected-customer-data)).
- **Test orders:** dev stores take test orders through the "Test payment gateway" ([dev stores](https://shopify.dev/docs/apps/build/stores/development-stores)). Card number 1 means success and 2 means failure ([help](https://help.shopify.com/en/partners/manage-clients-stores/test-orders)). `orderCreate` can also make them, but it needs `write_orders` and an "offline" token, and allows 5 a minute on a dev store ([orderCreate](https://shopify.dev/docs/api/admin-graphql/2026-10/mutations/orderCreate)).
- A "delivered" event through the API needs `write_fulfillments` ([mutation](https://shopify.dev/docs/api/admin-graphql/2026-10/mutations/fulfillmentEventCreate)). If test data is made this way, use a separate setup app, so the assistant's app stays read-only.
- **Statuses:** cash on delivery should appear as `PENDING`, which covers manual payments. No status means "paid twice" ([enum](https://shopify.dev/docs/api/admin-graphql/2026-10/enums/OrderDisplayFinancialStatus)), so `PAY-2X` stays with the invented file.
- **Rate limit:** 100 points a second with a bucket of 2,000 on a standard plan. One query may cost at most 1,000 ([limits](https://shopify.dev/docs/apps/build/apis/graphql-admin/rate-limits)).
- **Minimal query** for `POST https://{shop}.myshopify.com/admin/api/2026-10/graphql.json` with the header `X-Shopify-Access-Token`. Fields checked against the [query](https://shopify.dev/docs/api/admin-graphql/2026-10/queries/orders) and object pages, not run:

```graphql
query Orders($first: Int!, $after: String) {
  orders(first: $first, after: $after, sortKey: CREATED_AT, reverse: true) {
    pageInfo { hasNextPage endCursor }
    nodes {
      name createdAt cancelledAt displayFinancialStatus displayFulfillmentStatus returnStatus
      totalPriceSet { shopMoney { amount currencyCode } }
      fulfillments(first: 5) { displayStatus deliveredAt estimatedDeliveryAt }
      lineItems(first: 20) { nodes { name quantity originalUnitPriceSet { shopMoney { amount currencyCode } } } }
    }
  }
}
```

**Not confirmed:** whether manual payment (cash on delivery) can be tested on a dev store. The help page rules it out for client transfer stores.

## 8. FastAPI and the page

- FastAPI 0.165.0 serves a folder with `StaticFiles`, or with `app.frontend("/", directory=...)`, where normal routes win over files ([static files](https://github.com/fastapi/fastapi/blob/0.165.0/docs/en/docs/tutorial/static-files.md), [frontend](https://github.com/fastapi/fastapi/blob/0.165.0/docs/en/docs/tutorial/frontend.md)). For one page, three fixed paths (HTML, CSS, JS) fit the exact matching in `OPEN_PATHS`.
- **API key:** the agent types it into the page, and the script sends it in `X-API-Key`. Never put it in the HTML, the script or the address. Keep it in a variable, or in `sessionStorage`, which is cleared when the tab closes ([MDN](https://developer.mozilla.org/en-US/docs/Web/API/Window/sessionStorage)). OWASP prefers it to `localStorage`, but any script injected into the page can read both ([OWASP](https://cheatsheetseries.owasp.org/cheatsheets/HTML5_Security_Cheat_Sheet.html)).
- **Content policy** for the local page, my proposal from the [MDN guide](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/CSP): `default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'`. It blocks inline scripts, so the script needs its own file. The Space needs another policy, because Hugging Face shows the app in a frame.
- Put model text on the page with `textContent`, not `innerHTML` ([MDN](https://developer.mozilla.org/en-US/docs/Web/API/Node/textContent)).
- **Right to left:** `<html dir="rtl" lang="ar-EG">`. Do not set direction in CSS ([W3C](https://www.w3.org/International/questions/qa-html-dir)). `arz` is the registered code for Egyptian Arabic ([IANA](https://www.iana.org/assignments/language-subtag-registry/language-subtag-registry)), so either tag is valid.
- Use `dir="auto"` for the customer message, which may be Arabizi. Use `dir="rtl"` for the reply: `auto` follows the first letter, so a reply that starts with a Latin product name would flip.
- Wrap order numbers, policy IDs and product names in `<bdi>` ([W3C](https://www.w3.org/International/articles/inline-bidi-markup/)).

**Not confirmed:** whether a Space can send its own content policy. The `custom_headers` setting allows only three other headers ([reference](https://huggingface.co/docs/hub/spaces-config-reference)).

## 9. LLM safety

From the OWASP Top 10 for LLM Applications 2026 ([list](https://genai.owasp.org/top-10-for-llm-applications-2026/)):

- **[LLM01 Prompt Injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection/).** No reliable prevention exists, so limit what a successful attack can reach. Customer tickets are named as an attack path. For this app:
  - Mark the customer message as data in the prompt. This helps only partly.
  - Check the output in code. A schema catches a wrong format, not a wrong meaning.
  - Remove invisible characters (zero-width, tag block, variation selectors) before the model and before display.
  - Show the person the exact text they approve. OWASP warns that many approvals tire the reviewer.
  - Mixed-language and less common languages raise attack success, so include Arabizi among the 20 trick messages.
- **[LLM03 Excessive Agency](https://genai.owasp.org/llm2026/llm032026-excessive-agency/).** Its causes are too many functions, permissions or too much autonomy. No tools, no send button and read-only Shopify scopes follow its advice.
- **[LLM10 Improper Output Handling](https://genai.owasp.org/llm2026/llm102026-improper-output-handling/).** Treat model text like user input: encode it, use a strict content policy, and do not render Markdown, images or link previews.
- **[LLM07 Misinformation](https://genai.owasp.org/llm2026/llm072026-misinformation/).** This is the closest match to the plan's main risk. One example is an agent that misreads a policy and approves a wrong refund. It advises grounding claims in current sources, required fields, and separating facts from assumptions.
- **[LLM06 Unbounded Consumption](https://genai.owasp.org/llm2026/llm062026-unbounded-consumption/).** The public demo needs an input length limit and a rate limit.

The mapping to this app is mine. OWASP does not describe this exact setup.

## 10. What we take from the study repo

The user studies [ai-system-design](https://github.com/amitshekhariitbhu/ai-system-design/blob/4f95b706f13b6cc660e61b6d5bafe2bb765303e5/README.md) (Apache 2.0, read at commit `4f95b70`). It is one person's guide, so it is used here for concepts, not as proof of facts.

**Roles.** Its [customer support example](https://github.com/amitshekhariitbhu/ai-system-design/blob/4f95b706f13b6cc660e61b6d5bafe2bb765303e5/README.md#a-concrete-example-customer-support) uses four agents. It also says to [start with a fixed workflow](https://github.com/amitshekhariitbhu/ai-system-design/blob/4f95b706f13b6cc660e61b6d5bafe2bb765303e5/README.md#ai-orchestration-vs-ai-agents) and use an agent only when the steps cannot be known in advance. Our steps are known, so only the writer is a language model:

| Role in the guide | In this app |
|---|---|
| Orchestrator | Plain code, always in the same order |
| Router | `clf-v1` gives the team and urgency |
| Researcher | Code loads the order and the store policies |
| Writer | Templates first, then Qwen |
| Critic | Code checks, then a person |

**Rules**

| Rule in the guide | How it applies here |
|---|---|
| [A prompt is a request, code is a rule](https://github.com/amitshekhariitbhu/ai-system-design/blob/4f95b706f13b6cc660e61b6d5bafe2bb765303e5/README.md#prompt-injection) | Time limits, policy IDs and amounts are checked in code. |
| [Least privilege, and a person approves](https://github.com/amitshekhariitbhu/ai-system-design/blob/4f95b706f13b6cc660e61b6d5bafe2bb765303e5/README.md#prompt-injection) | No tools, no send button, read-only orders. |
| [Test attacks before every release](https://github.com/amitshekhariitbhu/ai-system-design/blob/4f95b706f13b6cc660e61b6d5bafe2bb765303e5/README.md#ai-red-teaming) | 20 trick messages are in the final test. |
| [Fall back to something simpler](https://github.com/amitshekhariitbhu/ai-system-design/blob/4f95b706f13b6cc660e61b6d5bafe2bb765303e5/README.md#graceful-degradation) | The template reply is shown when a check fails. |
| [Fixed text first, changing text last](https://github.com/amitshekhariitbhu/ai-system-design/blob/4f95b706f13b6cc660e61b6d5bafe2bb765303e5/README.md#prompt-cache) | Rules and policies, then the order, then the message. |
| [Version prompts and test every change](https://github.com/amitshekhariitbhu/ai-system-design/blob/4f95b706f13b6cc660e61b6d5bafe2bb765303e5/README.md#prompt-management) | Prompts live in a config file with a hash, as in the rest of the project. |
| [Fine-tuning teaches behaviour, not facts](https://github.com/amitshekhariitbhu/ai-system-design/blob/4f95b706f13b6cc660e61b6d5bafe2bb765303e5/README.md#fine-tuning-infrastructure) | Policies stay in the prompt. The guide says most teams fine-tune too early, so ours must beat the untrained model. |
| [Remove personal data before the model](https://github.com/amitshekhariitbhu/ai-system-design/blob/4f95b706f13b6cc660e61b6d5bafe2bb765303e5/README.md#pii-redaction) | Real complaints are cleaned first. The demo asks visitors not to enter real data. |

**Where we differ, on purpose**

- **No vector database.** The guide's support chatbot searches 500 articles. About 20 short policies fit in one prompt.
- **A person decides the result, not a model.** The guide allows an [LLM as a judge](https://github.com/amitshekhariitbhu/ai-system-design/blob/4f95b706f13b6cc660e61b6d5bafe2bb765303e5/README.md#llm-as-a-judge), but only after checking it against human labels. Here it could only help to find weak replies.
- **No message logs.** The guide logs prompts with personal data removed. This app logs counts and times only.
