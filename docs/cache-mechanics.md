# KV-cache mechanics: shapes, position invariants, and measured latency

This is a small **pre-P3 local experiment**, not a production benchmark or a task-quality evaluation. It uses `Qwen/Qwen2.5-0.5B-Instruct` at revision `7ae557604adf67be50417f59c2c2f167def9a775`, Python 3.12.6, Transformers 5.24.1, Torch 2.15.0+cpu, FP32 CPU, eager attention, and greedy decoding. Production decoding source is unchanged.

## One prompt: forwards are not tensor work

The one-case [parity report](../artifacts/public/cache-mechanics-parity-v1.json) preserves exact token/stop-reason parity and logits within `atol=rtol=0.0001`. The rendered prompt is 143 tokens; eight visible tokens are generated and all three paths make eight forwards.

| Path | Actual `input_ids` shapes |
|---|---|
| Full context | `[1,143]`, `[1,144]`, …, `[1,150]` |
| Cached | `[1,143]` prefill, then seven `[1,1]` forwards; mask width grows from 143 to 150 |

Thus equal forward counts do not mean equal computation. Full context repeatedly processes the prompt and generated prefix. Cached decoding computes the prompt once and thereafter submits one new token against the retained KV cache. This experiment records actual shapes and elapsed times; it does not claim FLOP counts from those shapes alone.

## The deliberate position bug fails

For left-padded cached decoding, the next logical position must be:

```python
state.next_position = state.attention_mask.sum(dim=-1) - 1
```

The mutation runner replaces this only within its own process with the physical mask width minus one. With two left-padding tokens and two real prompt tokens, [the preserved failure](../artifacts/public/cache-position-mutation-v1.json) shows:

- Padded positions `[[4]]`, `[[5]]`; correct positions `[[2]]`, `[[3]]`.
- Padded output `[16, 11, 16]`; isolated output `[16, 11, 15]`.
- Both stop at the three-token cap. The position invariant and padded/isolated parity fail.

The tiny-model test is different: it violates the position invariant while selecting the same tokens. Wrong positions need not change every token, so a token tie is not proof that the mutation is harmless.

## Repeated exact-length timing

[Raw timing evidence](../artifacts/public/cache-timing-v1.json) uses deterministic synthetic input tensors of exactly 20 or 200 valid tokens, all-ones masks, and `torch.arange(length).remainder(100)` IDs. **These are not shortened Qwen chat prompts.** Prompt tokenization/rendering and task quality are outside this measurement.

Each length uses batch size one, an eight-token output cap, one unreported warmup per path, and five alternating full/cached pairs. All ten pairs matched token IDs and stop reasons, generated eight visible tokens, stopped at the cap, and passed the logit tolerance. Maximum absolute logit difference: `0.000030517578125`.

| Valid prompt tokens | Median full wall (s) | Median cached wall (s) | Median full/cached ratio | Observed ratio range |
|---:|---:|---:|---:|---:|
| 20 | 1.233 | 0.920 | **1.403x** | 1.313x–1.485x |
| 200 | 4.036 | 1.266 | **3.222x** | 2.892x–3.990x |

The ratio is the median of the five paired wall-clock ratios for each length. The reported wall time includes the shape tracer, so these are local exploratory observations, not uninstrumented production latency. They support a speedup claim only for this exact pinned single-request CPU workload. They do not establish throughput, concurrency, cache-memory tradeoffs, or quality improvements.

At length 20, full-context input widths are 20–27; cached widths are 20 followed by seven one-token inputs. At length 200, full-context widths are 200–207; cached widths are 200 followed by seven one-token inputs. Both paths make eight forwards in every measured pair. Early EOS would change these counts and is covered separately by the first-step-EOS test.

## Reproduction

```powershell
.venv\Scripts\python -m evaluation.cache_mechanics parity --config configs/cache-mechanics-v1.yaml --output artifacts/public/cache-mechanics-parity-v1.json
.venv\Scripts\python -m evaluation.cache_mechanics mutation --config configs/cache-mechanics-v1.yaml --output artifacts/public/cache-position-mutation-v1.json
.venv\Scripts\python -m evaluation.cache_mechanics timing --config configs/cache-mechanics-v1.yaml --output artifacts/public/cache-timing-v1.json
```

The mutation command exits zero when it successfully demonstrates the intended failed position invariant. The report remains labeled `intentional_failed_cache_position_mutation`; zero does not mean the mutated decoder is correct. An experiment that fails to demonstrate the invariant violation raises an error after writing its report.
