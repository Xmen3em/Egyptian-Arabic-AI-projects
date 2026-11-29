# Egy Ticket Serving — project design

**Status:** approved direction, 2026-11-29. P0 is the first independently executable plan.

## Intent

Build an open-source Egyptian Arabic e-commerce ticket-triage serving playground. One task routes a message to a support team; another assigns urgency using a versioned written policy. The project teaches autoregressive decoding, KV caching, static/continuous batching, quantization, LoRA, and Multi-LoRA through correctness tests and reproducible measurements.

The portfolio audience should be able to inspect both the Arabic evaluation and the serving mechanisms. It is not a general chatbot, autonomous customer-support agent, or replacement for a production inference engine.

Concepts are attributed to DeepLearning.AI's **Efficiently Serving LLMs**, taught by Travis Addair with Predibase. The application, datasets, evaluation, and production exercises are project extensions, not course-provided results.

## Decisions

- Public name: **Egy Ticket Serving**; proposed GitHub repository `MenemAI/egy-ticket-serving`.
- Publish incrementally with an explicit P0–P8 evidence tracker. Incomplete or failed experiments remain visible and are never represented as successes.
- Start with `Qwen/Qwen2.5-0.5B-Instruct`, pinned by commit and tokenizer/template hashes. The candidate commit found during research is `7ae557604adf67be50417f59c2c2f167def9a775`; P0 must re-resolve and smoke-test it before freezing it.
- Local baseline: a clean Python 3.12 environment, CPU, FP32, Transformers, FastAPI, and a single model-owning worker. Do not reuse another project's environment.
- API requests are task-specific: `routing` or `urgency`. Base-model requests carry an explicit task; adapter/task mismatches are errors.
- Public hosting: Gradio/ZeroGPU first. A bounded, timestamped set of requests may share a scheduler only within one GPU invocation. Independent visitors do not share a persistent scheduler/cache.
- Static HTML recorded replay is the free fallback. A paid Docker/FastAPI Space requires separate approval. Jobs credits are not a Spaces subscription.
- Jobs planning ceiling: **$5 total** including pilots, failed runs, training, and evaluation. Every billable command requires separate approval; the ceiling is not authorization.
- The user is the Egyptian Arabic reviewer. Reports say single-reviewer. A second reviewer is optional later.
- Initial dataset strategy is hybrid: original synthetic examples plus licensed internet-derived examples only after source-specific permission/terms review. No real customer tickets, bypassed access controls, or unlicensed scraping.
- Review every training/validation example and every test surface form before claiming a fully reviewed dataset. Draft model/automatic labels are not reviewed truth.
- After test review, freeze test hashes and expose aggregate-only results during development. Do not tune from individual test failures; publish test artifacts only after final evaluation and separate approval.
- If $5 cannot cover both adapters and evaluation, stop with a documented pilot/negative result. P5/P6 remain incomplete/blocked rather than exceeding the cap.

## Goals and non-goals

### Goals

1. A written routing/urgency policy with examples, counterexamples, ambiguity, and human review.
2. A versioned, provenance-rich dataset with group-isolated splits and matched Egyptian Arabic, MSA, code-switched, and Arabizi test variants.
3. Correct full-context and KV-cached greedy generation, with streaming and timing.
4. Static and token-step continuous scheduling with explicit cache/mask/adapter row alignment, cancellation, and overload handling.
5. Measured FP32-versus-INT8 experiments, even if quantization is slower or unsupported.
6. Two validation-selected LoRA adapters with immutable artifacts and held-out evaluation against strong prompts.
7. Correct per-row base/routing/urgency selection in a mixed batch, plus a separate LoRA vectorization exercise.
8. Raw benchmark results, uncertainty, a usable RTL demo/replay, clean-install reproduction, and rollback exercises.

### Non-goals and anti-goals

- No claim that a small synthetic dataset establishes general Egyptian Arabic quality.
- No deployment of autonomous refunds, account actions, or safety-critical decisions.
- No fake live mode, fake review coverage, invented metrics, or hidden negative results.
- No claiming that Hugging Face's production continuous-batching feature is the project's educational scheduler.
- No claiming a speedup from a kernel microbenchmark or compressed weights alone.
- No public logging of prompts by default. UI requests synthetic tickets only and warns against personal/order/payment information.

## Policy contract (P0)

### Routing labels

- `BILLING`: charges, duplicate/unrecognized payments, incorrect amounts, payment status, refund/payment-credit status. The duplicate-charge example is BILLING even if it also mentions an order.
- `DELIVERY`: shipment status, late/missing delivery, tracking, shipping address, or delivery attempts.
- `RETURNS`: returning/exchanging an item, return pickup, wrong/damaged item when the desired remedy is return/exchange. A monetary refund alone does not override a clear return/exchange intent.
- `PRODUCT`: product specifications, availability, compatibility, usage, or non-safety product questions.
- `OTHER`: outside support scope or no supported dominant intent.

Conflicting actionable intents, insufficient information that changes the route, or unsupported situations receive `needs_review=true`; choose the most plausible route but do not invent facts. Safety hazards are PRODUCT with `needs_review=true`.

### Urgency labels

- `HIGH`: duplicate/unrecognized charge; confirmed payment taken but order not recorded; explicit immediate safety hazard. These require human review when the situation is ambiguous or a safety hazard is present.
- `NORMAL`: late delivery, wrong/damaged item, return/exchange request, or other service failure without a HIGH rule.
- `LOW`: informational questions, availability, ordinary tracking without a reported service failure, or praise/general feedback.

Anger, repeated letters, sarcasm, or capitalization alone never raises urgency. Negation reverses intent (`عايز ألغي` versus `مش عايز ألغي`). `لسه` describes an unresolved state; `خلاص` may indicate resolution and must be read in context. A quoted request is not automatically the customer's request.

### Canonical example

`الفلوس اتخصمت مرتين والـ order لسه مش ظاهر` -> routing `BILLING`, urgency `HIGH`, no automatic human review solely from this clear duplicate-charge statement. This is a policy convention, not an externally validated truth.

## Dataset design

The target is 400 train / 100 validation / 100 test **scenario groups**. A scenario group represents one customer situation; all its rewrites remain in one split. Every test scenario has four meaning-matched forms: Egyptian Arabic, MSA, Egyptian-English code-switching, and Arabizi. Report 100 independent scenarios / 400 forms distinctly.

Required metadata includes scenario/surface IDs, text, script, dialect, both task labels, review outcome/reason, provenance, generation method, reviewer identity/status, policy version, split, and content hashes. Include difficult constructions: مش/ما…ش, لسه/خلاص, sarcasm, misspellings, elongation, Arabic/Latin digits, brands, quoted requests, incomplete information, and opposing intent pairs.

### Hybrid ingestion and cleaning

1. Record candidate source URL, owner, retrieval date, source revision where available, license/terms, permitted transformations, and redistribution decision before collection.
2. Use original authored examples by default. Internet candidates require an approved source registry and a documented fetch method; never bypass logins, robots/access restrictions, or paywalls.
3. Drop or transform personal/order/payment identifiers using conservative PII rules. Preserve source text only when its license/privacy review permits it; otherwise retain derived synthetic scenarios with provenance.
4. Normalize only for duplicate comparison (Unicode, whitespace, optional elongation/digit handling); retain original text for language evaluation. Never silently normalize away negation or dialect cues.
5. Detect exact and near duplicates before splitting. Cluster variants into scenario groups and inspect cross-split similarities.
6. Automatic routing/urgency assignments are `draft` labels. The user's review changes them to `reviewed`; conflicts go to `needs_review`, not forced agreement.
7. Freeze data/split/policy manifests. External public benchmarks stay outside training. Disclose possible pretraining exposure for public sources.

## Architecture

```text
Local: RTL client/benchmark -> FastAPI SSE + validation/cancellation
     -> bounded queue -> static or token-step scheduler
     -> one model worker -> KV cache + per-row adapter registry
     -> token/terminal events + JSONL metrics

Training: reviewed versioned data -> immutable LoRA artifacts/cards
Evaluation: same base revision, tokenizer, prompts, and adapters as serving

ZeroGPU: one bounded @spaces.GPU invocation owns its complete scheduler/cache
         lifecycle; stream Python/CPU data; no cross-call mutable cache.
```

Proposed package boundaries:

- `src/egy_ticket_serving/contracts`: schemas, errors, manifests, dataset records.
- `src/egy_ticket_serving/engine`: model loading, prompt rendering, decoding, caches, adapters.
- `src/egy_ticket_serving/scheduler`: admission, active state, completion, fairness, compaction.
- `src/egy_ticket_serving/server`: FastAPI/SSE, health/readiness, cancellation, replay.
- `src/egy_ticket_serving/observability`: timing, metrics, RSS samples.
- `training`, `evaluation`, `benchmarks`, `demo`, `configs`, `data`, `tests`, `docs`.

### Initial request contract

`POST /v1/triage:stream` accepts `{request_id?, text, task, adapter_id, max_output_tokens, policy_version}`. `task` is `routing` or `urgency`; `adapter_id` is `base`, `routing`, or `urgency`. Base requires an explicit task; adapters must match the task. Input is 1–500 trimmed characters, output budget 1–64 initially, with token/context/deadline/queue bounds in versioned configuration.

SSE events are `accepted`, `prefill_started`, `token`, `completed`, `cancelled`, `error`, with exactly one terminal event. A separate cancellation endpoint accepts the request ID. Unknown adapters are rejected before inference; no silent base fallback.

## Correctness and evaluation

### Serving

Pin one tested Torch/Python/Transformers/PEFT matrix and inspect the installed cache API. Current v5 examples are not interchangeable with v4 cache examples. Explicitly override Qwen's sampling defaults with greedy decoding and both EOS IDs.

Use full-context decoding as the oracle. Cached decoding feeds one new token after prefill, retains mask-aware logical positions and physical cache positions, and keeps mask/cache widths aligned. Left-padded batches compare each row to isolated decoding at every step. Use public cache row-selection operations for compaction and an explicitly tested bounded cache-merge abstraction for mid-wave prefill admission. If merging is unsupported, implement/document fixed-slot admission rather than silently relabeling full recomputation as cached continuous batching.

Test EOS on the first step, output limits, both EOS IDs, empty/invalid input, unequal prompts, cancellation before/after admission, disconnects, model exceptions, overload, row compaction, cache cleanup, and C entering after A finishes while B continues. Token equality is expected only within the locked environment; otherwise report finite-logit tolerances and tie-induced differences.

### Dataset and quality

Compare majority/keyword routing, TF-IDF, zero-shot prompting, and frozen few-shot prompting. Report routing macro-F1, urgency macro-F1, HIGH recall with denominator, JSON validity, review/abstention coverage and accuracy, per-variant scores, and counts of invalid/missing outputs. Compare models by scenario-level paired bootstrap, not by treating four variants as independent scenarios.

The first 30 cases are policy-acceptance examples, not the full benchmark. A 20-prompt smoke run checks loading/formatting only and cannot establish model improvement.

### Training

Initial LoRA: rank 8, alpha 16, dropout 0.05, `q_proj`/`v_proj`, `bias="none"`, standard LoRA, 256-token cap. Use separate routing/urgency adapters and completion-only loss with conversational prompt-completion records, `completion_only_loss=True`, and `packing=False`. Qwen2.5 lacks assistant-generation markers required by assistant-only loss. Unit-test masks including `<|im_end|>` and audit truncation.

Local tiny-fixture training must show adapter changes, unchanged frozen base tensors, and reload parity. Only then propose a T4 pilot. Refresh hardware rates, validate exact commands with `--dry-run`, set timeout, reserve budget for both adapters/evaluation, use a dedicated fine-grained Hub token, persist immutable artifacts, and inspect terminal logs. Failed-run costs count toward the $5 cap.

### Multi-LoRA and quantization

The registry binds adapter ID to base revision, Hub commit, checksum, rank/targets/task. Validate before startup and every forward call; lower PEFT layers can silently skip unknown adapter names. Use per-row `adapter_names` including `__base__`, never global per-request adapter switching or merged weights. Preserve mapping through cache operations. Require mixed-versus-isolated parity and zero wrong-adapter selections.

TorchAO INT8 is a gated experiment, not an assumption of optimized Windows/x86 kernels. Inventory quantized modules and runtime operators. Measure serialized weights, baseline/sampled RSS, conversion peak, and KV memory separately. Establish FP32 Multi-LoRA before INT8+LoRA, never merge quantized adapters in this path, and report negative results.

### Benchmarks

Use pre-tokenized fixtures, prompt lengths 32/128/256, output budgets 8/32/64, concurrency 1/2/4/8, bursts, and timestamped staggered arrivals. Separate real short-label requests from longer synthetic generation stress. Warm up, use isolated processes, alternate configuration order, and run five measured repetitions. Store arrivals, per-request timing, errors/cancellations, generated lengths, environment/config hashes, and competing load. Report p50/p95, sample counts, run variability, reliability, and cold start separately. ZeroGPU results are not interchangeable with local CPU results.

## Publication and release gates

- **P0:** repository/policy/review contracts/environment manifest/20-prompt smoke/frozen comparison rules.
- **P1/P2:** reviewed data and baselines; full-context/cached decoding parity and streaming.
- **P3/P4:** mixed-length batching and interleaving; measured quantization.
- **P5/P6:** approved bounded training and mixed-adapter correctness; can be honestly budget-blocked.
- **P7/P8:** deterministic benchmarks, RTL demo/replay, production/rollback exercises, case study/release.

GitHub is canonical code/history/issues; Hub dataset/model repos hold versioned artifacts; the Space is live/replay demonstration. Start external artifacts private, verify, then obtain explicit publication approval. Use MIT for original code, separate model/data attribution and license decisions, and no secrets/caches/private test material in Git.

## Relevant implementation skills

Use TDD and verification-before-completion; clean-code/test/docs guards after their respective artifacts. Use Hugging Face CLI/Spaces/TRL skills for deployment/training, dataset viewer for source inspection, frontend-design for RTL UI, dataviz for charts, and PR guidance for publication. Unrelated cloud skills are not required.
