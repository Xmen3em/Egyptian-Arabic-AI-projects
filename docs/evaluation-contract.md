# Evaluation contract 1.0.0

**Frozen before held-out comparisons.** This contract distinguishes loading/formatting smoke tests, validation-based development, and aggregate-only frozen-test evaluation.

## Reproducibility

- Seed `42`; bootstrap seed `2026` with `10,000` scenario-level resamples.
- Greedy decoding with explicit EOS and pinned model/tokenizer/template/environment hashes.
- Scenario groups, not individual rewrites, are split and paired-comparison units. Four forms of one scenario do not become four independent test scenarios.
- Validation alone tunes prompts, adapters, checkpoints, and model-size decisions. The later test manifest is private during development and test results expose only aggregate metrics/counts.
- The 20-prompt smoke fixture is not the test set and cannot establish macro-F1 or model improvement.

## Metrics

- **Routing macro-F1:** unweighted mean of per-route F1 across the five policy routes, with zero-denominator handling recorded. Report per-script counts with it.
- **Urgency macro-F1:** same definition over LOW, NORMAL, HIGH.
- **HIGH recall:** correctly predicted HIGH / all reviewed gold HIGH examples, with numerator and denominator printed.
- **JSON validity:** exact task-schema-valid responses / all evaluated surface forms. Extra keys and unknown labels are invalid.
- **Human review:** predicted-review coverage is `predicted_needs_review / all forms`. Gold-review recall is `correctly predicted review / reviewed gold needs_review=true`; gold-review precision is `correctly predicted review / predicted needs_review=true`. Conditional task accuracy is `correct task labels on reviewed gold needs_review=false / reviewed gold needs_review=false`. These are separate metrics rather than treating review as an error-free escape.
- **Reliability:** errors, timeouts, cancellations, and missing/invalid outputs remain in the denominator. Do not drop them to improve scores.

Invalid task outputs do not contribute a correct label. Per-variant metrics are descriptive; confidence intervals pair and resample whole `scenario_id` groups.

## Benchmark workloads

Prompt lengths 32/128/256, output budgets 8/32/64, concurrency 1/2/4/8, burst and staggered timestamped arrivals. Warm up each configuration and perform five measured repetitions in isolated processes with alternating configuration order.

Real short-label task requests and a separate synthetic longer-generation stress workload must be distinguished. Record stop rules and actual output length for both. Keep cold starts separate and record competing load.

Store raw arrivals, per-request timings, errors/cancellations, generated lengths, config/environment hashes, p50/p95, sample counts, and run variability. GPU work, if later used, is synchronized for compute timing. No cross-hardware latency claim is allowed.

## Success criteria and negative results

Adapter quality requires paired scenario-level evidence against the best frozen validation-selected prompting baseline. Serving improvements require repeated matched-environment comparisons against the complete baseline. No absolute threshold is invented from the 20-prompt smoke run.

If adaptation fails or the $5 Job cap is insufficient, preserve the baseline and mark the affected phase blocked/incomplete. Quantization and vectorization negative results are reportable outcomes, not failures to hide.
