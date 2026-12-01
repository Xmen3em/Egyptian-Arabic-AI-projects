# Project evidence tracker

**Last updated:** 2026-12-01. Every item requires its output link and verification command/result before it can be Verified. Status values are Planned, In progress, Needs evidence, Verified, and Blocked. Initial data review is single-reviewer; reviewer acceptance is not inferred from schema validation.

## P0 — Scope and reproducibility

| Item | Status | Output and verification | Owner / completion |
|---|---|---|---|
| P0-01 Support policy and initial 30 cases | Verified — 30 / 30 cases reviewed | [Policy](support-policy.md), [cases](../data/policy_cases.json). `python -m evaluation.validate_policy data/policy_cases.json` → `cases=30 reviewed=30 draft=0 rejected=0`. Single reviewer: `initial_user`; six batches approved unchanged on 2026-11-30. No inter-reviewer agreement or model-quality claim. | User / 2026-11-30 |
| P0-02 Pin model/environment and smoke | Needs evidence — task adequacy not established | [Manifest](../configs/model-manifest.json), [environment](../artifacts/public/environment.json), [smoke](smoke-results.md). Actual run: **17 / 20 valid JSON under the original parser**, **0 / 20 valid under review-reason-v1 revalidation**, canonical example misclassified; no quality claim. | Project / 2026-11-30 |
| P0-03 API/runtime boundary | Verified — initial design contract | [Design](superpowers/specs/2026-11-29-egy-ticket-serving-design.md), [runtime](../configs/runtime-v1.yaml). API implementation belongs to P2. | Project / 2026-11-30 |
| P0-04 Repository skeleton and attribution | Verified | [README](../README.md), [NOTICE](../NOTICE.md), [locks](../requirements-dev.lock). Tests `50 passed` after this guard pass; an earlier fresh locked environment passed `46 tests` before the new guard regressions. | Project / 2026-11-30 |
| P0-05 Freeze comparison rules | Verified | [Contract](evaluation-contract.md), [configuration](../configs/evaluation-v1.yaml), [workloads](../configs/workloads-v1.yaml). `python -m evaluation.validate_contract configs/evaluation-v1.yaml`. | Project / 2026-11-30 |

## P1 — Egyptian Arabic dataset and evaluation

| Item | Status | Output / next evidence |
|---|---|---|
| P1-01 Scenario groups | Verified — 40-record increment | [Development source](../data/development-v1.draft.json), [manifest](../artifacts/public/development-manifest-v1.json): 20 train / 20 validation / 0 test original scenarios; one initial surface each. Long-term target remains 400/100/100 groups. |
| P1-02 Matched language variants | Planned | Four forms per test scenario; count independent scenarios separately from surface forms. Development increment has one surface per scenario. |
| P1-03 Difficult constructions | In progress | 40 scenarios cover policy labels/review reasons and four scripts; matched test variants and full construction coverage remain pending. |
| P1-04 Labels/language review | Verified — 40 development records | All 40 active development records explicitly approved by `initial_user` on 2026-11-30. Single reviewer; no test records reviewed or created. |
| P1-05 Provenance/leakage | Verified — current increment | [Dataset contracts](../src/egy_ticket_serving/contracts/dataset.py), [manifest](../artifacts/public/development-manifest-v1.json), empty [source registry](../configs/sources-v1.yaml); exact/normalized duplicate and split gates pass. No Internet data or near-duplicate candidates in active increment. |
| P1-06 Quality baselines | Verified — small reviewed validation increment | [Results](baseline-results.md): deterministic and two frozen prompt candidates on 20 reviewed validation scenarios. Few-shot valid 4/20 routing, 17/20 urgency; HIGH recall 0/4; zero-shot valid 0/20 each. Keyword routing macro-F1 0.8592 / urgency 0.8876 but limited fixture/policy vocabulary. Not frozen-test or generalized quality evidence. |

## P2 — Autoregressive generation and KV cache

| Item | Status | Output / next evidence |
|---|---|---|
| P2-01 Full-context greedy decoding | Verified — local pinned-model comparison | [Generation results](generation-results.md): explicit mask-aware positions and `use_cache=False`; 6/6 exact matches with cached and `generate` on original development cases, including EOS and left-padding cases. Not a general quality result. |
| P2-02 Prefill/cached decode | Verified — single request | [Parity artifact](../artifacts/public/generation-parity-v4.json): one prompt prefill, one-token forwards with installed `DynamicCache`, both EOS IDs and real left-padding evidence. No multi-request cache or merging. |
| P2-03 Correctness | Verified — bounded development scope | [Generation results](generation-results.md), tests for cap, EOS, masks, model failures, token/logit tolerance, padded/isolated parity, and strict gate failures. Maximum observed logit difference `0.00006198883056640625`, within `atol=rtol=0.0001`. Six cases only. |
| P2-04 Timing | Verified — repeated local single-request experiment | [Generation results](generation-results.md) preserves six-case one-run observations. [Cache mechanics](cache-mechanics.md) records five alternating correctness-checked pairs at exact 20/200 synthetic tensor lengths: median full/cached ratios **1.386x** and **3.246x** on pinned FP32 CPU. Shape tracing is included; no task-quality, throughput, or production-performance claim. Superseded invalid timing artifact preserved. |
| P2-05 Bounded SSE and cancellation | Verified — local single-worker | [Real SSE smoke](../artifacts/public/streaming-real-smoke-v1.json), [runner](../evaluation/check_streaming.py), [API tests](../tests/test_api.py), [disconnect tests](../tests/test_api_streaming.py). Bounded pending queue, one active request, duplicate-ID rejection, cancellation before/during forwards, disconnect and model-error cleanup. Real eight-token stream ends `completed(valid_json=false)` with exact text/sequence validation. No deadline, static/continuous batching, or hosted endpoint. |

## P3 — Static and continuous batching

| Item | Status | Output / next evidence |
|---|---|---|
| P3-01 Static batches | Planned | Left-padding and isolated-vs-batched parity. |
| P3-02 Token-step scheduling | Planned | Pending/active/completed state and row alignment. |
| P3-03 Explicit cache merge | Planned | Prefill joining decode, valid lengths, compaction, accounting. |
| P3-04 Overload/cancellation | Planned | Queue/active/context limits, disconnects, errors, cleanup. |
| P3-05 Interleaving/fairness | Planned | C joins after A finishes while B continues. |

## P4 — Quantization experiment

| Item | Status | Output / next evidence |
|---|---|---|
| P4-01 Supported backend | Planned | Verify Torch/TorchAO actual Windows/x86 operators before choosing a configuration. |
| P4-02 Memory measurement | Planned | Serialized weights, process/RSS peaks, conversion peak, KV memory separately. |
| P4-03 Quality/performance | Planned | Same revision/CPU FP32/INT8 comparison; negative results preserved. |
| P4-04 INT8 + adapters | Blocked — depends on FP32 Multi-LoRA | Backend and isolated/mixed parity evidence required. |

## P5 — Two trained LoRA adapters

| Item | Status | Output / next evidence |
|---|---|---|
| P5-01 Bounded training config | Planned | Rank 8, alpha 16, dropout .05, q/v projections, 256-token cap; validation only. |
| P5-02 Tiny local training verification | Planned | Overfit fixture, frozen-base check, reload parity. |
| P5-03 Credit-funded job review | Planned | Exact command/rate/revisions/timeout/destination/cost approval before any billable Job. |
| P5-04 Train adapters | Planned | Pilot first; preserve actual usage and failed costs within $5 total. |
| P5-05 Strong-prompt comparison | Planned | Held-out paired scenario bootstrap and per-script error analysis. |
| P5-06 Model cards | Planned | Reproducibility, source, limitations, config, and upstream attribution. |

## P6 — Multi-LoRA serving and correctness

| Item | Status | Output / next evidence |
|---|---|---|
| P6-01 Adapter registry | Planned | Immutable IDs/checksums/base compatibility validation. |
| P6-02 Per-row adapters | Planned | Validate PEFT mixed-adapter cached inference on the pinned version. |
| P6-03 Vectorization exercise | Planned | Separate per-row LoRA vs gathered batched-matrix evidence. |
| P6-04 Concurrency isolation | Planned | Repeated base/routing/urgency interleavings; zero wrong-adapter selections. |
| P6-05 Mixed-batch traces | Planned | IDs/adapters/active sizes/queue/forward counts and backend behavior. |

## P7 — Reproducible benchmark and demo

| Item | Status | Output / next evidence |
|---|---|---|
| P7-01 Deterministic workloads | In progress — frozen contract only | [Workloads](../configs/workloads-v1.yaml) defines grids; runner/results pending. |
| P7-02 Task/stress workloads | In progress — frozen contract only | Distinct workload definitions; no measured results yet. |
| P7-03 Repeated experiments | Planned | Five repetitions, alternating order, isolated processes. |
| P7-04 Raw records/uncertainty | Planned | Raw JSONL, p50/p95, variability, counts, reliability. |
| P7-05 RTL demo | Planned | Gradio/ZeroGPU compatibility test, labeled replay fallback. |
| P7-06 Verification/reproduction | Planned | Full tests, clean install, independent benchmark reproduction. |

## P8 — Portfolio release and production exercise

| Item | Status | Output / next evidence |
|---|---|---|
| P8-01 Case study | Planned | Problem, architecture, six-lesson mapping, measured results, errors, limitations, course credit. |
| P8-02 Release package | Planned | Docs/cards/locks/runner/results/troubleshooting/recording/artifact inventory. |
| P8-03 Hosting mode | Planned | ZeroGPU-first; static replay fallback; paid Docker only after approval. |
| P8-04 Production behavior | Planned | Health/readiness, bounded queues, errors, overload, restart, rollback. |
| P8-05 Optional vLLM | Planned | Only on separately approved compatible Linux/GPU resources. |
| P8-06 Release/rollback rehearsal | Planned | Validation gates, synthetic shadow traffic, restoring known versions. |

## Verification record

- Pre-P3 Step 4 (2026-12-01): complete CPU baseline command `.venv/Scripts/python -m evaluation.run_benchmark --config configs/workloads-v1.yaml --runtime-config configs/runtime-v1.yaml --prompt-config configs/prompts-v1.yaml --output artifacts/public/benchmark-raw-v1.jsonl --aggregate-output artifacts/public/benchmark-aggregate-v1.json` → exit 0, `completed benchmark: 810 raw rows including warmups; 36 configurations` (`.superpowers/sdd/2026-12-01-pre-p3-hardening/benchmark-launch-v4.log`). Each cell used a fresh model-owning child, one warmup and five measured repetitions; 675 measured requests, 135 warmups, no recorded request errors, 810 unique request IDs. Counts by offered concurrency are 45/90/180/360 at 1/2/4/8. Actual rendered prompts are at most 447 tokens. The earlier memory-pressure stop was preserved; the owner then explicitly requested `continue`, and the complete retry succeeded. See [benchmark results](benchmark-results.md) for measurements and the between-cell alternation ruling. No speedup or P3 improvement is claimed.
- Raw/aggregate independent checks: all 36 cells have exactly `concurrency * 6` rows, including five distinct measured repetitions per cell; raw stop reasons are 450 EOS and 225 `max_new_tokens`; every measured request has a stop reason, token count, positive offered-load elapsed, and null error. The aggregate configurations recompute exactly from raw rows. Identity matches `configs/model-manifest.json`, model revision `7ae557604adf67be50417f59c2c2f167def9a775`, parser `review-reason-v2`, and includes config/runtime/prompt/parser/model-manifest/model-file/tokenizer hashes, cell order, eager attention, and one Torch thread. New artifacts only: `benchmark-raw-v1.jsonl`, `benchmark-aggregate-v1.json`, and uncommitted per-cell working evidence under `.benchmark-work-v1/`.
- Step 4 cap audit: two focused tests initially failed on the overlooked Step 1 hardcoded 500-character limits in `TriageRequest` and `build_prompt_messages`; the schema/prompt helper now defer to the worker's configured bound before tokenization. Focused `.venv/Scripts/python -m pytest tests/test_runtime_config.py tests/test_benchmark.py tests/test_prompt_baselines.py tests/test_api.py -q` → **38 passed in 14.33s** before the guard pass. `test-guard`: corrected an overclaiming child-test name, retained independent output-budget rejection, and uses a real input object; no mock call assertions or fixture-driven production behavior. `clean-code-guard`: 4 fixed — removed duplicate prompt cap check, moved `math` import, removed unreachable prompt return, and routed benchmark input-limit checking through runtime; no other production findings. Prompt text, prompts selected during the benchmark, model identity, and the actual measurement-only output override are unchanged; the completed raw evidence was not regenerated or rewritten. The active production output cap remains the Step-2 value 24; the original Step-1 plan's 64 is superseded, as the Step-2 design explicitly requires.
- Validators after Step 4: `.venv/Scripts/python -m evaluation.validate_policy data/policy_cases.json` → `cases=30 reviewed=30 draft=0 rejected=0`; `.venv/Scripts/python -m evaluation.validate_dataset data/development-v1.draft.json --manifest artifacts/public/development-manifest-v1.json` → `reviewed=40 draft=0 rejected=0`, `train=20 validation=20 test=0`, `surface_forms=40 scenarios=40`; `.venv/Scripts/python -m evaluation.validate_contract configs/evaluation-v1.yaml` → `evaluation_contract=1.0.0 seed=42 test_reporting=aggregate_only`. Combined exit 0.
- Step 4 first full gate after the cap repair: `.venv/Scripts/python -m pytest -q` → **1 failed, 198 passed in 66.59s**. Failure was a new test fixture whose 15-character ticket exceeded its own 10-character limit before exercising output-budget rejection; production code did not fail. Focused reproduction failed with the same actual error. Fixture now uses the default 500-character runtime and a four-token limit, isolating the requested 65-token budget rejection. Final `.venv/Scripts/python -m pytest -q` → **199 passed in 64.87s** (exit 0). All three validators were rerun after the fixture correction with the same green outputs above (exit 0). `docs-guard`: checked CLI flags, artifact/config paths, pinned manifest identity, measured totals and table values; no unverified results claimed. Protected files, historical artifacts, and lockfiles unchanged; no P3 batching or speedup claim.

- Pre-P3 Step 3: `.venv/Scripts/python -m pytest tests/test_timing.py tests/test_cached_generation.py tests/test_worker.py tests/test_generation_parity.py tests/test_api.py tests/test_environment.py -q` → **66 passed in 17.51s**. Serving `decode_cached` defaults `collect_logits=False`; parity explicitly collects logits. Prefill timing brackets only the prompt forward. Worker queue/prefill/TTFT/total request clocks and decode-relative trace clocks are documented separately in `generation-results.md`.
- Environment command: `.venv/Scripts/python -m evaluation.environment --output artifacts/public/environment-v1.json --runtime-config configs/runtime-v1.yaml --prompt-config configs/prompts-v1.yaml` → new snapshot, `attn_implementation=eager`, `torch_num_threads=1`, Torch 2.15.0, Transformers 5.24.1. Original environment untouched. Runtime, smoke, baselines, and parity apply these settings.
- Real parity: `.venv/Scripts/python -m evaluation.check_generation_parity --config configs/generation-parity-v1.yaml --output artifacts/public/generation-parity-v5.json` → **cases=6 parity=6**, all errors null, EOS and left-padding checks passed. New `generation-parity-v5.json`; v4 remains historical. Full gate: `.venv/Scripts/python -m pytest -q` → **189 passed in 67.38s**; policy → `cases=30 reviewed=30 draft=0 rejected=0`; dataset → `reviewed=40`, `train=20 validation=20 test=0`; contract → `evaluation_contract=1.0.0 seed=42 test_reporting=aggregate_only`. Combined exit 0. New artifacts only: `environment-v1.json`, `generation-parity-v5.json`.
- Step 2 ledger note: its commit `c9bb710` was created after a full green gate; an immediately following `task-done` command raced with uncommitted Step 3 edits and failed on newly introduced fields, so it was not used as Step 2 verification. The actual Step 2 gate was the completed 185-test and validator run above.

- Pre-P3 Step 2 in progress: prompt hashes recomputed from packaged strings (`routing=ae6db714...b328bb`, `urgency=3879e1c8...abbcaa`); canonical output enumeration contains 25 routing and 15 urgency consistent candidates. Pinned-tokenizer maximum is **19 tokens**, runtime cap is **24**, with constrained decoding enabled. New prompt-length measurement after wording change: **424/455** routing/urgency tokens for the 500-character few-shot fixture; representative `dev_train_001`: **381/412**.
- Real constrained smoke command: `.venv/Scripts/python -m evaluation.smoke --config configs/smoke-v1.yaml --output artifacts/public/smoke-v2.jsonl --constrained` → **smoke_cases=20 valid_json=20 failed=0**, new `artifacts/public/smoke-v2.jsonl`. Historical smoke not changed.
- Real constrained SSE command: `.venv/Scripts/python -m evaluation.check_streaming --output artifacts/public/streaming-real-smoke-v2.json` → 11 events, `completed`, `valid_json=False` at the intentionally retained 8-token cap, with prompt/parser/policy metadata. This is not used as the final full-JSON stream proof; Step 6 will use an adequate cap.
- Real constrained comparison command: `.venv/Scripts/python -m evaluation.run_prompt_baselines --data data/development-v1.draft.json --config configs/prompts-v1.yaml --output artifacts/public/prompt-validation-v2.json --predictions artifacts/public/prompt-validation-v2.jsonl --constrained` → `candidates=2 reviewed_validation=20 model=7ae557604adf67be50417f59c2c2f167def9a775`, 80 records. Independent strict parse check → **valid_json 80 of 80**, each candidate/task **20/20**, zero errors, all constrained. Preserved v1 is **21/80** (zero-shot 0/40; few-shot 21/40); new evidence is separate. Quality limitations remain: few-shot HIGH recall 0/4; routing macro-F1 0.4468, urgency 0.2444.
- Step 2 focused tests `.venv/Scripts/python -m pytest tests/test_constraints.py tests/test_cached_generation.py tests/test_prompt_baselines.py tests/test_api.py tests/test_worker.py tests/test_runtime_config.py -q` → **61 passed in 82.79s**. Full `.venv/Scripts/python -m pytest -q` → **185 passed in 90.33s** (concurrent with real comparison; timing is not a benchmark). A subsequent strengthened longest-path test initially failed because it walked the shortest candidate; corrected to follow an actual longest candidate. Final `.venv/Scripts/python -m pytest tests/test_constraints.py -q` → **5 passed in 43.59s**; full `.venv/Scripts/python -m pytest -q` → **185 passed in 64.56s**. Validators: policy `cases=30 reviewed=30 draft=0 rejected=0`; dataset `reviewed=40`, `train=20 validation=20 test=0`; contract `evaluation_contract=1.0.0 seed=42 test_reporting=aggregate_only`. Combined gate exit 0. No existing public artifact or lockfile changed.

- Pre-P3 Step 1 (2026-12-01): `configs/runtime-v1.yaml` now exclusively configures 500 input characters, 768 rendered prompt tokens, and 64 output tokens; request schema and `DecodeConfig` no longer hardcode `le=64`. Packaged prompts/parsers/few-shot construction and model preflight replace serving imports from `evaluation`. Zero-shot is the current selected candidate; few-shot uses exactly reviewed train `dev_train_001..004`. `/v1/versions` and completed events expose the requested identity fields. Pinned-tokenizer measurement with a synthetic 500-character ticket: few-shot **394 routing / 425 urgency tokens**, zero-shot **194 / 224**; representative `dev_train_001` few-shot **351 / 382**. Command: `.venv/Scripts/python -c "from transformers import AutoTokenizer; from egy_ticket_serving.runtime import measure_prompt_lengths; from egy_ticket_serving.server.app import MODEL_ID,MODEL_REVISION; from pathlib import Path; import json; t=AutoTokenizer.from_pretrained(MODEL_ID,revision=MODEL_REVISION,local_files_only=True,trust_remote_code=False); print(json.dumps(measure_prompt_lengths(t,Path('data/development-v1.draft.json')),indent=2))"` → exit 0, counts above. The 768 cap is not a claim that every prompt has a fixed length.
- Step 1 initial verification: baseline `.venv/Scripts/python -m pytest -q` → **173 passed in 27.46s**. After implementation, validators: `.venv/Scripts/python -m evaluation.validate_policy data/policy_cases.json` → `cases=30 reviewed=30 draft=0 rejected=0`; `.venv/Scripts/python -m evaluation.validate_dataset data/development-v1.draft.json --manifest artifacts/public/development-manifest-v1.json` → `reviewed=40 draft=0 rejected=0`, `train=20 validation=20 test=0`, `surface_forms=40 scenarios=40`; `.venv/Scripts/python -m evaluation.validate_contract configs/evaluation-v1.yaml` → `evaluation_contract=1.0.0 seed=42 test_reporting=aggregate_only`. An intermediate full suite failed one API test whose mock targeted evaluation-owned verification; the test now targets the packaged verification boundary and asserts the same model/revision checks. A second full run additionally found the inherited historical cache-experiment cap and two old cap assertions; those were corrected at their actual config/runtime boundaries. Final `.venv/Scripts/python -m pytest -q` → **180 passed in 25.57s** (exit 0); validators rerun afterward with the same passing outputs above. No public artifacts, lockfiles, model, labels, or reviewed dataset changed.


- Cache-exercise repair on 2026-12-01: full `.venv/Scripts/python -m pytest -q` → **172 passed in 20.34s** (previous completed run: 172 passed in 20.45s). Policy validator → `cases=30 reviewed=30 draft=0 rejected=0`; dataset validator → 40 reviewed records, 20 train / 20 validation / 0 test; evaluation-contract validator passed. The one-case parity, deliberate position mutation, and timing commands were rerun on the pinned model; all ten timing pairs matched tokens, stop reasons, and logits within tolerance. Documentation now uses the final measured ratios, **1.386x** at 20 tokens and **3.246x** at 200 tokens. No production decoder change, commit, publication, or P3 implementation.

- Cache-exercise verification: `.venv/Scripts/python -m pytest -q` → **167 passed in 20.19s**; policy/dataset/evaluation validators passed (30 reviewed policy cases; 40 reviewed development records, 20 train / 20 validation / 0 test); 11 Markdown files checked with zero missing local links. Local commit `c32fc46`; no merge, push, publication, or P3 work.

- Pre-P3 cache mechanics on `experiment/kv-cache-mechanics`: [one-case parity](../artifacts/public/cache-mechanics-parity-v1.json) matches full-context/cached/`generate` outputs and preserves per-path forward shapes; the deliberate [physical-position mutation](../artifacts/public/cache-position-mutation-v1.json) fails the position invariant and padded/isolated token parity. [Repeated timing](../artifacts/public/cache-timing-v1.json) has ten correct pairs, all eight-token/max-cap, maximum absolute logit difference `0.000030517578125`. Median ratios: **1.386x** at 20 tokens and **3.246x** at 200 tokens. See [commands and limits](cache-mechanics.md). Local experiment only; no P3 implementation or publication.
- P2 generation parity: `python -m evaluation.check_generation_parity --config configs/generation-parity-v1.yaml --output artifacts/public/generation-parity-v4.json` → six cases, six exact sequence/stop-reason matches, one real EOS stop, one padded/isolated match, no model errors; logit tolerance `atol=rtol=0.0001`. Actual `model.safetensors` hash verified. Independent one-run timings and RSS are in [generation results](generation-results.md).
- P2 real streaming: `python -m evaluation.check_streaming --output artifacts/public/streaming-real-smoke-v1.json` → HTTP health/readiness ready, 11 SSE events (accepted, prefill, eight tokens, one completed), `valid_json=false` at the eight-token cap. Strict token-sequence and raw-text validation passed. Original synthetic development input; no test prompt or network listener.
- P2 final suite on local `main` after fast-forward merge of `p2/generation-streaming`: `.venv/Scripts/python -m pytest -q` → **153 passed in 19.11s**. Merge commit: `95f00a9`; the merged feature branch was deleted locally. No push or publication. Policy validator → `cases=30 reviewed=30 draft=0 rejected=0`; dataset validator → `reviewed=40`, `train=20 validation=20 test=0`; contract validator → `evaluation_contract=1.0.0 seed=42 test_reporting=aggregate_only`. Local TestClient real-model health/readiness checks returned HTTP 200; no network listener was started. API/worker/disconnect tests exercise bounded admission, duplicate IDs, explicit cancellation before/during forwards, late cancellation, invalid JSON completion, model failure, worker-loop failure, reader cleanup, and shutdown. Historical P0/P1 artifacts were not regenerated.
- Guard-pass suite after documentation/error-report fixes: `.venv/Scripts/python -m pytest -q` → **155 passed in 23.14s**. Real SSE smoke rerun: 11 events, `completed`, `valid_json=False`, strict validation passed. Validators passed again; no model/data regeneration or publication occurred.

- Repository tests before final contract: `31 passed`.
- Policy validator after six approved batches: `cases=30 reviewed=30 draft=0 rejected=0`. Single reviewer: `initial_user`; all batches approved unchanged on 2026-11-30. This verifies policy acceptance only, not model task adequacy or a training/test dataset.
- Dataset fixture validator: `surface_forms=3 scenarios=2`; the leaky fixture is deliberately rejected in tests.
- Model smoke: 20 preserved records; initial parser accepted 17, later `review-reason-v1` revalidation accepts 0. Original JSONL unchanged; no second generation run. Task adequacy not established; see `smoke-results.md` and `smoke-v1-revalidation.json`.
- Development suite after this guard pass: `50 passed in 5.15s`. Fresh-install evidence remains the earlier `46 passed in 5.06s`; it predates the four new regression tests.
- Development suite after the completed policy review: `51 passed in 3.77s`; policy validator `cases=30 reviewed=30 draft=0 rejected=0`.
- P1 reviewed increment: 40 original scenarios, 20 train / 20 validation / 0 test, all explicitly reviewed by `initial_user`; manifest/source/split hashes verified. Deterministic baselines: 180 raw predictions; fixed prompt comparison: 80 raw records. Few-shot routing valid 4/20, urgency valid 17/20, HIGH recall 0/4; zero-shot valid 0/20 both tasks. Full results and limitations in `baseline-results.md`.
- Fresh `.venv-p0-clean` installation from both hash locks, local `--no-deps -e .`, full suite: `46 passed in 5.06s`; all validators passed. Earlier lock attempt failed on omitted setuptools; fixed by explicitly including it with `--allow-unsafe`.
- Contract validator: `evaluation_contract=1.0.0 seed=42 test_reporting=aggregate_only`.
- Guard fixes: strict SHA revision and restricted-license gates; exact scenario/content duplicate detection; complete frozen metric definitions; repaired duplicate/repetition regression tests; P7 contract-only status corrected. Original smoke artifacts unchanged.
- Documentation guard: 12 local Markdown documents checked, zero missing internal file links. No second model generation run.
