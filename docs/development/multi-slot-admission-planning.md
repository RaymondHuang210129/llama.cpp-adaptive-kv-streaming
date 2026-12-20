# Multi-slot admission planning

This follow-up reduces CPU planning work when the phase arena cannot admit a proposed prefill cohort. It applies to the shared Qwen/Gemma scheduler; attention kernels, batching policy and execution placement remain unchanged.

## Why the same candidate was measured repeatedly

The selector tries larger cohorts first. With four pending requests and a two-source admission limit, it can test all six pairs before choosing one source. A failed pair used to construct fresh target/draft planning contexts and measure their graph catalogs again after every prefill microbatch. Speculative catalogs include future verification and auxiliary profiles, so one rejected pair can build many graphs.

In the deployed Gemma Q3_K_M/MTP3/Q8V4 configuration, the arena is 1016 MiB. Full two-source text prefill requires approximately 1063.50 MiB. Growing the current histories does not change that quote: planning reserves the configured full context, bounded cache and declared graph profiles. Repeating the same failed native shape cannot make it fit.

## Retained optimization

Remember only a measured `insufficient_budget` result for text prefill. The key contains arena capacity and the complete native row shape: row count, physical sequence ID and output flag for every row. Token values and current positions are graph inputs, rather than dimensions of these full-context reservations.

Source readiness and current cache generations are checked before every lookup. Successful quotes, execution plans, logical-cache objects and source identities are never retained. Execution activation keeps its existing admission and resource checks. Decode and vision admission do not use this cache.

Clear all rejections when any request launches or releases and when the model is destroyed. This conservatively invalidates sampler graphs and request-dependent configuration, including cached-prefix reuse. Model/KV format, context, microbatch limits and configured recurrent placement are fixed for the loaded server. Changes in row geometry, selected IDs, output masks or arena capacity miss the cache. Invalid or embedded batches cannot populate it. The cache holds at most 64 shapes in host memory and introduces no device allocation or configured-slot limit; eviction merely restores the original measurement path.

## Qualification

- [x] RED: the real cohort selector makes 96 synthetic capacity measurements for six rejected pairs over 16 rounds of growing histories; the regression expects six.
- [x] GREEN: six measurements, with the same selected sources as an uncached independent admission predicate.
- [x] Test changed row counts, physical IDs, output flags, arena budgets, unsupported input, request invalidation and bounded eviction.
- [x] Release and ASAN/UBSAN server-queue and selection suites pass.
- [x] Match the saved deployment on four 4K requests with 512 outputs each, short asymmetric tails and a new stochastic single-slot request. Require exact output IDs and all reported integer work counts.
- [x] Independently observe expensive checks dropping from 86 to six, with 80 cache hits, in a short DEBUG5 model run.
- [x] Match Gemma target-only/MTP3 and Qwen target-only/MTP3/DFlash7/DFlash7+K4V on four-request, asymmetric-tail and single-active controls. Include parallel temperature-1 Gemma MTP3 and Qwen MTP3/DFlash7+K4V controls.
- [x] Audit exact IDs, generation settings and all integer work for 30 matched model cases: 13,888 candidate output IDs, with no warmup or successful timing retry.

Evidence: [admission-cache qualification receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/multi-slot-admission-cache-20261218.json). This records package/source hashes, raw-stream fingerprints, test results and individual observations. The format is Q8V4 throughout; the projector is loaded, but these are text requests rather than a new vision qualification. Hosted Windows and a new full-context sweep were not run.

The first matched production-verbosity Gemma run uses Q3_K_M, MTP3, Q8V4, compact rollback, the vision projector loaded, a 256K combined context, four configured slots, a 1016 MiB arena, eight checkpoints and 512 outputs per request. Both runs use greedy sampling for the four-request case, with no warmup or timing retry. Only the server implementation library differs; the model, CUDA and other packaged libraries are byte-identical.

| Four 4K requests | Parent | Candidate |
| --- | ---: | ---: |
| Complete request cohort | 89.16 s | 54.00 s |
| Mean reported prompt time | 71.03 s | 36.97 s |
| Maximum selected decode sources | 2 | 2 |
| Compared output IDs | 2048 | All exact |

This is a reduction in admission/prefill overhead: 39.4% less complete-cohort time and 47.9% less mean prompt time in this observation. It is not a new attention-kernel throughput score or a full-context performance sweep. Actual prefill computation, successful activation and distinct graph shapes still incur their normal costs.

The parallel temperature-1 Gemma control uses four 2K requests with 512 outputs each, top-k 64, top-p 0.95 and seed 1234. Complete-cohort time falls from 50.48 to 33.62 seconds, with exact IDs, settings and integer work. The primary single-active Gemma observation is effectively unchanged at 7.109 versus 7.101 seconds. Qwen's greedy control cases stay within approximately 1.3% of the parent; their feasible prefill cohorts do not have the repeated rejections responsible for Gemma's larger gain.

## Qwen slot-selection timing

A separate DEBUG5 diagnostic uses Qwen3.8-27B IQ4_XS, four 1K requests, 64 outputs per request, a 2292 MiB arena, Q8V4, compact rollback, the projector loaded and eight checkpoints. Cumulative prefill-selection time includes the first search and changed-shape quotes, measured between queue-yield boundaries before the first decode bind.

| Mode | Parent | Candidate |
| --- | ---: | ---: |
| Target only | 211.3 ms | 203.4 ms |
| MTP3 | 675.3 ms | 673.5 ms |
| DFlash7 | 1437.6 ms | 1462.5 ms |
| DFlash7+K4V | 1412.3 ms | 1443.0 ms |

All four sources fit batched prefill immediately. Every mode records zero capacity rejections and zero cache hits, so these observations demonstrate no cache-driven selection gain for this Qwen configuration. Repeated-round medians are already approximately 0.01-0.11 ms; initial and changed-shape graph measurement accounts for most selection time and is still performed. Treat the small timing differences as individual diagnostic observations, rather than a measured kernel speedup or regression.

Evidence: [Qwen selection timing](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/qwen-selection-timing-20261218.json). All 12 matched full/tail/single-active cases pass exact IDs, generation settings and integer work, comparing 1792 candidate output IDs. The original production-verbosity controls and these DEBUG5 timings are separate observations; no warmup or successful timing retry was used.

## Retaining prefill cohorts

The next optimization removes repeated activation of different prefill owners. Prefill retains a feasible cohort through bulk work instead of reapplying the shortest-history preference after every microbatch. Arrival checks still run at safe microbatch boundaries; an expanded cohort must preserve its existing members and pass resource admission. Completed, cancelled or infeasible owners fall back to ordinary selection. Decode selection is unchanged, and every admitted unfinished prefill must complete before the phase can enter decode.

A conservative window of two microbatches before the earliest pending text-span completion returns work to the existing tail planner. This also covers unequal prompt lengths and native checkpoint splits. Early variants that seeded another request with a tiny prefix changed the quantized model's native batching and failed exact-output checks; those variants were rejected. The retained bulk/tail policy passes the matched trajectories without changing attention or sampling kernels.

Planning uses the complete available text span, rather than a length capped to one batch. Media-chunk metadata locates its end without rescanning the remaining prompt. A separate checkpoint correction prepares a parked cohort before querying native position bounds and exporting its prefix. Previously those checks could see the empty metadata context and skip otherwise eligible sibling checkpoints. Existing active frames are reused. The cancellation qualifier excludes a request cancelled before its tail from checkpoint-coverage requirements while retaining checks for all completed siblings.

The final matched Gemma observations use Q3_K_M, Q8V4, compact rollback, MTP3 where selected, vision loaded, four request slots, a 256K combined budget, a 1016 MiB arena and eight checkpoints. Both paths select at most two decode sources in this configuration. Each row compares the same workload and output quota, with greedy sampling, no warmup and no successful timing retry:

| Four 4K requests | Outputs per request | Parent cohort time | Retained cohort time | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Target only | 64 | 41.15 s | 25.62 s | 37.7% |
| MTP3 | 512 | 53.44 s | 36.29 s | 32.1% |

Both observations reduce prefill bindings from 67 to 15. These are complete-cohort latency measurements; the decode arithmetic is unchanged. Matched Qwen target-only/MTP3/DFlash7/DFlash7+K4V controls remain within 3% of their parent observations. Single-active controls remain within 1%. All 21 matched model cases preserve exact output IDs, generation settings and reported integer work, including a seeded temperature-1 Gemma MTP3 cohort: 11,200 compared candidate output IDs.

- [x] Reproduce owner rotation, lost active members on expansion, tail-batch changes and unequal-length tail changes as failing tests before their fixes.
- [x] Pass 44 selection tests with 147,388 assertions, the server-queue suite and exported-API checks in Release and ASAN/UBSAN.
- [x] Match both models and all supported draft modes on full-cohort, asymmetric-tail and single-active controls.
- [x] Reproduce missing sibling checkpoints with the real low-arena Gemma configuration, then pass four-request late admission and checkpoint coverage for Gemma and Qwen.
- [x] Exercise vision before text, finite probabilities, DFlash7+K4V prefill cancellation, completed-sibling checkpoint coverage and a fresh retry.
- [x] Verify every main request's prefill-completion setup precedes the first main decode binding; the request-group unit test also covers arrivals extending the prefill barrier.
- [x] Preserve the original production configuration and restore its deployed commit after isolated qualification.

Evidence: [prefill-cohort qualification](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/prefill-cohort-retention-20261219.json). The executed scope is Linux/CUDA on the RTX 5070 Ti with Q8V4 and finite model controls, rather than a new full-context sweep or Windows qualification. Rejected prototypes and unmatched native debug probes remain separate from the accepted final-binary measurements.
