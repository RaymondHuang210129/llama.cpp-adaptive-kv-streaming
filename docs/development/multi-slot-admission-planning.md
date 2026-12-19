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

Evidence: [admission-cache qualification receipt](../../benchmarks/blackwell-grouped-decode/multi-slot-admission-cache-20261218.json). This records package/source hashes, raw-stream fingerprints, test results and individual observations. The format is Q8V4 throughout; the projector is loaded, but these are text requests rather than a new vision qualification. Hosted Windows and a new full-context sweep were not run.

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

Evidence: [Qwen selection timing](../../benchmarks/blackwell-grouped-decode/qwen-selection-timing-20261218.json). All 12 matched full/tail/single-active cases pass exact IDs, generation settings and integer work, comparing 1792 candidate output IDs. The original production-verbosity controls and these DEBUG5 timings are separate observations; no warmup or successful timing retry was used.
