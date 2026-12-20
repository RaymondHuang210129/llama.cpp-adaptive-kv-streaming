# Gemma Blackwell C8 format extension

Status: complete at the recorded local scope on `feature/gemma4-grouped-decode`, based on completed G7 `1e57596c9`. Inference implementation `6ac7c884b` is followed by separate test, measurement and documentation commits. This is G8, following the [qualified G7 scope](gemma4-portable-page-qualification.md). K8V8/K4V4 mean Q8_0/Q8_0 and Q4_0/Q4_0 KV storage; model weight quantization is independent.

## Target

Extend the existing qualified Blackwell D512/GQA8 C8 producer/consumer span and page kernels from K8V4 to K8V8 and K4V4. Preserve 512 physical threads, 256 logical math threads, the 48/208 register split, paired publication/retirement barriers, native arithmetic/coordinates/reductions and canonical continuation layout. Reuse the current arena, resident/ring storage, metadata and prefetch lifecycle. No new KV bank, allocator, CLI flag or checkpoint format.

Both span and page dispatch must change together: page execution checks its physical geometry against the span-derived launch plan. Native C1/C2/C4 selection and older-architecture fallback remain unchanged. Admission stays gated by the qualified Linux Release/NVCC 13.0.88/120a profile and each actual FA storage pair. C8 is a query tile, not a slot count; the primary opportunity is multi-slot MTP3 verification.

Initial compile-only feasibility in `/home/raymond/LLM/gemma4-c8-formats-feasibility-20261220/` covered three formats, two layouts and span/page paths. All 12 variants had zero compiler spills, a 16-byte automatic frame and the same compiler-reported 16 KiB static staging. Both existing K8V4 page instruction encodings were unchanged. G8.1–G8.3 below separately qualify the production build, numerical execution and model throughput; compiler feasibility alone does not establish them.

## Stage checklist

### G8.0 - Freeze controls and record intended failures

- [x] Freeze the G7 application/source/library identities, existing feasibility records and accepted measurements without changing protected references.
- [x] Add device-free assertions to the existing factory fixture: every enabled format selects matching C8 span/page kernels with 512 physical threads only on the qualified build. Unsupported pairs, non-resumable operations, other GQA/groups and other targets retain native fallback.
- [x] Capture assertion RED against the actual unchanged G7 backend, not a missing-symbol/build failure.

Evidence: [factory RED](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-c8-factory-red-20261220.json). The actual G7 backend fails eight intended new assertions among 519, with zero exceptions/skips and all 349 earlier assertions passing. CUDA devices are hidden; production remains running. This closes the host factory regression stage, not GPU numerical qualification.

### G8.1 - Integrate typed C8 factories and preparation

- [x] Generalize the actual role span/page bodies over the existing quant loaders, preserving the old K8V4 entry points. Keep independent per-format compile gates.
- [x] Extend native runtime selection and page preparation together; prepare both C8 layouts before readiness publication. Keep format/dimension isolation, failed-member rollback and retry.
- [x] Pass targeted host factory gates, disabled-format/no-FA/unsupported-target source builds and compiler resource checks. Require zero spills for both new C8 layouts and preserve K8V4 instruction controls. The complete linked backend remains G8.1b.
- [x] Commit the completed implementation and evidence with a title-only message.

#### G8.1a - Typed factories and compiler gates

- [x] Turn the eight factory REDs into GREEN using the actual changed production objects and the same 519-assertion fixture, with devices hidden and frozen unchanged generic dependencies.
- [x] Pass all 519 assertions with no FA and with each storage pair disabled independently. Compile the real SM80 fallback factories: 18 portable page functions, no register redistribution, all instruction encodings identical to G7.
- [x] Record all 12 production C8 variants: zero compiler spills, 16-byte automatic frames, 128 entry registers, unchanged 48/208 role budgets and 16 KiB compiler-reported static staging. Preserve all 20 prior page and two K8V4 role-span instruction encodings.

Evidence: [factory/compiler GREEN](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-c8-factories-20261220.json) and [compiler resource rows](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-c8-resources-20261220.csv). Initial partial-link setup failures remain archived. This is source-object/build-gate qualification, not a complete-backend GPU or model pass.

#### G8.1b - Complete backend and atomic preparation

- [x] Finish the complete current backend, repeat the host gate through its actual shared library and preserve its source/library manifest.
- [x] Pass the eight-member preparation/retry/output-preservation tests for each format and C8 native-plan/page thread matching. Keep G7 small-query, invalid/unsupported and unavailable-build controls passing.
- [x] Commit the completed linked-backend qualification separately before scoring model throughput.

Evidence: [complete backend and preparation](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-c8-preparation-20261220.json). The actual shared backend passes all 519 factory assertions and 130 preparation assertions, including failure/retry of all eight members per format. Each format admits an exact 100136-byte C8 shared quota and rejects one byte less without changing output/scratch. Existing copy/init, G7 small-page and Qwen D256 tests pass; all seven new unavailable-device CTests skip explicitly. Full numerical/tool and weighted results remain separate stages.

### G8.2 - Qualify exact operator and reader behavior

- [x] Extend existing fixtures to require real C8 page execution for both new formats, including 8/12/16 queries, long/tail histories, ordinary/compact masks, both conversion policies, shared prefixes and resumed delivery.
- [x] Compare independent G7 native partial output, ordered fixups, checkpoints/state IDs and final bytes. No tolerance relaxation or forced smaller tiles.
- [x] Exercise preparation failures and each family member, output-preserving rejection, sparse/asymmetric reader lifecycle, capacity fallback and borrowed MTP views. Keep unavailable tests explicit skips.
- [x] Pass focused memcheck/racecheck/synccheck with actual page/span dispatch and intentional negative controls; pass adjacent CPU Release/ASAN/UBSAN and Qwen/G7 regressions.
- [x] Commit the completed qualification and evidence separately.

Evidence: [numerical/reader/tool matrix](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-c8-numerical-tools-20261220.json). All 72 operator profiles compare current native spans and direct pages with 216 preserved G7 reference files, including shared-prefix and compact masks. Both 45-profile reader matrices require real C8 pages without gathers. Six instrumented runs pass; an intentionally invalid used map produces 138 real C8 page memcheck errors and validates the filter. Racecheck's different success-summary text is interpreted explicitly; original zero-return/zero-hazard logs are preserved without rerunning. The resource-mode unavailable-device assertion regression is fixed with explicit skip handling; all seven new CTests skip without a device. Weighted correctness/performance remains G8.3.

#### G8.2a - Cover streamed prefill and uneven verification tails

- [x] Audit streamed prefill: its resumable native spans can select C8, so the format extension also affects large prefill query batches. Keep the reader's page admission decode-only.
- [x] Add independent frozen G7 comparisons at 256 queries with 257/8193/65537 KV rows, all formats, both conversion policies and ordinary/compact masks: 36 additional profiles.
- [x] Cover native C8 partial tiles at 5/6/7/9/10/11/13/14/15 queries under both masks/policies: 108 additional profiles. Require exact span/page partials, fixups, checkpoints and final output; do not change tile selection.
- [x] Pass focused wide-query memory/race/synchronization checks and final-source CPU Release/ASAN/UBSAN. Preserve original successful observations and commit the extension separately.

Evidence: [prefill-width and verification-tail qualification](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-c8-prefill-tails-20261220.json). Combined coverage is 216 operator profiles, 90 reader profiles and 648 frozen native files. Wide-query tools cover repeated output-tile handoffs; the earlier compact-mask tool subsets retain their own scope. No inference source changed after `6ac7c884b`.

### G8.3 - Measure weighted correctness and performance

- [x] Run matched G7/candidate Gemma MTP3 controls for both new KV formats with genuine two/three/four selected slots, symmetric and asymmetric histories and 512 outputs per slot. Use the Q3_K_S/projector-loaded common-arena profile when production Q3_K_M cannot admit the cohort.
- [x] Protect single-active and target-only behavior, existing K8V4 and all supported Qwen draft modes/formats. Require exact output IDs/settings/integer work and the existing 97% per-point floor.
- [x] Qualify real image/phase/cohort transitions at the recorded geometry. Refit relevant memory profiles with actual initialization/graphs and the existing once-applied 16 MiB reserve; keep capacity-limited profiles explicit.
- [x] Preserve failures and accepted scores. No warmups, reverse-order runs, successful timing retries or profiler/compiler co-tenants. Component diagnostics and model throughput remain separate.
- [x] Restore the exact original production container/image/configuration and CPU affinity after isolated GPU work. Commit completed evidence separately.

#### G8.3a - Match K8V8 MTP3 decode controls

- [x] Compare G7 and the frozen candidate at one 8K request, two 32K requests, three 21845-token requests, four 16K requests and asymmetric 32K+32K+64K histories. Keep Q3_K_S/projector/MTP3, configured slots 4, arena 2464 MiB, count 8 and all sampler/output settings identical.
- [x] Require exact output IDs, settings and integer draft/work counts. All five pairs pass with 6656 candidate IDs and every 97% floor; no warmups, reverse-order or successful timing retries.

Evidence: [K8V8 MTP3 controls](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-q8v8-mtp-performance-20261220.json) and [rates](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-q8v8-mtp-performance-20261220.csv). Aggregate decode rates change 29.56->98.53 tokens/s for two 32K histories, 35.51->97.03 for three 21845-token histories, 45.45->110.57 for four 16K histories and 21.47->47.60 for the asymmetric case. The single-active guard is 66.74->66.43 (-0.47%). These are fixed-window matched observations, not a universal speedup or a new context sweep. The other formats/modes and real-image checks remain open above.

#### G8.3b - Validate four-selection arena boundaries

- [x] Fit K8V8 and K4V4 MTP3 with Q3_K_S, matching projector loaded, four configured/selected slots, 256K budget and checkpoint limit 8. Use the same model-metadata image caps as the matched text controls.
- [x] Validate actual four-slot decode, reject the next 1 MiB at the physical boundary, and apply the established 16 MiB graph reserve exactly once. Both maxima are 2480 MiB and both validated launch arenas are 2464 MiB; every matched control uses that common budget.

Evidence: [C8 arena fits](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-c8-arena-fits-20261220.json). These are bounded text-runtime fits with 16 outputs each, not full 256K-history or image-capacity qualification. The distinct production Q3_K_M capacity limit retains its earlier scope; no additional reserve or deployment change is introduced.

#### G8.3c - Match K4V4 MTP3 decode controls

- [x] Complete the same five matched MTP3 profiles for K4V4, preserving weights, selected/configured counts, common arena, checkpoint limit, sampler and output budget.
- [x] Match all 6656 candidate IDs/settings/integer work and pass every 97% floor without warmups, reverse-order runs or successful timing retries.

Evidence: [K4V4 MTP3 controls](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-q4v4-mtp-performance-20261220.json) and [rates](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-q4v4-mtp-performance-20261220.csv). Two 32K histories rise 33.62->97.62 tokens/s, three 21845-token histories 34.50->112.94, four 16K histories 40.53->125.44, and asymmetric 32K+32K+64K histories 18.82->65.93. The single-active guard is 66.62->66.85 (+0.34%). Other guards and real-image execution remain separate.

#### G8.3d - Protect target-only and long single-active decode

- [x] Match four 16K requests and one 96K request for each new format with target-only Q3_K_S/projector-loaded execution, configured slots 4, common arena 2464 MiB and the same seeded 512-output protocol.
- [x] Pass exact outputs/settings/work and every 97% floor across all four pairs, comparing 5120 candidate IDs. No warmups, reverse order or successful timing retries.

Evidence: [target-only guards](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-target-guards-20261220.json) and [rates](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-target-guards-20261220.csv). Changes range from -0.22% to +1.09%; the K8V8 96K rate is 13.63->13.63 tokens/s and K4V4 is 24.88->24.83. This protects the recorded smaller-query decode paths; it is not a new complete parity grid.

#### G8.3e - Protect the existing K8V4 specialization

- [x] Compare the original K8V4 MTP3 path at one 8K request and three 21845-token histories using the same Q3_K_S/projector/common-arena protocol.
- [x] Preserve all 2048 IDs/settings/integer work and pass both 97% floors. Keep the independent prior-instruction identity controls alongside these model observations.

Evidence: [K8V4 guards](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-q8v4-guards-20261220.json) and [rates](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-q8v4-guards-20261220.csv). Single-active throughput changes 70.52->70.40 (-0.17%); three-slot aggregate throughput changes 101.19->101.43 (+0.24%). All 16 Gemma matched pairs are now complete at their stated scopes; Qwen and images remain open.

#### G8.3f - Protect Qwen across modes and formats

- [x] Complete all 12 Qwen IQ4_XS/projector-loaded format/mode guards: K8V4/K8V8/K4V4 with target-only, MTP3, DFlash7 and DFlash7/K4V, configured slots 4 and two 8K requests at a common 2292 MiB arena.
- [x] Match all 12288 candidate IDs/settings/integer work and pass every 97% floor with the same seeded 512-output protocol, compact rollback and no warmups/reverse order/successful timing retries.

Evidence: [Qwen regressions](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-qwen-guards-20261220.json) and [rates](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-qwen-guards-20261220.csv). This completes all 28 weighted pairs: 16 Gemma and 12 Qwen, with 32768 exact candidate IDs. The finite before/after scope is not a new full-context, rollback or image matrix; real-image checks remain separate.

#### G8.3g - Match real images and restore production

- [x] Compare Q8V8 and Q4V4 in both target-only and MTP3 with actual vision encoding and selected cohorts 1→3→2→1. Preserve configured slots 4, the common arena, checkpoint limit 8, greedy sampling and 512 outputs per request.
- [x] Match all 14336 candidate IDs, generation settings and integer work counters. Validate the 768×768/256-token encoder receipts, released vision grants and reused slot, without scoring image throughput or maximum capacity.
- [x] Restore the same original production container/image with a healthy API and its original CPU affinity 0–19. Leave the candidate undeployed and other production services running.

Evidence: [real-image comparisons and restoration](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-vision-formats-20261220.json). All four pairs pass. The original production image remains `server-gemma4-prefill-5d710bbaa`; the new inference implementation is still an isolated qualified candidate. Four-selection text-fit scope and the distinct production-weight capacity limit remain as recorded in G8.3b.

### G8.4 - Document the qualified result

- [x] Update architecture/format coverage, native fallback, measured gains and clean-clone commands. Distinguish compiler feasibility, real numerical execution and weighted throughput.
- [x] Record exact source/library/compiler identities and public tests. Preserve older-target, Windows, image-capacity and finite-session limits.
- [x] Check only completed items and commit final documentation with a title-only message. Push, PR updates and deployment are separate actions.

Evidence: [local G8 closure and source checks](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-closure-20261220.json). The [reproduction guide](gemma4-portable-page-qualification.md) includes public C8 tests, independent G7 native-byte capture, architecture coverage, exact measurement protocol and observed gains. All five changed inference sources still match `6ac7c884b`; the frozen candidate library identity is shared by the numerical, fit, weighted and image checks. The original production container is restored. G8 is complete at this scope without a push or new-image deployment.

## Acceptance and limits

Retain new fast paths only after exact native comparisons, real-dispatch checks, CUDA tools, resource admission and matched performance pass. Investigate every 97% floor failure. A successful native fallback is correctness evidence, not a new C8 acceleration pass.

K8V8 carries 4352 encoded K+V bytes per D512 token across four KV heads, versus 3328 for K8V4 and 2304 for K4V4. The shared decoded tile does not grow, but transport volume and whole-layer readiness still depend on format. This extension does not resolve the known Q3_K_M/projector/K8V8 MTP3 two-selection capacity limit by itself. Larger hardware and universal throughput claims remain outside local qualification.
