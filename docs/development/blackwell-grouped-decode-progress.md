# CUDA grouped page attention: qualification and results

Status: automatic capability-gated CUDA dispatch, with native fallback. The original SM120 implementation has independent arithmetic, reader, lifetime, CUDA sanitizer and matched-model gates. The architecture extension preserves that arithmetic and uses the native compiled architecture and resource limits. Hardware measurements cover the RTX 5070 Ti; compile checks and PTX execution for other generations are distinct from hardware qualification. The tested Qwen IQ4_XS + vision, DFlash7, Q8V4, compact rollback, three-slot configuration is deployed separately from any uncommitted architecture extension.

Gemma follow-up (2026-12-08): the [Gemma4 grouped decode plan](gemma4-grouped-decode-plan.md) records the isolated zero-spill D512 prototype and the audit of Qwen strategies to reuse. Its measured parallel gain is about 16% on the stated Q8V4/MTP3 controls. Gemma D512/GQA8 and D256/GQA2 direct-page execution remain planned; the Qwen results below do not qualify those paths.

## Reproducible baseline

Research starts from V3 commit `08be8d03b90f9102b0368b00322b94f97aa8e160` on an RTX 5070 Ti (70 SMs, SM120), driver 610.57.04 and CUDA 13.0.88. Independent native and candidate applications are frozen separately. The native source delta only fixes test range-loop warnings without changing runtime code or assertions.

The first fresh build had an empty `CMAKE_CUDA_FLAGS_RELEASE`. Its attention operator fixtures are useful fixed-build exactness evidence, but it failed the existing compiler/flags qualification for compact rollback. A model run therefore retained dense rollback and admitted only one slot at a time; the genuine-parallelism assertion rejected it. No speed from that run is scored. The clean replacement uses explicit `-O3 -DNDEBUG`; its generated `GGML_CUDA_GDN_EXACT_SM120` definition, actual backend capability, strict CUDA GDN replay test and native GQA6 controls all pass.

The correctly optimized native application is frozen before applying candidate changes. Copying changed sources while preserving their old timestamps initially allowed Ninja to reuse an old object, which the candidate link check rejected. Source preparation now refreshes timestamps and verifies content hashes; the changed `fattn.cu` and its dependent units are confirmed rebuilt. The final candidate and native applications have separate executable/library manifests. Unchanged CUDA objects come from the same dependency-tracked native build, not external object substitutions.

The four initial controls use the existing production application at `00d8afcba`. Its model/backend sources are identical to the research base; the server delta calls the public causal-attention setter instead of the same context method directly. These controls locate bottlenecks; final baseline/candidate pairs must use the matched fresh applications.

Configuration: Qwen IQ4_XS, vision projector loaded, DFlash7, Q8_0 K / Q4_0 V, compact recurrent rollback, 262144 combined context, 2314 MiB arena, fixed SWE A/B/C token banks and 512 generated tokens per request. Requests use temperature zero, a fixed seed and ignored EOS. No retry, extra warmup or reverse-order runs are added.

| Selected requests and history | Aggregate decode tok/s |
| --- | ---: |
| 2 x 8192 | 121.44 |
| 3 x 32768 | 61.77 |
| 32768 + 32768 + 65536 | 78.52 |
| 43691 + 43691 + 43690 | 49.81 |

Draft acceptance differs substantially between these workloads. Their absolute rates do not isolate the effect of context balance or the attention kernel. Every future before/after comparison must preserve output tokens and draft proposal/acceptance counts within its workload.

## What the GPU timeline establishes

The asymmetric 128K combined case contains 13,515 target C8/G8 Q8V4 attention launches. Every one has fewer CTAs than the device's 70 SMs:

| Attention grid | Calls | Cumulative kernel time |
| --- | ---: | ---: |
| 12 CTAs | 4175 | 2.673 s |
| 24 CTAs | 6380 | 4.386 s |
| 36 CTAs | 1315 | 1.463 s |
| 48 CTAs | 1312 | 1.437 s |
| Other grids, 4-40 CTAs | 333 | 0.109 s |

These launches already process the selected cohort together. They are fragmented across ready KV waves. A 12-CTA launch can occupy at most 12 SMs regardless of the number of requests in that cohort. The complete native Stream-K grid can reach about 140 CTAs; retaining its original partition IDs while exposing a larger ready work set is the first justified change.

Within the observed 17.834 s GPU interval, attention occupies 10.087 s of cumulative kernel time, gather 1.236 s and matrix kernels 2.805 s. There are 371,212 gather calls. Kernel activity covers 15.056 s, all GPU work covers 15.788 s and the union of GPU-idle intervals is 2.046 s. Cumulative categories are not exclusive critical-path fractions.

The capture records 199.23 GiB of H2D transfers, with a 4.787 s transfer-time union. Compute overlaps substantial copying: compute/any-copy overlap is 4.277 s. Removing gather and wave fragmentation does not remove historical PCIe traffic. A whole-layer-ready schedule can also reduce within-layer overlap, so its net effect still needs measurement.

The short 2 x 8K case has a different limit: 2.694 s of its 6.411 s observed interval contains no GPU work. Attention is only 0.318 s, matrix kernels 2.416 s and gather 0.274 s; 92,896 gather calls service 3055 attention launches. Only 0.045 s of the idle time overlaps explicit host synchronization. CPU planning/submission is a hypothesis; this capture has no CPU sampling and cannot prove its cause.

The asymmetric capture starts 0.946 s after its NVTX common-decode marker. That initial capture gap is excluded from the GPU interval above. Profiled rates are not substituted for the uninstrumented controls.

## Small units before runtime integration

1. **Metadata and ownership:** checked four-byte native-row references and 64-byte page descriptors; explicit zero rows; independent K/V strides; arbitrary page ordering and shared references; more than 64 pages; lease retention, generations, overflow, tails and failure-without-output-mutation. CPU tests and focused ASan/UBSan runs pass. The sanitizers instrument the new owner/test code, not the entire previously built engine.
2. **Encoded loads:** direct synchronous and `cp.async` page loads match native Q8/Q4 dequantized bits for 1-4 interleaved sources, holes and partial pages. An injected incorrect row map fails the intended oracle. CUDA memory, race and synchronization checks report zero errors.
3. **Full attention arithmetic:** the page policy runs the unchanged native MMA body and ordered finalizer. Actual C8 generic/dense-strided variants and C4 target-only sentinels match native partial output, metadata, continuation checkpoints and final output bit for bit. Tested selected-source counts are 1-4, conversion flags are 0/3 and active extents include 529 and 8192 rows. The actual corrected-Release backend also matches an independently frozen version-15 callback's bytes, including 16641 active rows, more than 64 pages, persistent workspace grants and one/two-wave execution. All three CUDA sanitizer gates pass. Separate corrected-Release component cases cover GQA8, extreme finite/subnormal values, fully masked queries and NaN/Inf inputs without relaxing bit comparisons; stress memory checks pass.
4. **Bounded waves:** a RED fixture exposes using global row-map indices against a wave-local map. The corrected policy bounds-checks native coordinates before resolving the local map. Unavailable map regions are poisoned; exactness and all three CUDA sanitizer gates pass. Fresh frozen native GQA6 operator controls also pass.
5. **Reader integration:** admitted three-/four-source fixtures execute one whole-layer attention compute grid with 140/136 native blocks and no gather. Native output bits, ring wrap/reuse, mid-sequence fallback and disabled-extension fallback pass. The corrected-Release reader passes all three CUDA sanitizers. Review found that real group arenas mark workspace grants `PERSISTENT`, while the initial fixtures used flags zero. A RED fixture reproduces that rejection; accepting the known lifetime flag passes independent native-bit and reader gates while retaining bounds, parent/generation and disjointness checks. Coverage now includes dense/compact interval masks and unaligned ownership boundaries. A second RED case revokes ownership after copy priming; restoring the native wave's ownership check rejects before attention, preserves public output and drains held pages.

The separate real-model qualifier uses three 1024-token SWE prompts and 16 outputs per request. Both correctly optimized applications select three requests; all 48 output tokens and each request's draft proposal/acceptance counts match. The candidate records 192 page-attention calls with full native grids of 132, 136 and 140 blocks. These are correctness/admission processes, not warmups in the benchmark servers, and their output rates are unscored.

## Matched model results

These correctly optimized frozen applications use the same configuration, arena, prompts and 512 outputs per request. Rates use the fixed-parallelism common decode interval. Each row is one native-then-candidate pair, with no added warmup, reverse-order run or blanket retry.

| Histories | Selected / configured slots | Native tok/s | Page tok/s | Change |
| --- | ---: | ---: | ---: | ---: |
| 8K | 1 / 3 | 134.78 | 134.76 | -0.02% |
| 64K | 1 / 3 | 77.91 | 77.05 | -1.11% |
| 8K + 8K | 2 / 2 | 121.39 | 130.32 | +7.35% |
| 64K + 64K | 2 / 2 | 30.48 | 74.27 | +143.66% |
| 3 x 32K | 3 / 3 | 62.05 | 136.00 | +119.17% |
| 32K + 32K + 64K | 3 / 3 | 78.53 | 141.51 | +80.20% |
| 43691 + 43691 + 43690 | 3 / 3 | 49.68 | 112.23 | +125.90% |
| 4 x 32K | 4 / 4 | 48.63 | 103.05 | +111.89% |

All 9728 output tokens and all per-request draft proposal/acceptance counts match within these pairs. Both single-selected-slot cases execute zero page kernels. The asymmetric case records 1440 page-attention calls with full native grids of 132/136/140 blocks. Its common interval contains the same per-request token counts, `[453, 511, 482]`, and falls from 18.414 s to 10.219 s.

The asymmetric sampled whole-device peak rises from 16289.69 to 16291.69 MiB, a 2 MiB difference. Both applications retain the same 2314 MiB arena and reuse its existing gather staging grant for metadata. This sampled peak includes driver/display use; it is not an exact per-operator allocation trace. No new persistent KV or metadata bank is allocated by the page path.

The result supports the measured wave-fragmentation bottleneck. Short-context improvement is smaller, consistent with its much smaller attention share and larger matrix/host contribution. These are single matched pairs; do not infer a universal speedup or equivalence across different native batching geometries from them. Acceptance differs between workloads, so absolute rates across table rows do not isolate context length or slot scaling.

The initial streamed-single pair measured -1.11%, so it received one targeted same-order repeat, without a warmup or reverse-order run. The repeat measured 77.26 -> 77.02 tok/s (-0.30%), with exact outputs/draft counts and zero page dispatches. The native rate itself varied about 0.85% across the two runs; the initial 1.11% drop was not reproduced. Both results are retained rather than selecting the better sample. These observations support approximately neutral serial performance, not a statistically bounded zero-cost guarantee.

The shared native launch adapter also passes the existing head-512 pipeline matrix with the page flag enabled: 1642 assertions across KV types, dense/compact masks, tails, waves and rejected calls. Head-512 execution remains native.

The load-only benchmark measures encoded row loading plus dequantization, not complete attention or model throughput. At 131072 combined rows, summing the K and V measurements for three sources gives 323.9 microseconds for ideal contiguous input, 891.5 microseconds for a synthetic gather-then-load and 371.0 microseconds for asynchronous direct page loads. That is a component-level opportunity, not a predicted 2.4x server gain. The complete fixed-C4 attention prototype stays close to ideal native attention, about 1.3% slower in its large synthetic case; actual production C8 geometry is qualified separately.

## Cached single-slot regression

Live traffic exposed a case absent from the fresh-server serial sweep: a single selected request can retain sparse or interleaved native KV columns after batched prefill and later group changes. The numerical-continuity fix at `41adb957b` preserves those coordinates so restoration does not change floating-point reduction order. Canonical host histories remain compact, but attention still sees the preserved native projection. The native reader gathers fragmented columns into staging and executes many small attention waves.

The page reader rejected every single-source operation, so the grouped optimization did not help this continuation. A matched reproduction confirms the distinction: the independent native build runs the post-parallel cached continuation at 43.47 tok/s, and the deployed page implementation runs it at 43.39 tok/s, despite accelerating the preceding three-slot cohort from 71.33 to 155.22 aggregate tok/s.

The fix classifies an identity-mapped single-source projection during the existing aggregate row traversal. Such a projection retains the native path. An eligible fragmented single source can use the same direct page path as a multi-source cohort. Native coordinates, masks, partition IDs, conversion points and arithmetic remain intact. The existing idle gather staging grant holds the page metadata; no arena quote or persistent KV allocation is added. The SM120, format, geometry, readiness and ownership gates still apply.

These matched runs use the same IQ4_XS target, loaded vision projector, DFlash7, Q8V4, compact rollback, three configured slots, 262144 combined context and 2314 MiB arena. SWE A/B/C supply 32K prompts with a code-review thinking suffix. Each request produces 512 tokens. The baseline is the pre-fix page application, not the pre-page native application.

| Workload | Before fix tok/s | Fixed tok/s | Change |
| --- | ---: | ---: | ---: |
| Fresh single request in slot 2 | 109.48 | 110.08 | +0.56% |
| Simple cached single continuation | 115.10 | 115.70 | +0.53% |
| 3 x 32K cohort, aggregate common decode interval | 155.22 | 154.55 | -0.43% |
| Cached single continuation after that cohort | 43.39 | 94.08 | +116.85% |
| Fresh single request, temperature 1 | 82.09 | 81.84 | -0.30% |

All 3584 output tokens and all per-request draft proposal/acceptance counts match exactly. Ordinary controls remain within 0.6% in these single matched runs. The continued request retains its larger sparse native projection, so its fixed rate need not equal a fresh compact 32K request's rate. The pre-fix and fixed CUDA library `.text` and `.nv_fatbin` sections are byte-identical; this change affects reader admission, not CUDA arithmetic. [Machine-readable results](../../benchmarks/blackwell-grouped-decode/single-slot-continuation-20261129.json) retain the configuration and comparisons.

The same final regression executable fails against the independently frozen pre-fix reader and passes against the fixed reader. Its 15 profiles cover contiguous, leading-hole and unaligned interleaved single-source layouts, dense/compact masks, admitted MMA query widths and unsupported native-vector fallback. All 891 assertions pass, including native output bits, complete native grid IDs, no gather on eligible page reads, ring reuse and arena canaries. Existing multi-source, disabled-extension, revoked-ownership and head-512 fallback checks also pass. CUDA memory, race and synchronization checks qualify the single-source matrix separately.

One full-model attempt is excluded: binary-section inspection rewrote a mapped test library during prefill, causing SIGBUS before any decode tokens. Frozen file checksums still matched afterward. Only that failed measurement was rerun, without concurrent binary inspection; no successful timing was retried or warmed up. The original production container/image is restored after each isolated block. Live workload validation after deployment remains separate from the matched reproduction.

## CUDA architecture extension

The SM120-only admission gate is replaced by native resumable-MMA capability and effective compiled-architecture checks. Turing prepares only its native C4 variant; Ampere and later prepare C4/C8. The synchronous copy helper no longer enters the `cp.async`-only shared-address converter. Both requested synchronous copies and async requests compiled below SM80 use ordinary copies. Older targets compile a non-admitted page-kernel stub and keep native attention. The original CUDA partial-operation ABI and all ownership/generation checks remain unchanged.

The retained tests first reject the extracted SM120-only policy. A frozen pre-fix SM75 PTX loader also reproduces the synchronous-copy failure, while corrected SM75 and SM80 loaders match native conversion bits. An injected row-map error fails the intended oracle. The final policy tests cover compatible/incompatible device and compiled-target combinations and native C4/C8 limits. Native-reference reader tests suppress the optional page extension inside their test registry, independently of production dispatch. The compiled-feature executable checks native staging and page admission without initializing a GPU.

| Target group | Page attention | Copy policy | Qualification here |
| --- | --- | --- | --- |
| SM50/52, SM60/61, SM70/72 | Existing native fallback | Existing native policy | CUDA 12.9 module and feature-assertion compilation |
| SM75 | Native C4/G8 | Synchronous | Compilation, CPU feature checks, SM75 PTX execution on SM120 |
| SM80/86/87/88/89/90/100/103/110/120/121, plus SM120a/121a | Native C4/C8/G8 when selected by stock | `cp.async` where supported by the compiled native loader | All 14 CUDA 13 compiler targets compile and pass CPU feature selection; SM80 PTX execution and SM120 hardware checks |

The SM75 and SM80 attention oracles compare native partial, checkpoint and final bits in 32 and 64 cases respectively, covering generic/dense-strided policy, conversion modes, one to four owners, holes, tails and continuation waves. These PTX binaries execute on the available RTX 5070 Ti. They validate the corresponding compiled code paths and do not qualify physical Turing/Ampere hardware or its speed. Emitted PTX contains no `cp.async` on SM75 and contains it on SM80. Builds with Flash Attention disabled also compile on SM75 and SM120a.

Runtime gates pass 5899 assertions across independent frozen-native backend references, multi-source and sparse-single readers, delayed producers, append, rewind, ownership revocation, disabled extension and head-512 fallback. The lifecycle fixture explicitly declares its asynchronously produced tail unstable; a native control checks the same protocol. Full-sized numerical and memory checks remain active. Load tests pass all three CUDA sanitizers, including the SM75 synchronous branch. Lifecycle race/synchronization instrumentation covers page attention, native attention and gather; deliberately large cuBLAS delay kernels run uninstrumented. The initial unfiltered race run exceeded its time budget, so it is not counted as a pass.

The matched model comparison uses the deployed `15a29b1f3` application with explicit page opt-in as baseline and the generalized application with the enabling variable unset. All settings match the preceding continuation reproduction: IQ4_XS, loaded vision projector, DFlash7, Q8V4, compact rollback, three configured slots, 262144 context, 2314 MiB arena and 512 outputs per request. Each application runs the same five workloads once, without added warmups or reverse order.

| Workload | Before port tok/s | Automatic dispatch tok/s | Change |
| --- | ---: | ---: | ---: |
| Fresh single request | 109.79 | 109.90 | +0.10% |
| Simple cached continuation | 115.19 | 115.45 | +0.22% |
| 3 x 32K aggregate common interval | 154.94 | 154.81 | -0.09% |
| Cached single continuation after parallel prefill | 94.29 | 94.20 | -0.09% |
| Single request, temperature 1 | 81.90 | 82.08 | +0.22% |

All 3584 output tokens and per-request draft proposal/acceptance counts match exactly. Sampled whole-device peak memory is 16287.69 MiB for both applications; the arena remains 2314 MiB. These single matched pairs show no observed SM120 throughput regression, not a statistical guarantee or a speed measurement for another GPU. The broader model/mode/KV/platform matrix keeps its separate qualification limits. [Architecture-port results](../../benchmarks/blackwell-grouped-decode/cuda-page-port-20261129.json) record the compile matrix, sanitizer scope and model controls. Evidence is retained in `/home/raymond/LLM/cuda-page-port-20261129`. Production stays stopped at the user's explicit request after qualification.

## Q8V8 and Q4V4 extension

Direct-page attention now prepares and dispatches Q8V8 and Q4V4 kernels as well as Q8V4. The native arithmetic, block assignment, reduction order and masks are unchanged. Readiness is tracked per device and K/V pair, so preparing one format cannot accidentally admit an unprepared format. Unsupported types, head dimensions and native launch geometries keep their existing fallback.

The retained RED fixtures reject the old format gate and reproduce missing per-format initialization. The new factory instantiates each supported pair's C4/C8 and generic/dense-strided variants. Injected initialization failures leave readiness unpublished, preserve the already prepared pairs and permit a successful retry. Invalid type IDs are rejected before indexing the readiness arrays.

Independent frozen-native controls compare partial fragments, continuation checkpoints and final output bytes for all three formats. GQA6 and GQA8 each pass 1113 assertions, including holes, reordered pages, tails, more than 64 pages and one/two-wave execution. Grouped and fragmented-single readers, delayed producers, append, rewind, ownership revocation, disabled extensions and the head-512 native sentinel also pass. All-format backend and lifecycle cases pass CUDA memory, race and synchronization checks; lifecycle race/sync instrumentation excludes the deliberate large cuBLAS delay kernels. The final frozen application repeats both exact backend controls and the reader lifecycle matrix, passing 3003 lifecycle assertions without skips. New page-kernel format variants compile for SM75, SM80 and SM89; the complete measured application runs on SM120. These are not physical older-GPU measurements.

Maximum-arena testing exposed two initialization gaps at the end of a speculative group. Dense MMVQ tail widths and their Q8_1 activation converter could first load after arena admission. Separately, quoting a wide attention batch did not preload the guarded/aligned, dense/compact-mask native vector attention variants needed when the selected group shrank. Both sets now load during workspace quotation, before arena sizing. This changes preparation, without executing an extra conversion or changing attention arithmetic. The MMVQ RED test observes seven late initializations; the final tests observe none across Q2_K, IQ4_XS and IQ4_NL. The attention RED test observes zero of eight required resumable vector variants; the final test observes all eight and verifies partial-failure recovery. Final initialization checks pass 340 assertions across 12 resource tests, 61 assertions per MMVQ weight profile and 115 existing MMQ assertions. [NVIDIA's lazy-loading guidance](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html) explains why kernel code must load before an allocator consumes the available memory.

One rejected fit returned generic cuBLAS internal error 14. A driver trace identified `CUDA_ERROR_OUT_OF_MEMORY` during `cuKernelGetFunction`, with 1376256 bytes free. The finder now directs [CUDA driver diagnostics](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#cuda-log-file) to the child server log. An explicit driver OOM can reject a capacity probe; a generic cuBLAS internal error alone still aborts as unclassified. Illegal access, alignment, assertion and launch faults take priority over OOM classification. Completed benchmark responses with these driver errors are rejected. Regression tests cover these distinctions and preserve the caller's environment. No extra VRAM margin is introduced.

### Matched format measurements

The following pairs use Qwen3.8-27B IQ4_XS, DFlash7, compact rollback, text-only input, three configured slots, 262144 combined context, batch/ubatch 256 and the pinned SWE A/B/C workloads. Each application runs one persistent measurement server per format: fresh single, 3 x 32K, 3 x 64K, then a cached single continuation after parallel prefill. Each request generates 512 tokens. Rates measure the common interval within decode positions 32..480, with fixed selected-slot count. There are no additional measurement warmups or reverse-order runs.

Both sides include the same initialization fixes above. The baseline page translation units are rebuilt from `42e3596aa`; only the candidate enables the additional page formats. Q8V4 is page-enabled on both sides and serves as the regression control. Each format uses the smaller of its independently fitted application maxima, without subtracting a reserve: Q8V8 uses 2326 MiB; Q4V4 and Q8V4 use 2328 MiB. All six fits reject their adjacent next MiB. Earlier failed attempts are retained and unscored.

| KV format | Workload | Before tok/s | After tok/s | Change |
| --- | --- | ---: | ---: | ---: |
| Q8V8 | Fresh 8K single | 155.26 | 155.29 | +0.02% |
| Q8V8 | 3 x 32K | 92.16 | 163.61 | +77.53% |
| Q8V8 | 3 x 64K | 39.93 | 77.54 | +94.16% |
| Q8V8 | Single continuation at 66048 | 21.76 | 97.24 | +346.85% |
| Q4V4 | Fresh 8K single | 135.24 | 134.53 | -0.52% |
| Q4V4 | 3 x 32K | 105.79 | 207.81 | +96.43% |
| Q4V4 | 3 x 64K | 42.67 | 122.93 | +188.10% |
| Q4V4 | Single continuation at 66048 | 30.61 | 108.00 | +252.84% |
| Q8V4 control | Fresh 8K single | 147.51 | 147.39 | -0.08% |
| Q8V4 control | 3 x 32K | 213.26 | 213.73 | +0.22% |
| Q8V4 control | 3 x 64K | 93.20 | 93.55 | +0.38% |
| Q8V4 control | Single continuation at 66048 | 111.53 | 111.67 | +0.12% |

All 12288 candidate output tokens and all per-request draft proposal/acceptance counts match their same-format baseline. A separate unscored model process confirms actual page dispatch for each format. Equality is within each quantization; outputs across different quantizations need not match. The sparse single continuation gains follow the existing page path's ability to bypass gathering when one remaining request has fragmented native coordinates.

These are individual matched pairs on an RTX 5070 Ti, not a statistical speed guarantee. The fresh Q4V4 single sample is 0.52% slower; the existing Q8V4 control stays within 0.4%. This follow-up qualifies these Qwen DFlash7 text workloads, not the entire Gemma/MTP/vision/platform matrix. [CSV results](../../benchmarks/blackwell-grouped-decode/kv-formats-20261201.csv) and [the audited JSON report](../../benchmarks/blackwell-grouped-decode/kv-formats-20261201.json) include fitted ceilings, model/runtime/source hashes, raw evidence hashes, decode windows and qualification limits. Raw responses, RED/GREEN fixtures and sanitizer logs remain in `/home/raymond/LLM/cuda-page-quants-20261201`. Production remains stopped at the user's instruction.

### Asymmetric cold-start follow-up

Q8V8 and Q4V4 also receive separate 32K + 32K + 64K before/after pairs, with SWE A/B/C assigned those lengths respectively. Each application starts a fresh server, cold-prefills all three prompts and generates 512 tokens per slot. This uses the same target, drafter, rollback, context budget, sampler and common decode window as the format measurements above, without an added warmup or reverse-order run.

Cold-start qualification exposed additional lazy kernel loads that preceding measured workloads had already initialized in the earlier sequences. The original V4 asymmetric attempt stopped on a CONCAT launch before producing a usable sample. The V5 fitter then exposed the native multi-row TOP_K radix fallback, and V6 exposed a fused ADD broadcast variant. Those failed attempts are retained and unscored. V7 prepares all seven CONCAT layout variants for each used storage width, all five TOP_K radix kernels, and native ADD/MUL fusion widths 1-8 in both broadcast layouts during graph quotation, before the arena is allocated. The ADD/MUL type dispatch follows the existing native type families. Failed preparation remains retryable and never publishes partial readiness. No kernel arithmetic or fusion selection changes.

The retained RED fixtures fail against the corresponding earlier frozen runtimes. V7 passes 117 CONCAT assertions across four storage widths and all axes/layouts, 181 TOP_K assertions including group growth and exact selected indices, and 307 ADD/MUL assertions across FP32/FP16/BF16, strided inputs and fusion widths 1-8. The MMVQ and MMQ controls also pass. Both asymmetric applications share these same preparation fixes; the baseline still enables page attention only for Q8V4, while the candidate enables all three formats. These applications are frozen separately from the V4 measurements above, with their hashes and source deltas retained in the JSON report.

All four refits qualify 2328 MiB with their adjacent next MiB rejected, including runtime cached-prefix validation. Both sides therefore use the same 2328 MiB Q8V8 arena and 2328 MiB Q4V4 arena, with zero extra reserve.

| KV format | Histories | Before tok/s | After tok/s | Change |
| --- | --- | ---: | ---: | ---: |
| Q8V8 | 32K + 32K + 64K | 80.06 | 131.99 | +64.87% |
| Q4V4 | 32K + 32K + 64K | 86.55 | 190.87 | +120.53% |

All 3072 additional output tokens and each request's draft proposal/acceptance counts match exactly, bringing the format extension's total to 15360 matched candidate tokens in 14 pairs. The baseline and candidate both select all three requests during the scored interval. These remain individual matched measurements, with the same hardware and wider product-qualification limits as above. The [CSV](../../benchmarks/blackwell-grouped-decode/kv-formats-20261201.csv) and [JSON](../../benchmarks/blackwell-grouped-decode/kv-formats-20261201.json) include both the original sequences and this separate cold-start follow-up.

## Preserve resident KV during adaptive repartition

The long-context single-request investigation found that small ring increases could invalidate approximately 1.62 GiB of resident KV and upload it again from RAM. These changes happen inside an active decode phase, including when only one of three configured slots is selected. The authoritative host histories do not need to move.

The reader now retains certified clean rows when their resident offsets change. It quiesces readers, validates storage ownership and arena generation, then moves encoded K/V bytes through the existing staging grant using native asynchronous device copies. Left-moving ranges execute in ascending order and right-moving ranges in descending order; bounded chunks protect overlapping ranges. Completion precedes acknowledgement of the preserved rows. Dirty, newly resident or unpreserved rows continue through the existing host refresh. Validation or planning failure retains that fallback. This adds no VRAM allocation and changes no attention arithmetic or arena sizing policy.

Storage ownership is checked separately from readiness of the current layer's new rows: a completed prefix can move before those new rows are produced. The storage check still requires the active admission and matching table handles, host/content identities, generation and reserved frontier. Revoked ownership blocks relocation.

### TDD and safety checks

The retained RED fixture fails the zero-resident-refresh contract against the frozen pre-optimization application after 530 assertions, having passed its native attention comparisons first. CPU tests compare relocation against independent byte snapshots with seven-byte scratch, both move directions, mixed directions, overflow, overlap, invalid permutations, one/three/four requests and multiple cache roles. Clean-range tests check dirty holes, bitmap boundaries, pending writes and generation/epoch preservation. ASAN/UBSAN pass 967 aggregate assertions and 195683 content assertions with leak detection enabled.

The new `test-kv-stream-vector-spans --cuda-resident-relocate` fixture forces repeated feedback-driven repartitions. It requires zero resident host refresh after eligible growth, actual native device-copy calls without host fallback, unchanged canonical host bytes and bit-exact native attention outputs for Q8V8, Q8V4 and Q4V4. A separate revoked-ownership case requires no relocation and correct host-refresh fallback. The final application passes 3872 assertions in these two cases; CUDA memcheck passes 3887 assertions with zero errors. Assertion totals can vary with feedback cadence. Final aggregate safety, preferred-role, owned-buffer, grouped-page, single-page and lifecycle controls pass another 9196 assertions with no failures, exceptions or skips.

### Matched long-context reproduction

Both applications use Qwen3.8-27B IQ4_XS, DFlash7, Q8V4, compact rollback, a loaded vision projector, three configured slots, 262144 context and the unchanged 2314 MiB production arena. The original reproduction starts with pinned SWE A/B/C requests at 3 x 32K and 16 greedy outputs each as structural setup. It then extends C in slot 2 to 128K and 160K, generating 512 tokens at temperature 1 with seed 1234 at each point. Rates use positions 32..480 within decode, excluding phase transitions. No added warmup or reverse-order run is used. Baseline and candidate share identical CUDA libraries; the candidate changes the CPU code that manages resident data.

| One active slot, three configured | Before tok/s | After tok/s | Change |
| --- | ---: | ---: | ---: |
| 128K | 102.39 | 101.98 | -0.39% |
| 160K | 40.95 | 45.04 | +10.01% |

The 160K middle interval contains 116 decode bursts on each side. Client-observed inter-burst gaps over 110 ms fall from 29 to zero; the 95th percentile falls from 122.88 to 90.75 ms, while the median remains near 85 ms. These are token-arrival intervals, not isolated CUDA kernel timings. All 1024 measured output tokens, the 48 setup tokens and each request's draft proposal/acceptance counts match exactly.

### Controls and qualification limits

A separate persistent-server control sequence measures C8K, A/B8K and A/B/C32K with 512 greedy outputs each, followed by C128K/512 outputs and C160K/2048 outputs at temperature 1. Its different prefill history and draft behavior make it a separate workload from the original reproduction. Single8K changes by +0.77%, two8K aggregate by +0.60%, three32K aggregate by -0.02%, cached128K by +0.54% and the longer cached160K run by +0.83%. A true `--parallel 1` C32K control changes from 139.47 to 139.18 tok/s (-0.21%). All 6144 control tokens and draft counts match, bringing the total to 7216 matched candidate tokens including structural setup.

The true single-slot path requires a separate physical fit: 2314 MiB fails during projector cuBLAS initialization. Both applications independently qualify 2302 MiB and reject 2303 MiB, with no extra reserve; the matched 32K/512-token control validates that setting. This text workload loads the projector but does not execute image requests.

An unscored CPU-only observer confirms that resident moves execute in the real application. In the alternative 160K control, subsequent placement changes finish in 2.5-4.2 ms, preserving up to approximately 1.5 GiB of clean encoded KV, with no following resident host uploads of at least 1 MiB. The initial cold placement still loads resident KV normally. Observer timing can affect adaptive feedback cadence and is excluded from the scored rates.

These are individual matched pairs on one RTX 5070 Ti, not a statistical speed guarantee. The measured gain removes repartition stalls; ordinary decode rounds retain their existing cost. Full-model qualification here covers Qwen DFlash7 Q8V4 compact text workloads. Gemma, MTP, target-only, other KV formats, actual images, Windows and other physical GPUs retain their separate gates. The relocation uses the existing backend copy interface and introduces no architecture-specific kernel.

[CSV results](../../benchmarks/blackwell-grouped-decode/resident-relocation-20261202.csv) and [the audited report](../../benchmarks/blackwell-grouped-decode/resident-relocation-20261202.json) retain both workload sequences, fitted serial limits, runtime/source hashes, RED/GREEN and sanitizer evidence, migration observations and qualification scope. Raw evidence remains in `/home/raymond/LLM/production-single-slot-audit-20261202`. Production was stopped during these isolated measurements.

## Integration and remaining gates

The optional page interface is separate from the existing version-15 partial-operation ABI. Its metadata borrows the idle existing gather staging lease; native continuation/fixup scratch and fallback storage remain quoted. Executable variants must be prepared before arena sizing. There is no new persistent VRAM bank or raw-KV pointer cache.

Page attention is selected automatically for compatible head-256 Q8V8, Q8V4, and Q4V4 native resumable MMA operations. Turing uses its native C4/G8 geometry and synchronous loads; Ampere and newer use native C4/C8/G8 geometry and `cp.async` where the compiled native loader supports it. Selection follows the effective compiled architecture rather than the GPU name, including older PTX compiled for a newer device. Native block and reduction IDs remain unchanged. Function thread/shared-memory limits and nonzero occupancy are checked before asynchronous output writes. Pascal and Volta retain the existing native fallback because the current resumable MMA adapter starts at Turing. Other formats, head dimensions and unsupported operations also retain native execution.

There is no page-decode environment switch. Compatible execution is automatic; capability, geometry, ownership and resource checks retain native fallback for other cases. Executable preparation remains before arena sizing, and a failed optional page preparation leaves native execution available. Native-reference comparisons use test-only registry injection. Existing compact recurrent-rollback architecture/compiler qualification is unchanged.

The switch-removal follow-up first reproduces the previous zero-valued environment override and environment-dependent native-control failures. The updated backend ignores stale zero/invalid settings, while test-only native controls and unsupported-head fallback still pass. Nine targeted checks pass, including 5196 runtime assertions. The ordinary unset-environment execution path and GPU arithmetic are unchanged, so the matched model and architecture qualification above remain applicable.

A controlled deployment of the measured production configuration was explicitly approved on 2026-11-29. The deployment must retain the existing model/options and validate three-slot execution and vision in the packaged image before replacing inference. This approval does not close the broader product matrix.

Committed measurement summaries: [matched pairs](../../benchmarks/blackwell-grouped-decode/results-20261129.csv) and [the targeted serial diagnostic](../../benchmarks/blackwell-grouped-decode/serial-diagnostic-20261129.json).

Remaining qualification scope:

- Extend full-server cross-model lifecycle qualification where the existing ledger is incomplete. The default-dispatch reader now has explicit delayed-producer, append, rewind and revoked-ownership coverage, with a native control.
- Complete allocation tracing, maximum-arena fitting and full-model qualification across the supported model/mode/KV/vision matrix. The measured fixed-arena text workloads and native operator fallbacks do not close this wider gate.
- Qualify Windows and additional GPUs separately. Architecture compilation and PTX execution on SM120 do not establish numerical or speed qualification on the corresponding older physical GPU.
- Profile the integrated result before deciding whether TMA, multiple groups per CTA or dense-stage fusion is the next useful change.

Local evidence is retained in `/home/raymond/LLM/blackwell-fused-20261128`, including application/source manifests, raw control responses, bounded Nsight captures, analysis CSV/JSON, RED/GREEN sources and sanitizer logs. `CONTINUE.json` tracks the latest gate. An earlier full prefill/decode capture exhausted host storage; it was stopped, its failed scratch was removed and production was restored. The replacement decode-only capture completed successfully. Further large captures are deferred while the user audits storage.

## Running the retained checks

Per-layer `kv_page_attention` diagnostics are disabled by default. To collect them, set `GGML_CUDA_KV_PAGE_TRACE=1` and use debug verbosity (`-lv 5` for the server). The reader caches this trace flag at creation, so normal decoding skips message formatting and log callbacks. Production decode-speed messages remain at their existing verbosity.

The recorded hardware build uses CUDA 13.0.88, `CMAKE_CUDA_ARCHITECTURES=120a-real`, `CMAKE_CUDA_FLAGS_RELEASE="-O3 -DNDEBUG"` and `GGML_CUDA_FA_ALL_QUANTS=ON`. Use the matching architecture/toolchain for other devices. Run `test-kv-stream-pages`, `test-cuda-fattn-resume-plan` and `test-cuda-compiled-features` on CPU. With an idle GPU, run `test-cuda-fattn-decode-chunk --pages-only` and `test-kv-stream-vector-spans --cuda-pages`, `--cuda-page-reader`, `--cuda-page-reader-single`, `--cuda-page-reader-lifecycle` and `--cuda-page-reader-proof`. Native controls are `--cuda-page-reader-fallback`, `--cuda-page-reader-lifecycle --expect-native` and `--cuda-pages-native`. The head-512 native sentinel is `--cuda-d512-pipeline`.

For independent backend references, `--cuda-pages-native <directory>` exports native fragments/checkpoints/output, and `--cuda-pages <directory>` checks the page path against those files. The qualification above compiled this export fixture against a separately frozen native application. CUDA `memcheck`, `racecheck` and `synccheck` wrap the backend and reader test commands.

On Linux with CUDA, `test-cuda-mmq-init` checks kernel preparation and failure/retry handling before arena admission. Run its default MMQ control and the separate modes `--mmvq q2_k`, `--concat`, `--top-k` and `--binbcast`. These modes exercise the native execution variants that can change with layout, batch width or fusion count; they do not require model downloads. The corresponding CTest entries skip with code 77 when a CUDA device or the required backend interface is unavailable.

With an idle CUDA GPU, run `test-kv-stream-vector-spans --cuda-resident-relocate` to check preservation during feedback-driven ring growth and the revoked-storage fallback. CPU checks are `test-kv-stream-aggregate` and `test-kv-stream-content`. Run the relocation mode under CUDA memcheck and these CPU tests under ASAN/UBSAN when changing copy ordering, acknowledgement or mirror validity.
