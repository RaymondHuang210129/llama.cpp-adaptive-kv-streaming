# CUDA grouped page attention: qualification and results

Status: automatic capability-gated CUDA dispatch, with native fallback. The original SM120 implementation has independent arithmetic, reader, lifetime, CUDA sanitizer and matched-model gates. The architecture extension preserves that arithmetic and uses the native compiled architecture and resource limits. Hardware measurements cover the RTX 5070 Ti; compile checks and PTX execution for other generations are distinct from hardware qualification. The tested Qwen IQ4_XS + vision, DFlash7, Q8V4, compact rollback, three-slot configuration is deployed separately from any uncommitted architecture extension.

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

## Integration and remaining gates

The optional page interface is separate from the existing version-15 partial-operation ABI. Its metadata borrows the idle existing gather staging lease; native continuation/fixup scratch and fallback storage remain quoted. Executable variants must be prepared before arena sizing. There is no new persistent VRAM bank or raw-KV pointer cache.

Page attention is selected automatically for compatible head-256 Q8V4 native resumable MMA operations. Turing uses its native C4/G8 geometry and synchronous loads; Ampere and newer use native C4/C8/G8 geometry and `cp.async` where the compiled native loader supports it. Selection follows the effective compiled architecture rather than the GPU name, including older PTX compiled for a newer device. Native block and reduction IDs remain unchanged. Function thread/shared-memory limits and nonzero occupancy are checked before asynchronous output writes. Pascal and Volta retain the existing native fallback because the current resumable MMA adapter starts at Turing. Other formats, head dimensions and unsupported operations also retain native execution.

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
