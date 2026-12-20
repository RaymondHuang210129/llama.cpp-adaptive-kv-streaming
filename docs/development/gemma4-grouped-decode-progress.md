# Gemma4 grouped decode implementation progress

The implementation branch is `feature/gemma4-grouped-decode`, starting at V3 `defeec14a`. The [roadmap](gemma4-grouped-decode-plan.md) defines phase completion; the earlier private experiments are retained as evidence rather than production passes.

## Final qualified status

G0-G6 are finalized for the tested Linux/CUDA 13.0.88/SM120a Q8V4 profile. The [closure audit](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-release-closure-20261215.json) reconciles the last 36 historical parent items with their later evidence. Three unavailable hardware/platform qualification items remain explicitly unchecked in the [roadmap](gemma4-grouped-decode-plan.md); they are not reported as passes. The detailed subphase records below are chronological and retain their original measurements and status wording.

| Phase | Final disposition |
| --- | --- |
| G0 | References, independent numerical oracles and role profiles complete |
| G1/G2 | Normal-dispatch native-geometry spans/pages, resource preparation and device checks complete at the qualified compiler/ISA/KV scope |
| G3/G4 | Bounded local-KV choice, readiness/capacity, shared readers, real images and final-source request lifecycle qualified at recorded scopes |
| G5 | Both 192-point single-active grids and all recorded aggregate-context comparisons pass; runtime identities and historical profiling limits remain explicit |
| G6 | Formats/native fallback, count-8 memory, reproduction, final-source lifecycle and local release checks complete; unavailable platform/hardware tests deferred |

Final checks include 24 C++ tests/44,831 assertions, 19 Release plus 19 ASAN/UBSAN suites, 123 related Python tests, full typing, editorconfig, 155 model mappings and 17,792 newly compared model output IDs. The original production container/image/command/environment is restored and healthy. No push or deployment occurred.

## Chronological subphase record

| Subphase | Status | Evidence |
| --- | --- | --- |
| G0.1 - Preserve references and inputs | Complete | Clean optimized build, immutable source/application, portable manifest, six passing CPU controls |
| G0.2 - Independent RED matrix | Complete | 52 native profiles, 156 frozen byte oracles, exact independent parent replays and four observed RED witnesses |
| G0.3a - Baseline workspace regression | Complete | Shrinking-mask RED; bounded placement retry; full allocator suite and exact target/MTP controls |
| G0.3 - Layer-role profile | Complete | Fourteen fresh decode captures; exact representative gather bytes; sparse and constrained-arena controls |
| G1.1 - Native role dispatch | Complete | 92 exact profiles, 22 positive sanitizer processes,normal model controls and actual 512-thread dispatch |
| G1.2 - Resource preparation/admission | Complete | Normal exact/one-byte-short quota, no-write rejection and identical retry; 15 assertions |
| G1.3 - Matched span performance | Complete | Four matched 512-token points pass exactness and both 97% retention floors |
| G2.1 - D512 page factory/preparation/load policies | Complete | 120 primitive bit pairs, 92 page/fallback profiles and geometry-scoped failure/retry pass |
| G2.2 - Reader integration and small queries | Complete | Exact reader/lifetime matrix, one-byte-short metadata rejection, actual two-slot C2 model dispatch; three-slot numerical control |
| G2.3a - Build capability regression | Complete | Disabled-pair/FA RED-GREEN, device-free CTest and identical enabled machine code for all 14 new variants |
| G2.3b - Shared-row/device qualification | Complete | Independent unoptimized replay, 50 positive sanitizer processes and an actual page-bank race witness |
| G2.3c - Model/performance acceptance | Complete on SM120a/Q8V4 | All 16 graphs-on controls pass exactness/retention; separate valid operator profiles identify remaining read-only waves |
| G4.0 - Committed read transport | Complete on SM120a/Q8V4 | Native-bit/lifetime checks, CPU/sanitizer passes, five matched controls and actual packet-to-page dispatch |
| G3.1 - Native SWA geometry/window oracle | Complete on SM120a/Q8V4 | 64 actual-scale profiles, independent capture/replay and exact current comparisons; vector/C4/C8/C16/C32 dispatch |
| G3.2a - Direct resident SWA loads | Complete on SM120a/Q8V4 | Independent zero-hint/window/dense/noncausal bytes, sanitizers, preparation RED/GREEN, actual model dispatch and five matched controls |
| G4.1a - Committed-reader capacity boundary | Complete on SM120a/Q8V4 | Exact-fit page grid and one-page-short native fallback; 24 profiles, 4,899 assertions and all device tools |
| G4.3a - Short source sets beyond four | Complete on SM120a/Q8V4 | Five/nine sources, 20-72 query rows, 16 exact profiles and all device tools |
| G5.2a - Fresh single-active parity controls | Complete at 8K/64K | All configured-one/two/three/four output/counter pairs exact; largest throughput gap 1.42% |
| G4.1b - Single-source/C1 capacity boundary | Complete on SM120a/Q8V4 | Native contiguous path and sparse exact-fit/short fallback; 36 profiles and all device tools |
| G5.3a - Qwen mode/operator regression controls | Complete at measured points | Eight matched pairs, 8,704 exact tokens per variant, four modes and all-KV-pair operator controls |
| G6.1a - Unqualified-target SWA compilation | Complete, compile-only | Five targets retain host fallback stubs and emit no new SWA kernel or initialization |
| G6.3a - Complete cohort-reference planner | Complete, CPU tests | Natural endpoints,all matching serial C/D references and exact comparison records; defaults preserved |
| G4.2a - Long-history bounded-wave decision | Complete,unscored host census | All 2,048 tokens exact; later 16-query calls use one full-grid page submission; new bounded pages deferred |
| G6.3b - Aligned cohort figures/acceptance | Complete,CPU/layout tests | Aggregate/per-request figures,count-weighted acceptance and clean-clone four-mode rendering |
| G6.3c - Shared target-only serial baseline | Complete, CPU tests | Measured A/B mean replaces redundant target-only C/D references; speculative cohorts unchanged |
| G6.3d - Q8V4 context sweep measurements | Measurements complete; parity open | 245 checked executions and 132 context points across target/MTP3, 1-4 selected slots |
| G6.3g - Shared tail snapshot deduplication | Implemented; scoped final guard controls pass | 37,362 assertions, ASAN/UBSAN, both model families and explicit broader lifecycle limits |
| G6.3h - Checkpoint peak retention and missing endpoints | Retention and atomic16 endpoints complete at recorded scope | Independent policy/lifetime tests, lower RAM, preserved old samples and profiler-isolation audit |
| G3.2b - Bounded SWA storage/shared reads | Complete on SM120a/Q8V4 | 32 profiles,384 exact reader outputs across 192 states,and all three device tools |
| G5.1a - Two-slot kernel attribution | Complete at 32K each | Target/MTP3 four-way table,exact outputs/counters and separate final host/SWA column |
| G4.3b - Cached nonzero-slot model continuation | Complete on SM120a/Q8V4 | Three 8K setup requests then slot 3 continuation; all 2,048 IDs/counts exact and 8,703 cached tokens |
| G4.3c - Vision and changing model cohorts | Complete on SM120a/Q8V4 | Target/MTP3 actual encoders and 1/3/2/1 cohorts; all 7,168 IDs/counts exact per build |
| G5.1b - Asymmetric target/MTP3 histories | Complete at measured points | All six pairs preserve output/counter identities and pass the 97% floor |
| G6.1b - KV-format operator/reader qualification | Complete on SM120a | 180 full-attention/96 SWA/36 reader profiles, actual-scale pages and all three device tools |
| G5.2b - Selected/configured parity reproduction | Complete,CPU tests | Public fixed-capacity option,real props/selection validation and 33 passing sweep/prefix tests |
| G5.2c - Full parity and original prefix controls | Diagnostic complete; parity failed | 512 executions, 384 comparisons; original reproduces cached differences and retained matches it in the reduced control |
| G5.2d.1 - Fresh long-context controls | Diagnostic complete; speed gates failed | Exact outputs/counts, with 14.05% target and 10.88% MTP configured-two overhead |
| G5.2d.2 - Unmodified-upstream prefix calibration | Complete on reduced target-only control | Native upstream reproduces cached/fresh difference; six exact Oceanus token/top-eight probability comparisons |
| G5.2d.3 - Earlier stable-history prefetch trial | Complete; trial rejected | Native-exact tests and model outputs, but only 0.44% target/0.17% MTP changes; source reverted |
| G5.2d.4 - Uninstrumented graph-mode control | Diagnostic complete; speed gate failed | Exact 512-token outputs; graph-disabled native/grouped 13.38/11.48 tok/s at common arena |
| G5.2d.5 - Graph-enabled transfer census | Diagnostic complete; policy cause pending | Group submits 15.67% more H2D payload and 384.79 GiB additional D2D payload; exact outputs |
| G5.2d.6 - Original V3 long-context controls | Complete at 136K; existing capacity gap | Original native/grouped 13.32/11.52 tok/s; retained passes each corresponding 97% floor |
| G5.2d.7 - Policy and relocation trace | Diagnostic complete; persistent miss pending | Group applies 112 repartitions versus native 9; relocation explains every observed D2D byte |
| G5.2d.8 - Startup telemetry ablation | Diagnostic complete; source fix pending | Exact outputs; removing first telemetry probe yields 7 repartitions and observed 13.43 tok/s |
| G5.2d.9 - Startup feedback source fix | Complete at reported controls; MTP gap open | Uninstrumented 136K target 13.44 tok/s, exact tokens; six sanitizer runs and all eight Qwen regressions pass |
| G5.2d.10 - MTP read-only upload attribution | Diagnostic complete; cache reuse pending | Stable ring; 528 borrowed reads upload identical history three times per round |
| G5.2d.11 - Immutable borrowed ring reuse | Scoped implementation complete; full parity grid open | 6,214 assertions, twelve sanitizer runs and eight Qwen regressions; MTP128K +10.18%, within 1.81% of native |
| G5.2d.12a - Native checkpoint prefix projection | Primitive complete; server integration pending | Independent native encoded bytes, coordinate/format rejection, 6,840 fixture assertions and all three device tools |
| G5.2d.12b - Safe grouped prefix restoration | Scoped state/model qualification complete | Native replay boundary and probabilities match; all logits exact for three KV pairs in slots 0/3; ASAN/UBSAN and cached Gemma/Qwen controls pass |
| G5.2d.12d - Live bounded headroom | Scoped replay/lifetime qualification complete | Native 64/512-token retry paths and all logits match; 19 safety profiles, mode regressions and canonical wire round trips pass; transition cost recorded |
| G6.4a - Qualified implementation README | Complete for measured scope | Mechanism,matched controls,format/build limits and evidence links; full-sweep/release gates remain open |
| G6.2 - Workload/feature qualification matrix | Complete as a definition | Supported/accelerated/fallback/untested status and evidence levels are explicit; execution gaps remain open |
| Broader G3/G4.1-G6 | Pending | Visibility/alias/asymmetric coverage, lifecycle, regression sweeps and qualification remain open |

## G0 preparation

The reference source is a clean archive of the starting commit. Its build uses CUDA 13.0.88, `120a-real`, Release `-O3 -DNDEBUG`, Flash Attention and all compiled KV quantizations. The CUDA compiler path is explicit. The build resumed after the user reclaimed disk space. Its existing objects remain in the temporary build workspace; compiler temporaries use the reclaimed data filesystem. Existing user data and experiment evidence are retained.

The input manifest pins the Gemma Q3_K_S target, matching Q8 MTP assistant, Q8 projector, SWE dataset revision/shards/row identities and A/B/C/D token-bank checksums. Native attention and reader source comparisons against the historical Git commit are recorded separately from the older application's binary identity. The historical application retains its legacy page opt-in; it is not assumed to be a byte-identical current-V3 build.

Input validation found that Gemma's frozen D token bank contains 259,670 natural tokens. The final four-cohort aggregate-context reference cannot assume a full 256 Ki-token serial prompt is available. The roadmap now requires a common endpoint bounded by natural input availability and decode/verification space, or an explicitly versioned natural trajectory extension. It forbids padding/repeating the prompt to reach the nominal point.

The new D512 fixtures share the existing page test infrastructure. They include native C1/C2/C4/C8 query geometries, MTP3 query groups, compact interval masks, reordered pages, native holes, padded tails and bounded continuation. A wide prepared-F16 control protects the existing prefill pipeline, and an invalid doubled checkpoint-size witness rejects physical-thread-sized state before any native write. Frozen-reference comparisons cover complete native workspace bytes after the descriptor area, including the state-ID table, and public output. Candidate output starts from a sentinel so a missing final write cannot pass by leaving the native result in place. Rejected requests must preserve native state, metadata, receipt and output before fallback.

New qualification modes are explicit so an expected future-feature RED does not become an unrelated default-suite regression:

- `test-kv-stream-vector-spans --cuda-gemma-pages-native DIR` writes native evidence; add `-compact` to the mode for compact masks.
- `test-kv-stream-vector-spans --cuda-gemma-spans-frozen DIR` compares span execution to the frozen reference; add `-compact` for compact masks.
- `test-kv-stream-vector-spans --cuda-gemma-pages DIR` requires actual whole-layer page execution and checks bounded page/native continuation; add `-compact` for compact masks.
- `test-kv-stream-vector-spans --cuda-gemma-role-resources` checks the selected C8 shared/register profile and original logical checkpoint sizing.
- `test-kv-stream-copy-init --gemma-page-qualification` extends the existing attribute-failure harness to distinguish prepared D256 from unprepared D512.

`GGML_TEST_KV_PAGE_ROWS` and `GGML_TEST_KV_PAGE_QUERIES` select one fixed fixture profile for independent evidence capture. An unmatched filter fails rather than silently skipping the matrix. Capture and losslessly archive large evidence profiles individually when storage is limited; compression must not replace the byte comparisons.

The new CPU D512 Q8V4 page-plan cases pass against the freshly built baseline `ggml-base`/CPU libraries. They verify exact per-head/per-token strides, reordered/shared rows, native holes, generation rejection and invalid row-map references. The existing CPU page-plan cases also pass.

The two GPU fixture sources passed strict syntax compilation during preparation. Runtime numerical results, sanitizer passes and performance measurements will be recorded only after execution against the frozen reference and implementation candidate. Production remains on its existing configuration during the reference build.

## Historical role attribution

The archived three-slot MTP decode capture contains ordinary SWA `flash_attn_ext_f16<256,256,16,2>` launches with 140 blocks, 128 threads/block and 34,048 dynamic shared bytes. This path already exposes a full native grid. The heavy D512 encoded runtime instead contains 12-/14-block C8 waves (83,752 shared bytes, 255 registers) and many four-block C4 waves (67,752 shared bytes, 253 registers).

This supports prioritizing D512 page integration. G3 must first profile SWA again after that change; it must not assume that adding GQA2 streaming/page admission improves an already ordinary, resident native SWA operation. These are archived instrumented kernel observations, not fresh production qualification or scored throughput.

## G0.1 completed

The independent Release build passed with native CUDA objects and the exact replay compiler marker enabled. Six default CPU controls pass, totaling 101,505 counted assertions plus the page-plan assertion suite, with no failures or skips. The reference application contains 30 executable/library/symlink identities, and its source snapshot is preserved separately from the reusable working build. The [portable manifest](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-production-reference-20261209.json) pins source/build/model/tokenizer/SWE identities and launch settings.

The first clean server build downloaded UI assets that do not match the archived source's asset validator. The headless qualification build disables both local UI build and prebuilt provisioning; the rejected assets and failure log are retained. It reuses the completed CUDA objects with unchanged optimizer flags. This setup failure is not numerical RED evidence.

The roadmap/prototype-evidence checkpoint is `9367e5ab9`. New fixture objects now compile successfully using one consistent source/header tree and link against the frozen reference application. Earlier mixed-header and standalone-link setup failures are retained as setup diagnostics, not numerical failures. GPU positives and intended RED cases have not yet run.

## G0.2 completed

The fixtures run against the immutable reference backend using the regular compiled test interfaces. Encoded Q8V4 and wide prepared-F16 cases cover dense/compact masks and both conversion policies. All 52 native profiles pass and produce 156 raw byte oracles; separate-process replays match every byte. Default CUDA initialization and operator controls pass 2,542 counted assertions in total, without failures/skips, and CPU D512 page metadata checks pass.

Four intended RED witnesses are observed: parent D512 page admission is unsupported; parent C8 lacks the selected role resource profile; preparation cannot initialize D512 after D256; the archived rejected page module fails the full-workspace check at the native state-ID table. The private module is used only as a fault witness, not product implementation. The native data path itself has no source changes.

The [operator record](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g0-operators-20261209.json) identifies exact fixture hashes, positive/negative outcomes and oracle manifest. Raw matrices/logs remain in the local `gemma4-production-20261209/g0-operators` workspace. No model throughput is scored in this subphase. The source fixtures are in the existing page, vector/span and initialization test targets, with explicit CUDA qualification modes documented above.

G0.1 is committed as `1008fcc1c`. Production was idle when inference was paused for the operator checks; its original image, environment, command, four slots and 2,292 MiB arena were restored after the block. G0.3 fresh model/layer-role profiling remains open before G1 implementation.

## G0.3 completed

The [fresh profile record](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g0-profiles-20261209.json) retains 14 valid Nsight captures and a separate forwarding-only gather counter. Each model process produces 256 tokens per slot; these instrumented processes are not throughput scores. The initial NVTX setup failure and the native two-slot allocation failure remain preserved. The latter is corrected by `12fb4b9ba` without expanding the arena or changing CUDA arithmetic.

| Capture | Full D512 kernel time | SWA D256 kernel time | Full-attention blocks per launch |
| --- | ---: | ---: | ---: |
| Target, 2 x 32K | 6,028 ms | 124 ms | 4-12 |
| MTP3, 3 x 21,845 | 6,434 ms | 78 ms | 4-14 |
| MTP3, cached single source after parallel work | 678 ms | 12 ms | 4-20 |
| MTP3, 2 x 64K, 1,408 MiB arena | 15,148 ms | 53 ms | 4-8 |

Compare attention-family costs within each capture; window lengths and draft acceptance differ across rows. Full attention reaches 255 registers per thread while streamed waves expose few blocks on the 70-SM GPU. Short target-only captures also show material SWA cost, so G3 remains necessary after the D512 port.

The ordinary 64K MTP capture has eight ring pages and 1,600 resident-capacity pages shared across ten full layers, against 258 active pages per layer. The constrained case has 17 ring pages and 720 resident-capacity pages, against 512 active pages per layer. These aggregate budgets cannot make every layer's missing set fit in the ring. Residency may be concentrated or role-prioritized, so individual layers can still be fully resident; the mean capacity is not their measured placement. The cached-source control retains a larger native coordinate extent than its live history, preserving the sparse-projection requirement.

For two 4K histories, the separate decode-gated counter observes 17,723,064,320 gathered payload bytes and 20,719,861,760 cleared destination bytes between output counts 32 and 96 in both slots. All 256 tokens per slot match the independent control. Its submission window is a distinct execution from the Nsight capture. Backend IDs identify handles shared by model contexts; repeated views of target layer 59 do not establish a second authoritative KV owner.

## G1.1 completed

The [normal-dispatch qualification record](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g1-span-qualification-20261209.json) covers the complete native application. Temporary device-unit bridges were used only for early checks during compilation; normal qualification uses the repository's own factory, resource planner and launch path.

Qualified Linux CUDA 13.0.88/SM120a C8 Q8V4 kernels split 512 physical threads into 256 loading threads and the original 256 math threads. Publication/retirement barriers protect two shared tiles. Producer/consumer register budgets are 48/208, with 128 entry registers, 16 KiB static shared memory, a 16-byte automatic frame and zero compiler spill loads/stores. Native block IDs, reductions, checkpoints and final fixups retain their original geometry. C1/C4 keep the selected prototype's typed loads; C2, other formats/ratios/nonresumed paths and unqualified builds retain the original factory. New source files preserve HIP/MUSA exclusions.

All 92 independent profiles match 276 frozen snapshots, including complete canonical state-ID maps and output. Both conversion policies and mask forms cover short tails, long waves and wide queries; prepared-F16 controls use256 queries. All 22 positive device-sanitizer processes pass. Deliberately reusing one shared bank too early produces actual racecheck errors, proving the synchronization check detects its intended defect.

Four-slot target, three-slot MTP and cached single-source model controls preserve all 256 output IDs per slot and draft counters; the cached three-slot setup also matches all 768 tokens. Existing D256 GQA6/GQA8 page tests, compiled-format/shared-instance checks and prepared-pipeline admission pass. Seven sampled native/fallback kernels have identical machine instructions and encodings to the frozen reference. An unscored Nsight capture confirms 400 normal role launches with 512 threads. Throughput retention is still pending; no speed claim follows from these correctness checks.

## G1.2 completed

The [resource admission record](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g1-resources-20261209.json) adds a self-contained encoded-span test through normal dispatch. The required shared-memory total is 100,136 bytes: 83,752 dynamic bytes including descriptors plus the 16,384-byte static bank. A limit one byte smaller rejects the request without changing caller requirements, output or scratch. Retrying at the exact total reproduces every output/state byte and restores the original device limit. All 15 assertions pass; the independent native parent fails the intended missing-bank assertion. The kernel library remains identical to G1.1, and performance qualification remains open.

## G1.3 completed

The [performance receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g1-span-performance-20261209.json) and [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g1-span-performance-20261209.csv) repeat the original matched protocol: Gemma Q3_K_S, Q8 assistant MTP3, Q8V4, projector loaded, compact rollback, four configured slots, 256K combined budget and 2,464 MiB arena. Each fresh native/prototype/normal process generates 512 tokens per slot at temperature 1, seed 1234, top-k 20 and top-p 0.95. The common decode window is 32-480. There are no warmups, reverse-order runs, successful timing retries, GPU co-tenants or native toolchain jobs during scoring.

| Workload | Native aggregate tokens/s | Retained prototype | Normal implementation | Normal vs native |
| --- | ---: | ---: | ---: | ---: |
| Single 8K | 69.53 | 69.43 | 69.43 | -0.15% |
| Single 64K | 37.26 | 37.59 | 37.56 | +0.81% |
| Three x 21,845 | 26.56 | 30.96 | 31.76 | +19.57% |
| Four x 16K | 40.55 | 47.15 | 48.35 | +19.21% |

Every point preserves all output IDs and draft counts, passes the 97% native floor and retains at least 97% of the selected prototype. The normal multi-slot path improves the prototype by 2.58% and 2.53%. This closes G1, including its normal-dispatch and resource gates. These controls attribute the span change within identical workloads; they do not establish a complete cross-cohort scaling curve. G2-G6 remain open.

## G2.1 completed

The [page-factory receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g2-page-factory-20261209.json) enables qualified D512/GQA8/Q8V4 C1/C2/C4/C8 pages through normal factory and launch selection. The original D256 factory symbol and small-query gate remain. Preparation publishes a head-dimension family only after all eligible geometries and both policies load; injected failure on the second attribute cannot reuse D256 readiness and retries correctly.

Independent native-span row loads match 120 page-load tiles bit-for-bit across both feature halves, reordered/crossed pages, missing/window/tail rows, independently padded K/V token/head strides and conversion flags. Those existing low-level primitives were characterized before the factory changed. Normal attention then matches all 276 frozen snapshots across 92 profiles. Every eligible whole-layer encoded call must execute pages; bounded and prepared requests prove untouched rejection and native continuation. D256 GQA6/GQA8 page and G1 resource guards pass.

The shared role policy now depends on its generic CUDA primitives rather than the span reader, allowing page reuse without duplicating attention math. All eight new page specializations compile with zero spills and a 16-byte automatic frame. C8 retains 128 entry registers and 16 KiB static shared memory; its native dynamic region is 83,584 bytes, totaling 99,968. Compact-mask admission uses the original physical bounds for validation and a separate logical mask for native classification. Reader-level adoption, sanitizers, real small-query dispatch and performance remain G2.2/G2.3 work.

## G2.2 completed

The [reader qualification record](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g2-reader-20261209.json) extends the existing aggregate-reader fixtures to D512. Eligible calls require one full native grid and no intermediate gather. Two-slot target-only C2, three/four-slot, compact masks and sparse single-source cases match the native output. Delayed producers, append/rewind, ownership revocation and unavailable-extension fallback pass without changing host histories. The existing D256 multi-format reader and single-source controls pass as well.

Small-query admission preserves D256/GQA6 vector attention for one/two queries and independently admits native D512/GQA8 C1/C2 MMA. The independent G1 backend fails the intended missing-D512 admission check. All 92 page/checkpoint profiles still match the 276 frozen snapshots after adding same-generation one-byte-short metadata tests. Rejected calls preserve receipt, output, native workspace and metadata.

Unscored model captures retain every 256-token output and draft count. Two-slot target-only records 539 C2 page launches with 68 blocks. Three-slot 64K MTP output/counters match, but Nsight failed during raw-event string processing; its partial trace counts and timings are discarded and recapture remains open. Cached single continuation records C4 pages, with all 768 setup tokens and counters also exact; it is not evidence of model-level C1 acceleration. Other operators in the target-only model still gather KV, so total-model gather elimination is not claimed. These are dispatch and numerical receipts; page sanitizers and scored retention remain G2.3. Production was restored to its original image/configuration after each isolated block.

## G2.3a completed

The [build-gate record](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g2-build-gates-20261209.json) catches a configuration regression before performance qualification. CMake defines disabled FA pairs with value 0; the new factories tested only whether the Q8V4 macro existed. Their guards now require its enabled value and enabled Flash Attention. Both disabled-pair and FA-disabled builds fail the independent parent check and pass after the fix, including default tests driven by backend compile definitions. No device is initialized.

The ordinary CMake test passes with devices hidden, and a real FA-disabled configuration compiles its test object with the expected backend flags. All 14 enabled page/span/typed variants retain identical machine instructions and encodings to the previously qualified application. This does not close model throughput or broader architecture qualification; their binary/module identities and evidence remain separately pinned.

## G2.3b completed

The [device qualification record](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g2-device-qualification-20261209.json) adds four shared-row profiles and 12 frozen output/checkpoint snapshots. Separate processes using the unoptimized native CUDA backend match every new snapshot. Logical positions and masks stay unchanged when multiple positions refer to the same physical data. The 120 primitive bit pairs now include repeated physical rows alongside page crossings, holes, tails and independent K/V strides.

All 50 positive sanitizer processes pass, including C1/C2, wide queries, long waves, both mask/conversion policies, two through four sources, sparse single requests and lifecycle transitions. Lifecycle race/sync instrumentation targets attention and gather kernels while the unchanged artificial producer-delay GEMMs execute normally; memory checking covers all kernels. A deliberately reused shared bank produces actual `role_pages` race reports under the same filters, proving the check observes the changed kernel. The interrupted unfiltered delay-heavy run and the first fault module's separate-runtime preparation failure remain excluded setup/instrumentation attempts.

The final guarded build preserves all 14 optimized kernel instruction streams, and its positive resource/admission/frozen controls pass. The full-process model profile hit a CUDA-graph instantiation OOM at the fixed arena; this is retained as an unresolved instrumented-model failure. G2.3c will compare unprofiled native/span/page/combined controls with the arena unchanged before accepting throughput or complete attribution. Production was restored after the isolated qualification blocks.

## G2.3c completed

The [matched performance record](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g2-performance-20261209.json) and [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g2-performance-20261209.csv) retain 16 fresh graphs-on measurements at the original 2,464 MiB arena, 256K combined budget and four configured slots. Every request generates 512 temperature-1 tokens with the original sampler and 32-480 common decode window. All output IDs/draft counts match; every native/prototype retention floor passes without warmups, reverse-order runs or successful timing retries.

| Workload | Native aggregate tokens/s | Normal combined | Change |
| --- | ---: | ---: | ---: |
| Single 8K, MTP3 | 68.94 | 69.09 | +0.22% |
| Single 64K, MTP3 | 37.26 | 37.46 | +0.54% |
| Two x 32K, target only | 14.32 | 51.83 | +261.92% |
| Two x 32K, MTP3 | 16.96 | 35.46 | +109.09% |
| Three x 21,845, MTP3 | 26.56 | 58.51 | +120.31% |
| Four x 16K, MTP3 | 40.59 | 86.10 | +112.10% |

The three-slot four-way comparison is native 26.56, span-only 31.70, page-only 55.22 and combined 58.51. Retained prototypes measure 58.12/85.47 for three/four requests; the normal implementation retains both. Singles use dataset A and parallel runs use AB/ABC/ABCD, so this is matched optimization attribution rather than complete cohort scaling. The two-slot MTP3 rate remains below the single-64K A sample. Whole-request acceptance is 35.9%/58.4%/77.9% for two/three/four requests; it is not an aligned per-window cost attribution.

The same page-only/combined workloads finish unprofiled at the unchanged arena, separating their successful runtime controls from the failed full-process Nsight graph capture. Two new [operator-focused profiles](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g2-operator-profile-20261209.json) disable graphs explicitly, preserve all 512 IDs/draft counts against graphs-on native controls, and contain 129,738/114,971 kernel executions without processing errors. Their timings are diagnostic rather than production throughput.

The two-slot trace contains 23,130 D512 runtime waves, using 4-8 blocks and 1,851 ms, against 300 role-page launches using 68 blocks and 344 ms. Native SWA plus conversions is secondary in this sample. Code inspection finds committed-read admission bypassing enqueue attention and sequence initialization restricted to layer 0. G4 already depends on G2 and is prioritized next for a frozen-layer read path with existing ownership/readiness checks. G3 coverage remains open; these samples do not justify forcing a SWA kernel. Production's original image/configuration was restored after both benchmark and profiling blocks.

## G4.0 completed

The [committed-read record](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-committed-read-20261209.json) and [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-committed-read-20261209.csv) reuse the existing read-only frame intent. A committed read preserves its admitted placement, prepares only its owning layer and uses aggregate page execution. It cannot publish tentative rows or train target-copy feedback. Consumer/source waits and the source ticket remain until reader retirement; no CUDA math kernel, KV bank or host-history layout changes.

The focused parent test fails on valid committed layer 1 because no page grid executes. The implementation passes C1/C2/C4/C8, compact/sparse/shared-layout, revoked-after-priming, unready native fallback and changed-mirror-epoch checks. Six focused CUDA sanitizer processes and six CPU ownership/session/group controls pass. Graphs-on real-model output preserves all IDs/draft counts, including repeated target/read-only/target transitions.

| Workload, MTP3 | G2 aggregate tokens/s | Committed-read transport | Change |
| --- | ---: | ---: | ---: |
| Two x 32K | 35.46 | 72.68 | +104.97% |
| Three x 21,845 | 58.51 | 100.53 | +71.83% |
| Four x 16K | 86.10 | 139.94 | +62.54% |
| Single 8K | 69.09 | 69.68 | +0.86% |
| Single 64K | 37.46 | 38.87 | +3.76% |

These five fresh candidate measurements reuse the frozen successful G2 baselines at the same 2,464 MiB arena, sampler and 512-output protocol. Every point preserves all IDs/draft counts and passes the 97% floor. A separate graph-disabled trace confirms 23,130 small D512 waves become 90 C2 page launches with the original 68-block grid; summed committed-read kernel time drops from 1,851 to 102 ms in that diagnostic interval. Those instrumented times are distinct from the graphs-on throughput above. Broader G3/G4.1-G6 qualification remains open, and production was restored using its original image/configuration.

## G3.1 completed

The [native SWA receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g3-native-swa-20261209.json) freezes 64 profiles at Gemma's actual attention scale of 1.0, D256, 32 query heads, 16 KV heads and a 1,024-token visible window. A clean native capture, independent fresh-process replay and current-build comparison preserve every output byte. Each profile also runs twice to catch graph/buffer-lifetime errors. The existing non-Gemma fixture keeps its original scale and layout.

Query boundaries cover vector and C4/C8/C16/C32 native choices, including partially filled tiles. Independent two-/three-/four-source masks, windows crossing 256-row boundaries, a 65,536-row sparse projection and token-major padding preserve native coordinates. An earlier supplementary scale-1/16 trace proves actual dispatch geometry, including native C16/C32 at 140 blocks; it is not the scale-1.0 numerical reference or a throughput score.

The valid post-G4 two-slot model diagnostic spends 34.97 ms in 1,500 native SWA C8 launches and 56.50 ms in their Q8/Q4 conversions. Small-query vector execution remains native. SWA uses separate bounded storage; the synthetic logical projections do not justify allocating full-context SWA histories. Continuation admission still ends at C8, so wider page factories cannot be added without matching layout, quote and checkpoint work. G3.2/G3.3 remain open while a complete-cost loading experiment determines whether further SWA admission is worthwhile.

## G3.2a completed

The [resident SWA record](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g3-resident-swa-20261209.json) selects direct encoded reads from the existing bounded GPU allocation. This avoids both page-map overhead and the temporary full FP16 K/V projections. The native MMA body, query tiles, grid, partition order and fixup remain; C4/C8/C16 variants compile with zero spill loads/stores and a 16-byte automatic frame. Queries 1/2 retain native vector execution, and C32 retains its original native implementation. No continuation-layout widening or new KV bank is introduced.

The first narrow gate required a 1K operator hint, but production graphs carry zero. A failing actual-metadata test caught that missing admission; the initial native-fallback timing is explicitly excluded from acceleration claims. The retained build passes 80 zero-hint window/dense/noncausal profiles against independent native capture/replay, 64 bound-hint regressions, all three CUDA sanitizers and unsupported-allocation guards. A separate initialization RED/GREEN proves all six query/layout variants prepare before first use. Sixteen existing kernel functions retain identical instructions and encodings; disabled-pair/FA and CPU controls pass.

A valid graph-disabled two 4K model trace proves 1,400 real SWA encoded launches, zero remaining SWA FP16 conversion kernels in the sampled interval, and exact 1,024 output tokens/draft counters. It records no CUDA runtime allocation/free calls in that interval; driver allocation APIs were not collected. This diagnostic is separate from throughput scoring.

| Matched workload | G4 tokens/s | With direct SWA reads | Change |
| --- | ---: | ---: | ---: |
| Two x 32K | 72.68 | 74.72 | +2.80% |
| Three x 21,845 | 100.53 | 106.11 | +5.55% |
| Four x 16K | 139.94 | 151.53 | +8.28% |
| Single 8K | 69.68 | 70.41 | +1.05% |
| Single 64K | 38.87 | 39.28 | +1.07% |

All five use the frozen 512-token, temperature-1, common 32-480 window, 2,464 MiB arena and four-configured-slot protocol. Every output ID and draft counter matches its cohort's successful G4 reference; every point passes the 97% floor without warmups or successful timing retries. These pairs isolate the change within each workload. They do not close matched serial cohort averages, all-context scaling, broader G3 visibility/asymmetry or G4.1-G6 qualification.

## G4.1a completed

The [capacity receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-capacity-20261209.json) confirms the existing boundary without changing production code. An eight-page nonresident tail fits the shared ring exactly and uses one original page-attention grid without gathering. A nine-page tail falls back to native continuation. The resident 39 pages are counted separately from that demand.

Both histories run with C2/C4/C8 queries, dense/compact masks and interleaved or hole-bearing columns. All 24 profiles preserve independent native final-output bytes, original-grid receipts, placement/feedback invariants, canaries, reader retirement and mirror revocation. Normal execution passes 4,899 assertions; memory, race and synchronization checks pass without errors or hazards. The backend binary is identical to G3.2a. Broader producer, wrap, mixed-layer, lifecycle and long-context qualification remains open.

## G4.3a completed

The [many-source receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-many-sources-20261209.json) qualifies five and nine independent short histories, with 20, 36, 40 and 72 query rows. Page execution preserves the original native block grid and output bytes; replay inside a layer sequence retains valid native fallback. Compact masks and interleaved/holey coordinates preserve source identity and visibility.

All 16 profiles pass 2,292 assertions and all three CUDA sanitizers. The backend remains identical to G3.2a. This verifies the reader/kernel source-count handling independently of physical thread count; it does not establish that nine loaded-model requests fit the card. Many-source streaming, changing cohorts/phases and larger configured-server qualification remain open.

## G5.2a completed

The [seed parity receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-parity-seed-20261209.json) compares a fresh SWE-A request across configured-one/two/three/four servers at the same 2,464 MiB arena. Six new configured-one/two/three runs reuse the two successful configured-four controls. Every prompt hash, all 512 output tokens and draft counters match. There are no warmups or successful timing retries.

| Context | Configured 1 | Configured 2 | Configured 3 | Configured 4 | Largest gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8K | 70.79 | 70.58 | 70.51 | 70.41 | 0.53% |
| 64K | 39.79 | 39.30 | 39.23 | 39.28 | 1.42% |

All six comparisons pass the 97% floor. The backend is unchanged. This closes the two fresh-context controls only; the full context grid, cached/post-parallel sparse continuations, other modes/formats/models and own fitted maxima remain open.

## G4.1b completed

The [single-source capacity receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-single-capacity-20261209.json) adds C1/C4/C8 boundary controls. An 18-page resident prefix and eight-page ring cover a 26-page history exactly; a 27-page history retains native continuation. Contiguous single-source attention keeps its original native route, while nonidentity exact-fit views use one original-grid page call without gathering.

All 36 dense/compact, leading-gap, scattered and permuted profiles match independent native final-output bytes. The 3,044 normal assertions and all three CUDA sanitizers pass, including policy, canary, retirement and mirror checks. The backend is unchanged. Combined with G4.1a, the admitted D512 C1/C2/C4/C8 capacity boundaries are qualified; broader producer, wrap, mixed-layer and lifecycle requirements remain open.

## G5.3a completed

The [Qwen regression receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-qwen-regressions-20261209.json) compares the immutable current-V3 baseline with the retained build using production Qwen IQ4_XS weights, a loaded vision projector, Q8V4, compact rollback and a common 2,292 MiB arena. Eight fresh pairs cover target-only, MTP3, DFlash7 and DFlash7+K4V. Every one of the 8,704 output tokens per variant, draft counter, integer timing count and prompt hash matches.

| Mode/workload | Baseline tokens/s | Retained build | Change |
| --- | ---: | ---: | ---: |
| Target, two x 4K | 77.76 | 77.74 | -0.03% |
| Target, two x 32K | 39.05 | 40.46 | +3.60% |
| MTP3, single 8K | 111.78 | 111.77 | -0.01% |
| MTP3, two x 32K | 127.54 | 128.63 | +0.86% |
| DFlash7, single 64K | 79.56 | 79.64 | +0.10% |
| DFlash7, four x 16K | 216.55 | 217.37 | +0.38% |
| DFlash7+K4V, single 8K | 143.10 | 143.35 | +0.18% |
| DFlash7+K4V, four x 16K | 217.89 | 218.00 | +0.05% |

All points pass the 97% floor without warmups or successful timing retries. K4V accepts 171 copied tokens in the single-request case and 614 across the four-request case; neural prediction also executes, and both route-counter sets match the baseline. Current-build D256 GQA6/GQA8 page/native/checkpoint and sparse single/group-reader controls pass for Q8V4, Q8V8 and Q4V4.

The baseline is this fork's current-V3 implementation, not upstream stock llama.cpp. The real-model pairs use Q8V4 and fresh text requests; vision execution, cached/post-parallel sparse model continuations, own fitted maxima and the complete context/format matrix remain open.

## G6.1a completed

The [fallback compilation receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-swa-fallback-compilation-20261209.json) covers SM75/80/89/90/120 using CUDA13.0.88 and the actual optimized, all-FA-pair build definitions. With the qualified SWA macro absent, all five objects retain their host fallback entry points without emitting the new resident SWA kernel or referencing its operator attribute initialization. Production code and the qualified SM120a device build are unchanged.

These are compiler-only checks. They establish neither numerical correctness nor zero spilling or performance on physical older GPUs. CUDA13 cannot target P100/V100; another toolchain, Windows checks and broader format/device qualification remain open.

## G6.3a completed

The [cohort planner receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-cohort-plan-20261209.json) adds `--cohort-references` to the reproducible sweep. It schedules each parallel cohort's serial members at both per-request and aggregate history, including C/D runs that the previous planner referenced without scheduling. Natural token availability caps the common aggregate endpoint after native tokenization; histories are never padded or repeated.

All 29 sweep/prefix tests pass, including the parent RED cases, missing-data rejection, correct arithmetic means, finite-bank endpoints, unchanged default grid/identity and a tracked-only checkout. Comparisons retain exact input case IDs in JSON/CSV and are reported only when complete. This is planner qualification; real GPU sweeps and the remaining G6 figures/release matrix are open.

## G4.2a completed

The [long-history decision receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-long-decision-20261209.json) covers four 64,768-token histories and 512 outputs each at the common 2,464 MiB arena. A forwarding-only callback probe preserves every one of the2,048 output IDs and all draft counters. Its short validation control also preserves all 1,024 IDs.

All fragmented 16-query full-attention operations occur at the initial 259,072-token extent. Once histories grow, all 1,850 observed 16-query operations use one page submission each with the original 70-block grid. The mixed initial/later 6.44-wave average therefore does not represent steady-decode fragmentation. Query count alone is not a phase marker; the record makes no exact phase-boundary or GPU-time claim.

The large Nsight trace could not be imported within available memory and is excluded. The validated host receipts support retaining the existing whole-page/native-continuation policy rather than adding bounded D512 pages now. Existing independent native checkpoint and constrained-capacity tests retain fallback coverage. Final long-context serial/parallel throughput and broader lifecycle gates remain open.

## G6.3b completed

The [figure/output receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-cohort-plots-20261209.json) adds both matched context views with aligned draft-acceptance panels. Solid curves show the selected-slot rate; lighter dashed curves show that cohort's serial mean at the same aggregate or per-request history. Acceptance uses summed accepted/proposed counts rather than averaging request percentages, and target-only has no fabricated acceptance value.

The new RED case and all 30 sweep/prefix tests pass. A tracked-only checkout renders both extra views for all four modes, and a labeled synthetic layout was visually inspected. JSON/CSV retain acceptance and exact reference IDs; missing comparisons stay absent and incomplete figures are labeled. Real GPU sweeps and the remaining pointwise performance/lifecycle/release gates remain open.

## G3.2b completed

The [storage/shared-read receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g3-swa-lifecycle-20261209.json) reuses the same bounded 2,048-row allocation and graph at six logical frontiers from 4K through positions beyond 64K. Two readers share the encoded rows while one reads an older frontier. Both padded/contiguous policies, aligned nonzero offsets, causal/noncausal masks, native small-query reads and all accelerated query tiles are covered.

All 384 reader outputs match independent native capture/replay bytes. Repeated execution is exact, poisoning invisible rows leaves output unchanged, and mutating a visible value changes it. All 32 profiles pass memcheck, racecheck and synccheck with no kernel filters or hazards. The CUDA backend is unchanged, so this adds numerical/lifetime qualification without retiming successful performance controls.

The fixture orders host updates before readers. It does not replace real host-cache pruning,vision or changing-server-cohort qualification, and it introduces no wider GQA2 continuation geometry.

## G5.1a completed

The [two-slot attribution receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-attribution-20261209.json) fills the missing span/page controls while reusing successful native/combined references. All rates use the common 2,464 MiB arena, two 32K natural prefixes, 512 outputs each and the temperature-1 common middle window. Every output ID, draft counter and integer timing count matches.

| Mode | Native | Span only | Page only | Combined kernels | Committed transport | Retained build |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Target | 14.32 | 14.33 | 51.64 | 51.83 | Not measured | 51.61 |
| MTP3 | 16.96 | 19.68 | 34.61 | 35.46 | 72.68 | 74.72 |

The target-only C2 span change stays near native throughput; pages supply its measured gain. MTP3 benefits from both kernel changes,with additional gains from committed-read transport and resident SWA. The latter additions are kept separate from the kernel ablation. Both retained points pass the 97% floor. These are matched implementation comparisons,not complete serial/cohort scaling curves; asymmetric and all-context gates remain open.

## G4.3b completed

The [cached model receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-cached-model-20261209.json) compares current-V3 and retained builds through three parallel 8K SWE requests followed by A's cached continuation in slot 3. Both executions deliver 512 outputs per request under the same temperature-1 sampler and common 2,464 MiB arena.

All 2,048 output IDs, draft counters, integer timing counts and prompt hashes match. The 8704-token continuation uses 8703 cached tokens and actual single-selected-slot decode. This qualifies a nonzero logical slot after parallel execution; it does not claim configured-one performance parity or close cancellation and the remaining lifecycle matrix.

## G4.3c completed

The [vision/cohort receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-vision-cohorts-20261209.json) runs one text request, three image requests, two text requests and a final request in reused slot 3. Target-only and MTP3 both follow the 1/3/2/1 selected-cohort sequence in one server lifetime, with CUDA graphs enabled and the common 2,464 MiB arena.

All 7,168 output token IDs per build, draft counts, integer timing counts and prompt hashes match current-V3. Each mode performs three actual image encodings: the 128px source is normalized to 768px and produces 256 image tokens. Positive weight/compute receipts and zero remaining vision grants prove the encoder executed and returned the phase arena.

This is greedy numerical/lifecycle qualification, not a vision-speed or maximum-image-budget benchmark. Other image geometries, cancellation,prefill admission and the complete context/format performance gates remain open.

## G5.1b completed

The [asymmetric receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-asymmetric-20261209.json) uses the same 512-output, temperature-1,common 32-480 window and 2,464 MiB arena protocol. Every output ID, draft count, integer timing count and prompt hash matches the native reference.

| Histories | Mode | Native tokens/s | Retained | Change |
| --- | --- | ---: | ---: | ---: |
| 32K+96K | Target | 8.34 | 20.14 | +141.41% |
| 32K+96K | MTP3 | 13.91 | 44.26 | +218.21% |
| 1K+128K | Target | 13.99 | 19.91 | +42.36% |
| 1K+128K | MTP3 | 23.03 | 40.28 | +74.95% |
| 32K+32K+64K | Target | 11.68 | 26.94 | +130.59% |
| 32K+32K+64K | MTP3 | 16.84 | 51.52 | +205.96% |

All six pairs pass the 97% floor without warmups or successful timing retries. The target-only layout effect cannot be explained by draft acceptance; the improvement is consistent with removing gathers for interleaved native histories. MTP comparisons across different histories retain their whole-response acceptance counters and should not be interpreted as a slot-count-only experiment. Full-grid serial/cohort and parity qualification remains open.

## G6.1b completed

The [format qualification receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-format-qualification-20261209.json) covers Q8V4, Q8V8 and Q4V4 with Gemma's actual attention scale. All 180 full-attention profiles match independent native capture/replay across 540 checkpoint/output snapshots. All 96 SWA profiles and 36 committed reader profiles pass, including unchanged allocation sizes for the native fallback formats.

The actual-scale extension requires 60 positive Q8V4 page executions across dense/compact masks; complete native grids, intermediate state IDs/partials and final output remain exact. Unsupported pairs reject page admission without output mutation. All memcheck, racecheck and synccheck processes pass, including the full reader/SWA matrices and explicit full-attention/page subsets.

Q8V4 retains the measured acceleration. Q8V8/Q4V4 retain native execution; these operator passes do not establish their full-model performance or every feature combination. The receipt includes a public-source compile/link recipe for independent replay without new CUDA unit-helper imports. No production backend code changes, retiming of successful controls or cross-platform device claims are introduced.

## G5.2b completed

The [parity reproduction receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-parity-reproduction-20261209.json) adds `--slots 1 --configured-slots N` to the public sweep. It keeps one selected request in an explicitly configured larger server, uses unified KV where needed and validates the real server capacity and actual decode selection. Fitting probes the chosen selection in that configuration; run/prefix identities and figure footers retain the distinction.

All 33 sweep/prefix tests pass, including parent REDs for the missing option and incorrectly accepted selection. Omitting the option preserves the earlier grid/identity/fingerprint and the running benchmark protocol. This is tool qualification; the existing 8K/64K GPU seed gates remain separate from the full parity matrix, which is still open.

## G6.4a completed

The README now describes Gemma full-attention page reads, register redistribution and direct bounded local-KV loads. Its four matched target/MTP3 rows explicitly use temperature 1 and the common 2,464 MiB arena, with token/draft equality and separate attribution for kernel, transport and SWA improvements.

The text limits acceleration to qualified Linux/CUDA13.0.88/SM120a/Q8V4 builds and keeps Q8V8/Q4V4 native fallback and broader qualification limits explicit. It links numerical/device/model receipts and leaves the existing Qwen charts identified as Qwen measurements. Full-sweep figures, complete parity/lifecycle/platform checks and release closure remain open.

## G6.2 completed

The [qualification matrix](gemma4-grouped-decode-qualification.md) consolidates the build, format, operator, model, cache, vision, slot and regression scope. It separates native support from accelerated selection and from actual model/device/performance evidence, with direct links to receipts and explicit remaining gaps.

The matrix defines distinct matched temperature-1 controls, greedy cached-prefix cohort sweeps and common-arena configured-capacity parity checks. Completing this definition does not close unmeasured execution dimensions or the release gate. The README now links the concise matrix alongside the detailed progress ledger.

## G6.3c completed

At the user's request, the running sweep now uses the measured A/B mean as the target-only serial reference at each matching per-request and aggregate history. Across all 35 completed A/B context pairs, the maximum difference between datasets is 0.535% of their mean. Parallel target-only workloads remain AB/ABC/ABCD; MTP retains every matching serial cohort because draft acceptance depends on the workload. This choice reduces the complete plan from 282 to 245 executions, without claiming dataset-independent numerical outputs.

The [shared-reference receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-shared-target-reference-20261209.json) records the intentional interruption and plan revision. All 103 already completed records remain unchanged; unnecessary C/D records are retained as historical data and excluded from the active plan. The public `--target-serial-reference ab` option labels the actual baseline in figures and comparison records, preserves individual sample identities, and resumes only required missing samples. Both new tests failed before implementation; all 35 sweep tests now pass. GPU implementation and previously qualified timings are unchanged; full sweep and parity gates remain open.

## G6.3d measurements completed; parity is not qualified

The [full Q8V4 sweep receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-swe-q8v4-20261209.json) records 245 executions and 132 chart points for Gemma4-31B Q3_K_S, with target-only and matching Q8 MTP3. The public greedy cached-prefix protocol runs 512 outputs per request and measures the common 32-480 output window. Each configured path uses its own fitted arena at a 256K budget, with the 16 MiB graph reserve applied once. Vision weights are absent. Final natural aggregate histories reach 259,670 tokens, or 259,668 for four requests, rather than padding the D bank to a nominal 256 Ki-token input.

| Mode | Two-slot speedup | Three-slot speedup | Four-slot speedup |
| --- | --- | --- | --- |
| Target-only | 1.49-1.90x | 2.09-2.67x | 2.38-3.46x |
| MTP3 | 1.14-2.41x | 1.41-2.71x | 1.92-2.95x |

These are measured parallel rates divided by serial means at the same aggregate history, not before/after kernel gains. Target-only shares the measured A/B mean; MTP uses its matching cohort. Every raw stream checksum, all 245 scores and all 132 reference comparisons were checked again without inference reruns. [Comparison CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-swe-q8v4-20261209-comparisons.csv) retains rates, acceptance and exact reference IDs; [point CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-swe-q8v4-20261209-points.csv) retains the plot data.

The separate configuration-parity grid has not passed. Its completed target-only portion found output differences in 150 of 192 matched comparisons and 41 cases below the 97% throughput floor, with worst retention 86.0%. Prompt hashes and sampling settings match. Capacities two/three/four agree with each other; capacity one restores different cached-prefix boundaries. That is a diagnostic lead, not a proven explanation or reason to waive the failures. MTP parity and original-versus-retained prefix controls remain in progress or queued. G5/G6 release closure and README promotion remain open.

## G5.2c diagnostic completed; the parity fix remains open

All 512 configured-capacity executions have finished. The [triage receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-parity-triage-20261209.json) verifies every raw checksum and all 384 matched input/sampler pairs. Target-only has 150 output-token differences and 41 throughput misses across 192 comparisons; worst retention is 86.0%. MTP3 has 138 output-token differences, 162 draft/output-count differences and 147 throughput misses; worst retention is 58.8%. These categories overlap. No failed point is waived, and a completed request is not reported as a parity pass.

The original current-V3 native implementation and the retained build were compared at configured-one/two, common 2,464 MiB, target-only Q8V4, no vision, and 8K-fresh followed by 16K-cached SWE-A/B prefixes. All eight original-versus-retained request pairs match all 512 output IDs. Both implementations reproduce the configured-one/two difference at the cached 16K point. This rules out the new kernels as the source of that reduced difference; it does not qualify every longer context or MTP case.

A separate verbosity trace confirms both paths save checkpoints at 7,936 and 8,188 tokens. The next natural prompt shares 8,187 tokens: grouped request preparation skips the 8,188 checkpoint because its token count exceeds the common prefix, while the serial path can restore it and remove one token. The grouped path therefore replays from 7,936. Safe prefix restoration is the next TDD target. Fresh 136K target-only and 128K MTP controls are running separately to isolate execution overhead; different MTP outputs/draft acceptance mean the full 41% observed slowdown is not yet an isolated kernel cost.

No production checkpoint policy, kernel or memory layout has been changed by this diagnostic subphase. G5.2d, complete parity and release closure remain open.

## G5.2d.1 fresh controls completed; execution overhead remains

The [fresh-control receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-fresh-peak-controls-20261209.json) and [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-fresh-peak-controls-20261209.csv) remove cached-prefix replay from the two worst-point comparisons. Both capacities start with zero cached tokens and use identical SWE-A input IDs, greedy sampling, 512 outputs and the common 32-480 window. Every output token and draft count matches across configured-one/two, and all raw checksums and scores were verified without inference reruns.

| Mode/context | Common arena | Configured one | Configured two | Retention |
| --- | --- | --- | --- | --- |
| Target-only, 136K | 2,950 MiB | 13.40 tok/s | 11.52 tok/s | 85.95% |
| MTP3, 128K | 2,472 MiB | 24.70 tok/s | 22.01 tok/s | 89.12% |

MTP proposals/acceptances match at 579/317 in both fresh runs. Both modes remain below the required 97% floor. The independent attention/transfer census is the next performance diagnostic; no production kernel or memory policy was changed here.

Fresh configured-one outputs also match the previous cached configured-two outputs at both contexts, while differing from cached configured-one. The earlier 41% MTP comparison therefore includes different generated work and draft acceptance. The cached boundary difference remains an investigation lead, but matching legacy cached output is not assumed to establish correctness. A separate pre-sampling probability control will help distinguish numerical drift from a state-restoration defect before selecting a TDD fix.

## G5.2d.2 upstream prefix calibration completed

An unmodified build of common upstream base `10a60cf303566e10d6a7a2774c17d2085503d87b` was qualified independently of the Oceanus native-kernel baseline. All 3,765 tracked source blobs match the commit. The build uses CUDA 13.0.88, GCC 13, SM120a and all Flash Attention quantizations; the unused Web UI is disabled through CMake. The [control receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-upstream-prefix-control-20261209.json) pins the resulting CUDA library and all nine raw request hashes.

The no-arena native reference runs an 8K setup, a 16K cached continuation and a 16K fresh request, with 64 greedy outputs and pre-sampling top-eight probabilities. Upstream itself diverges between cached and fresh execution at output index 32. Oceanus serial matches the upstream cached policy exactly, including every reported probability record. Oceanus fresh configured-one/two and grouped cached execution match upstream fresh execution exactly in the reduced control. Probability reporting also preserves the prior no-probability output IDs in each corresponding case.

At the first divergent step, upstream cached execution selects token 715 with log probability -0.31647, while fresh execution selects token 7674 with log probability -0.56108. This is a measured native replay difference, not a newly introduced page-kernel regression. It is not dismissed as an argmax tie or used to waive the full exact-output criterion. The native reference uses a 32K budget to fit this card; all prompts/outputs fit without shifting, and effective RoPE settings match. The result covers only the reported top-eight probabilities, SWE-A at 8K/16K and target-only mode, not arbitrary full-vocabulary or MTP trajectories.

The remaining fresh 14.05% target-only and 10.88% MTP execution gaps are a separate performance investigation. No checkpoint policy or production math was changed by this calibration.

## G5.2d.3 earlier-prefetch trial completed and rejected

The trial started copying complete old history pages into the existing ring at frame preparation, then adopted them at the first attention while separately fencing newly produced rows. It added no GPU storage or CUDA kernels. The unchanged implementation failed the new timing-contract assertion; the trial passed 15 D512 and 45 D256 profiles with 4,986 assertions, plus the full D512 memory check. Race checking of the artificial delayed producer was intentionally interrupted before completing a profile; synchronization checking was deferred when the measured benefit did not justify retaining the trial.

All three fresh model controls preserve every one of their 512 output IDs and draft counts. At 8K, throughput changes from 41.63 to 41.60 tok/s. At 136K, target-only changes from 11.52 to 11.57 tok/s, retaining only 86.32% of native serial speed. MTP3 at 128K changes from 22.01 to 22.05 tok/s, retaining 89.27%. These single matched executions do not establish a meaningful gain, and both long-context gates remain failed.

The [trial receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-eager-prefetch-trial-20261209.json) preserves raw hashes, the parent RED, test coverage and qualification limits. The private patch and immutable runtime remain available for follow-up, but their four source/test changes were reverted. The next experiment compares graph modes without profiler hooks; no optimization from this trial is shipped.

## G5.2d.4 uninstrumented graph-mode controls completed

At the unchanged 2,950 MiB arena and fresh 136K prompt, disabling CUDA graphs gives 13.38 tok/s with configured-one and 11.48 tok/s with configured-two/one active request. Every output ID and sampler setting matches the ordinary graph-enabled references, which measured 13.40 and 11.52 tok/s. The group retains only 85.79% of graph-disabled native throughput. Graph disabling does not recover the gap and is not retained as a workaround.

The [diagnostic receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-graph-mode-controls-20261209.json) also records the earlier bounded timeline, submission census and native prefetch ablation. The smaller-arena, instrumented timeline had shown the opposite relative speed; the uninstrumented control therefore rules out assigning that result directly to graph mode. Both paths submitted the same 630 full-attention calls in the separate 64-output census, and measured host mask/projection work was small. Removing native cross-token prefetch cost about 7% but also changed adaptive placement, so it is not an additive explanation of the full gap. Actual transfer bytes under ordinary graph-enabled execution remain the next diagnostic. No production inference source changes in this subphase.

## G5.2d.5 graph-enabled transfer census completed

A forwarding-only CUDA runtime observer counts successful host submissions without adding GPU events, allocations or kernels. It passes an independent CPU fake-backend calibration and an actual 8K GPU canary. Both fresh 136K controls preserve all 512 output IDs, prompt hashes and sampler settings; the client gate spans outputs 32..480 at the ordinary 2,950 MiB arena with CUDA graphs enabled.

Native submits 1,009.33 GiB of host-to-device payload in that window. Grouped execution submits 1,167.53 GiB, including registered KV batches: 15.67% more. Grouped execution also submits 384.79 GiB of device-to-device payload, absent from native and the 8K grouped canary. Conversely, grouped graph capture/instantiation occurs only 35 times versus 896 in native. These are submission counts and payloads, not completed DMA durations or exclusive contributions to wall time.

The [census receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-copy-census-20261209.json) preserves complete size histograms, checksums, calibration and scope limits. The additional large device copies are consistent with relocation scratch chunks, making accepted adaptive policy and relocation-call tracing the next testable lead. A separate original-V3 control will establish which behavior predates the new kernels. No inference source changes in this subphase; the single-active performance gate remains open.

## G5.2d.6 original V3 long-context controls completed

The original V3 kernels, with the qualified allocator prerequisite, measure 13.32 tok/s native and 11.52 tok/s grouped at the same fresh 136K prompt and 2,950 MiB arena. All 512 output IDs, counters, prompt hashes and sampler settings match across both configurations and their retained references. The retained results are 13.40 and 11.52 tok/s: 100.59% and 99.98% of the corresponding original speeds. There is no new grouped throughput regression at this measured point, and the original capacity gap is already about 13.5%.

The [paired reference receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-original-long-controls-20261209.json) pins the original and retained CUDA libraries and all four raw sample hashes. This establishes the origin of the gap without waiving the separate single-active 97% parity target or claiming all-context coverage. The original runtime includes its allocator prerequisite and is distinct from the unmodified upstream numerical reference.

## G5.2d.7 policy and relocation tracing completed

The CPU observer forwards policy and relocation calls unchanged and adds no GPU work. Its CPU calibration, 8K canary and both fresh 136K runs pass exact output checks. Native makes two proposals per forward; selecting the final quota and checking every successor confirms 9 applied changes in the 448-forward window. Grouped execution applies 112 changes, one every four forwards, confirmed by the same successor check and 112 successful relocation calls.

Grouped resident capacity drops from 273 to 161 pages per full-attention layer while its ring grows from 369 to 1,489 pages. Native settles at 266 resident pages and 453 ring pages. At 256 rows/page, grouped execution gives up 28K resident rows per layer despite adding only 448 output tokens. Its relocation calls move 192.40 GiB of logical ranges; the two scratch passes produce exactly all 384.79 GiB of observed device-to-device copies.

![Native versus grouped resident and ring quotas during single-active decode](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-policy-census-20261209.png)

Late grouped feedback repeatedly reports 4 complete-layer misses in 36 samples, with an estimated copy-busy ratio near 70%. That exceeds the 1% miss threshold below the 90% saturation guard, invoking the hard-deadline growth path repeatedly. The [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-policy-census-20261209.json) and [effective policy CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-policy-census-20261209.csv) establish the growth and relocation mechanism. They do not yet identify the particular late layer or show that more capacity can fix its deadline. The next diagnostic omits only the first eligible telemetry probe while preserving every DMA, acquisition wait and attention operation. No production policy change is shipped.

## G5.2d.8 startup-feedback ablation completed

The diagnostic omits only the first eligible complete-layer telemetry probe of each decode run. Its CPU calibration verifies that later probes and mandatory acquisition failures are still forwarded. In the full model, 511 of these probes are omitted and 4,088 later probes remain; every DMA, readiness wait, release and attention operation uses the original implementation.

All 512 output IDs, integer counts, prompt hashes and sampler settings match. Repartitions fall from 112 to 7 and the final quota stabilizes at 266 resident pages per layer with a 439-page ring. Submitted host-to-device payload falls from 1,167.53 to 991.73 GiB; device copies fall from 384.79 to 29.88 GiB. Observed diagnostic throughput rises to 13.43 tok/s, near the separate native 13.40 tok/s reference.

The [ablation receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-startup-feedback-ablation-20261209.json) establishes harmful startup-driven training at this measured point. The wrapper is not a product fix or a no-observer performance pass. The implementation must identify the cold-start state explicitly, keep later steady deadlines eligible, and pass functional RED/GREEN, numerical/lifetime checks and matched performance/regression controls.

## G5.2d.9 startup feedback source fix completed

The aggregate reader now distinguishes its initial old-history fill from steady prefetch deadlines. When the queue starts cold, the first successor deadline cannot be advanced ahead of that initial DMA by adding ring space, so it does not train capacity. Later deadlines remain eligible. A cold pipeline with only two full-attention layers has no steady deadline and disables upload-level fallback training too. The scalar sizing policy, native serial path, copy-ready waits and attention math remain unchanged; no slot-count limit, GPU buffer, stream, event or user flag is added.

The unchanged parent fails all twelve intended functional cases across D256/GQA6 and D512/GQA8, one/two/four logical sources, and two/four physical layers. Candidate tests pass 660 assertions, with six unfiltered memcheck/racecheck/synccheck runs. Existing relocation and revoked-storage tests pass another 3,911 assertions, confirming that steady misses still drive resizing and rejected storage does not execute moves. CPU defaults and no-device skip behavior pass; both modes are registered with CTest.

Without diagnostic hooks, fresh target-only 136K throughput improves from 11.52 to 13.44 tok/s, a 16.69% gain and 100.30% of the 13.40 tok/s native reference. All 512 tokens and counts match. The 8K resident canary remains within 0.8% of its prior speed. Gemma MTP3 at 128K remains 22.01 tok/s with identical 512 tokens and 579/317 draft counts; its 24.70 tok/s native parity target is still open.

All eight Qwen IQ4_XS + vision regression controls pass exact IDs and integer counters across target-only, MTP3, DFlash7 and DFlash7+K4V. They preserve 8,704 output tokens and retain at least 97.82% of their matched references. These DFlash/K4V rows are Qwen controls; Gemma uses its matching Q8 MTP assistant. The [source-fix receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-startup-feedback-fix-20261209.json) pins code/runtime hashes, raw samples and qualification limits. The CUDA binary remains unchanged. Broader context/cohort qualification and the independent MTP bottleneck continue.

## G5.2d.10 MTP read-only upload attribution completed

MTP3 at 128K has stable native/grouped quotas with no relocation traffic. Both paths verify four target rows per round. The grouped path submits about 12% more host-to-device payload than native, while outputs and all draft counts remain exact.

A forwarding-only observer attributes every registered KV upload to its reader operation. In the long window, 176 target rounds run 1,760 verification attention operations and 528 read-only draft operations. The same reader repeatedly borrows full-attention layer 9: each group of three has identical committed frontiers and uploads the same approximately 240 MiB KV range again. Read-only uploads total 124.01 GiB, with 82.67 GiB repeating payload beyond the first read.

The [census receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-mtp-readonly-census-20261209.json) separates this work from target verification and records the no-GPU-work instrumentation limits. The next TDD implementation will retain eligible immutable data in the existing ring, using explicit admission and generation/layout/ownership checks. These duplicate bytes are an optimization opportunity, not a measured cache speedup; MTP parity remains open.

## G5.2d.11 immutable borrowed ring reuse completed

The aggregate reader retains immutable shared-KV pages in its existing exclusive ring between completed borrowed reads. Admission is explicit and requires one physical cache role, which can contain any number of logical slots. Before reusing pages, the reader checks every source's identity, generation, mirror epoch and committed frontier, plus the layout revision. It revalidates the initial stamps after draining and synchronizing; mutable frames, opt-out, invalidation, fallback or failure retire reuse permission. A cached hit skips redundant uploads and their obsolete copy-event acquisition/release while retaining logical ownership and native attention. No GPU memory, kernel, stream, event or user option is added.

The frozen parent fails six intended functional checks across four test modes. The candidate passes 6,214 assertions: 426 single-source/invalidation assertions and 5,788 assertions across 72 multiple-source profiles. Those profiles include asymmetric two-slot histories, three/four histories, query counts through 16, dense/compact masks and interleaved native coordinates. Native output bits, canonical host bytes, arena canaries, invalidation and normal-copy fallback remain checked. All twelve unfiltered CUDA sanitizer processes pass, as do CPU defaults, four no-device skip modes and CPU-only configuration.

| Fresh single-active control | Before reuse | After reuse | Native configured-one | After/native |
| --- | ---: | ---: | ---: | ---: |
| Target-only 8K | 41.31 | 41.38 | Not rerun in this stage | - |
| Target-only 136K | 13.44 | 13.47 | 13.40 | 100.54% |
| MTP3 128K | 22.01 | 24.25 | 24.70 | 98.19% |

Rates are tokens/s, with identical common arenas, fresh SWE-A prefixes, greedy sampling, 512 outputs and the 32-480 scoring window. CUDA graphs are enabled; no observers, profilers, warmups or successful timing retries enter these measurements. All 512 output IDs/counts remain exact, including MTP's 579 generated/317 accepted drafts. MTP improves 10.18% and passes the 97% native floor at this previously failing point. Target-only remains unchanged within 0.3% of its startup-fix reference.

All eight Qwen IQ4_XS + vision/Q8V4/compact controls pass across target-only, MTP3, DFlash7 and DFlash7+K4V. They preserve 8,704 output IDs and integer counts against the frozen startup-fix implementation; worst retention is 99.67%. Production was restored to its original image and configuration. The [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-readonly-ring-reuse-20261209.json) pins runtime/source/test/log hashes and distinguishes these scoped checks from the still-open full parity, lifecycle, format/platform and release matrix. The [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-readonly-ring-reuse-20261209.csv) retains all three model measurements.

## G5.2d.12a native checkpoint prefix projection completed

The current unchanged server reproduces the cached boundary failure: after 8K setup, native restores a checkpoint and replays its final token, retaining 8,187 tokens; grouped execution skips that checkpoint and retains 7,936. The setup's 64 output tokens/top-eight probabilities match exactly, while the subsequent cached request differs. This is the independent parent RED for the restoration work.

The new bounded-cache primitive reuses native checkpoint parsing, window validation, suffix removal and serialization through unbound metadata. Encoded tensor payloads are read from validated host fragments; the helper accesses no GPU tensors and adds no device storage. It restores metadata on every return and publishes output only after complete success. Live owners, unsupported layouts and insufficient visible history reject safely.

Fourteen new projection assertions compare the complete serialized result against actual native restore-and-trim, and exercise malformed input, coordinate ambiguity, missing rows, output preservation and reuse after failure. The entire fixture passes 6,840 assertions, including 5,309 lifecycle assertions, under ordinary execution and all three unfiltered CUDA sanitizers. The [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-checkpoint-prefix-primitive-20261209.json) records source/runtime/log hashes and remaining host-sanitizer limits. Server selection is not changed yet; integration and complete parity remain open.

## G5.2d.12b safe grouped prefix restoration completed

Grouped requests can now use the checkpoint ending one token past a common prompt prefix when native local-window validation permits replay of that final token. Existing native parsing, prefix ownership, checkpoint loading and arena-bound local storage perform the restore; full row/column coordinates and the allocation cursor remain intact. Recurrent, owning-auxiliary and unsupported coordinate cases retain the earlier-checkpoint fallback. No GPU allocation, kernel, event, stream, checkpoint format or user flag is added.

The parent reuses 7,936 tokens at the 8K -> 16K boundary and differs from native output. The final source reuses native's 8,187 tokens, with all 64 output IDs and every reported top-eight pre-sampling probability exact. Independent native restore/remove/replay also matches every vocabulary logit in configured-two slot 0 and configured-four slot 3 for Q8V4, Q8V8 and Q4V4. The reference reserves one selected sequence's SWA capacity, matching the tested group; a larger native reservation changes wrap order and is not the same numerical fixture.

Each integration fixture passes 1,615 assertions, including 84 prefix/state/ownership assertions. A second functional RED exposed stray auxiliary-column metadata accepted before mutation; the final guard rejects it consistently with full restore. Host ASAN/UBSAN passes for all three KV pairs and the projection primitive; unfiltered full-model CUDA memory and synchronization checks pass too. An independent unchanged-backend probe identifies the default ASAN/CUDA address-space conflict; the recorded test-only `protect_shadow_gap=0` setting enables CUDA initialization while retaining host instrumentation. The invalid fallback-to-CPU run is retained and never counted as a pass.

Cached 64-token Gemma MTP controls match configured-one output/draft/cache counts at configured-two slot 0 and configured-four slot 3. Qwen IQ4_XS + vision retains the old 7,936-token recurrent fallback and exact IDs/counts for target-only, MTP3, DFlash7 and K4V. These are numerical integration controls, not throughput measurements. The [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-checkpoint-prefix-restore-20261209.json) records all profiles, hashes and qualification limits. Complete context-by-context parity and release closure remain open.

## G5.2d.12d live bounded headroom completed

Short identical-prompt retries exposed another pre-existing replay gap. Native can remove a suffix using older local rows still held in its allocated headroom. Group parking exported only the visible window, discarding those rows and forcing a checkpoint fallback: 8K/16K retries retained 8,188/16,380 tokens instead of native's 8,191/16,383. The 16K output IDs differed.

Single-selected nonrecurrent contexts now retain their existing local rows when coordinates are linear and every row has exclusive ownership. This uses native whole-cache export, adding no GPU buffer or serializer flag. The representation is marked only in process-local state. Public checkpoints canonicalize it to native visible-window bytes; version-3 export/import still round-trips the exact canonical data and coordinate arrays. Growing the selected cohort also canonicalizes retained states before restoring them. Unsupported recurrence, auxiliary histories and coordinates keep their previous fallback.

Current-prefix reuse validates the complete local window before trimming canonical history or advancing its namespace. Checkpoint fallback replays the final checkpoint token where supported. Both 64- and 512-token retry controls now match every native output ID and reported top-eight probability, including the case where live headroom is insufficient. Live removal/replay and single-to-two-source transitions match every native logit for slots 0/3 in all three KV pairs. All 19 ordinary/host-sanitized/device profiles pass; canonical wire round trips pass normal and host-sanitized checks too. Four-pattern cached Gemma MTP and all four Qwen mode controls preserve output IDs and integer counts.

The measured Q8V4 parked-state delta is 85,200,896 RAM bytes, about 81.25 MiB; authoritative full-history allocation and VRAM are unchanged. In one fresh 8K/64-output forwarding-observer control, total park time rises 243 -> 294 ms and activation time 199 -> 229 ms, about 81 ms combined. These include drains, serialization and preparation, and are separate from fixed-plan decode throughput. The [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-live-bounded-headroom-20261209.json) retains this cost, source/runtime/log hashes and qualification limits. Complete configured-capacity throughput and final release qualification remain open.

## G5.2d.13 cached MTP performance attribution completed

After the restoration fixes, all 32 configured-two SWE-A contexts preserve native output IDs and integer counts: 16,384 decoded tokens, with identical prompt, cache and draft work. Twenty points still miss the 97% throughput floor; the worst retains 93.76%. The sweep was deliberately interrupted at the completed A/B dataset boundary before recording a SWE-B timing. This is a controlled diagnostic pause, not an inference crash or a complete parity pass.

Two separate native/grouped diagnostic pairs reproduce the entire 14-request growing-prefix trajectory through 112K, keeping all 512 outputs per request exact. The forwarding API census records stable quotas and no relocation copies. Grouped uploads total about 219.75 GiB including registered batches, versus native's 217.80 GiB. Grouped resident/ring quotas are 225/251 pages versus native's 227/246. Repeated read-only uploads are already avoided; column validation alone is too small to explain the gap. Inclusive host timers include CUDA spin waits and cannot be summed as independent algorithm costs.

The graph-enabled GPU traces use the same 2,472 MiB arena, with a separate 32-96 output sample. Both paths execute exactly 208 full-attention main kernels, taking 468.52/468.89 ms. Recorded kernel unions are also effectively equal. Native/grouped copying lasts 673.08/692.85 ms, copy/compute overlap is 492.11/463.07 ms, and gaps with neither recorded activity last 103.79/144.00 ms. These are instrumented interval unions, not scored throughput or exclusive causal CPU shares. More host graph launches did not mean more attention-kernel launches.

The quote still selects approximately 16 MiB of encoded staging from configured capacity even when one source is selected. That discrepancy is the next parent-first TDD target; no speed gain is claimed before implementing and benchmarking it. The [census receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-cached-mtp-census-20261212.json) and [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-cached-mtp-census-20261212.csv) preserve the normal failures, exact raw identities, diagnostic runtimes and remaining limits. Production was restored after the captures.

## G5.2d.14a selected-source staging implementation completed

The existing grouped quote used configured slot capacity to choose approximately 16 MiB of encoded staging, even when only one source was selected. It now uses actual selected-source count. Multiple-selected requests retain the prior budget; native configured-one execution does not call this grouped quote. The parent arena size stays unchanged, so smaller staging returns space to KV placement rather than reducing total reserved VRAM.

The parent fails 12 intended quote assertions across Q8V4/Q8V8/Q4V4, configured capacities two/four, sparse slot IDs and query widths one/four. All 144 new quote assertions pass after the change, including unchanged two-source requirements and pending device storage. Six live-prefix/cohort profiles preserve every native vocabulary logit in slots 0/3 for all three KV pairs. CPU defaults and the full-model Q8V4 cohort synchronization check pass, with zero device errors. Earlier fixture setup failures are retained and excluded from the intended RED evidence.

For Gemma D512/four KV heads, one-source staging shrinks by 14.625 MiB at Q8V4, 14.875 MiB at Q8V8 and 15.1875 MiB at Q4V4. No kernel, stream, event or external CUDA allocation is added; the CUDA archive remains unchanged. The [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-selected-staging-20261212.json) pins the 11,389 executed normal assertions, runtime hashes, byte calculations and safety limits. Throughput has not yet been measured for this candidate; the gated common-arena performance matrix is the next subphase.

## G5.2d.14b.1 copy-submission alternatives investigated

The staging-only candidate preserves every native ID/count across 14 cached SWE-A points, but four still miss the 97% floor. At 112K it reaches 46.19 tok/s versus native's 49.04. This is only about 0.4% above its previous grouped measurement, and does not solve the gap. The run stops at the planned gate with all raw timings retained.

Two CUDA submission alternatives are rejected. Combining adjacent registered regions into one large transfer returns CUDA invalid argument in the isolated Q8V4 unit, so each DMA must retain its registration boundary. A separate copy-engine preference passes 17 ordinary/device profiles and unchanged native canaries, but reaches only about 45.99 tok/s at 112K, with three pointwise misses in its 14-point run. Both trials are reverted; neither reaches production. The retained boundary fixture verifies all three KV pairs, more than 64 fragments per operand, exact bytes/canaries and rejection before submission. Its normal, memory, race and synchronization runs pass.

A user-space CPU sampler then reproduces the same 14-request cached trajectory in native and grouped execution, keeping all outputs/counts exact. KV slot search has similar sampled cost in both paths. Grouped execution adds samples in registered batched-copy submission and reader/span setup; mask generation is not higher, and 4,032 projection checks take about 1.1 ms combined. Nested samples are not exclusive wall time, and opaque driver leaf labels are not interpreted as actual API calls. The next TDD target is explicit host-source readiness: committed histories can be distinguished from newly produced rows while keeping destination ordering and older-backend fallback intact. The [triage receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-copy-submission-triage-20261212.json) pins every failed measurement, trial and CPU capture. Full parity and release gates remain open.

## G5.2d.14c host-source ordering rejected; first-layer delay isolated

Explicit host-source readiness passes 39 pilot checks, including mixed committed/provisional dispatch, older-interface fallback, all three copy formats, full memory/synchronization coverage and scoped race checks. A real old-backend weighted request also preserves all 512 IDs/counts. Nevertheless, all 14 cached MTP points remain numerically exact while 112K reaches only about 45.88 tok/s against native's 49.04. The optional interface and relaxed source-access mode are reverted. The longer D512 many-source race matrix was held for a useful performance result and is deliberately not claimed as passed for this rejected candidate.

The retained many-registration regression test now checks all bytes, a trailing destination canary and rejection before submission for each of Q8V4/Q8V8/Q4V4 across more than 64 fragments per operand. All 61 assertions pass normally and under memory, race and synchronization checking with the unchanged retained CUDA backend.

Further analysis of the existing matched graph-enabled traces isolates a scheduling difference. Across 16 target forwards at 112K, native starts the first large historical KV copy about 4.9 ms before the first local-attention kernel. Grouped execution starts about 2.6 ms afterward, after the leading local layers, and reaches its first full-attention kernel roughly 3.9 ms later. These are instrumented ordering measurements at the common arena; the first copy is not the entire layer, and no speedup is promised from the subtraction alone. The [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-first-layer-scheduling-20261212.json) records the identification method, every forward, rejected candidate data and remaining limits. Moving the first transfer earlier with the existing ring/events is the next TDD target. Complete parity and release gates remain open.

## G5.2d.14d early grouped transfer and adoption qualified

The reader can start complete committed-history transfers before the leading target layers and before borrowed MTP computation, using its existing ring, prepared bank and events. Explicit owner permission, one actual source and one physical role limit the path. Native column validation remains in place, and provisional rows still wait for the producer. Sparse single-source layouts retain their normal coordinates.

Four functional parent failures establish the missing target/borrowed prefetch. Full ordinary, memory and synchronization matrices pass for D256/all three KV pairs and D512/Q8V4, together with existing immutable-cache controls. Reduced delayed-producer and complete borrowed-read race checks report zero hazards without kernel filters; the expensive full target race matrix was deliberately held and is not counted as passed. CPU defaults pass too. No GPU storage, stream, event or kernel is added.

Actual fresh 128K and cached 112K traces confirm every observed target prefetch is adopted. In the cached sample, all 16 target forwards adopt it, 16 borrowed reads prefetch and 32 reuse cached data. The first large historical copy starts about 4.49 ms before the first SWA attention, and first full attention starts about 2.59 ms afterward. These are instrumented ordering measurements, not scored speed.

The uninstrumented 14-point cached SWE-A prefix preserves all 7,168 IDs and integer counts. Thirteen points pass 97%, but 112K measures 46.05 tok/s versus native 49.04 (93.91%). The larger sweep pauses at that planned gate. The matched trace shows native/grouped first-borrowed copies starting 0.14/5.10 ms after the target's last full-attention kernel. Target-layer timing is now close to native; the first borrowed handoff remains a separate cost. G5.2d.14e will test retaining that completed data with explicit publication and physical-page proofs. The [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-first-layer-prefetch-20261212.json) and [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-first-layer-prefetch-20261212.csv) preserve every measurement and qualification limit. Full parity/release remains open, and production is restored unchanged.

## G5.2d.14e published target-to-assistant handoff completed

After a complete target frame, the owner can retain the final full-attention layer at its existing ring positions. The assistant can borrow those pages only after the same owner confirms the authoritative append publication. Source identity, generation, mirror epoch, layout, committed frontier and every retained page must match. A rotated physical ring origin preserves the original logical page order. Failed or incomplete frames, opt-out, changed metadata, unsupported roles and missing ownership use the existing upload path. The fast path currently requires one actual source and one physical cache role; configured slot capacity can be larger. No GPU buffer, stream, event, extra KV bank, kernel or arena reserve is added.

Two parent failures establish the missing owner admission. The final device matrix covers all three KV pairs, both head dimensions and 12 publication/lifetime cases, with 1,101 handoff assertions per process. Ordinary execution and all three unfiltered CUDA sanitizers pass. Host ASAN/UBSAN covers 14 cases per pair/head, including bad confirmation-vector counts and callback exceptions, with 2,597 assertions. The 1,506-assertion prefetch suite verifies rotated and blocked origins and failure preservation. Early build failures are preserved: the ASAN tree needed its common/tools/server targets enabled, and a GCC 13 standard-regex warning required an unoptimized debug harness. Production inference code was unchanged during those fixes.

The first small-arena model observation found no handoff because the final layer was fully resident. Observing the later streamed interval confirms all 16 append publications and all 48 borrowed reads with no historical reuploads. Both 512-token requests match native output and integer counts exactly. This is an adoption check, not a throughput measurement.

The uninstrumented configured-two single-active sweep completes all 32 SWE-A and 32 SWE-B contexts at the common 2,472 MiB arena. All 32,768 IDs and prompt/cache/draft counts match native. Every point passes the 97% floor; the worst retains 98.50%. At 112K, throughput rises from 46.05 to 48.34 tok/s against native's 49.04. Near 256K, A/B reach 16.76/16.79 tok/s against native's 16.49/16.50. No observers, warmups, successful timing retries or compiler/GPU co-tenants enter these scores.

Qwen IQ4_XS + vision retains exact output IDs and counts in eight compact controls across target-only, MTP3, DFlash7 and K4V, including genuine two-/four-request decoding. Six additional single-active 64K comparisons cover RAM and full-VRAM rollback for all three speculative modes. The 11,776 candidate IDs/counts match their respective references; worst throughput retention is 99.70%. No capacity limit is encountered in these profiles. Placement results are compared within each placement and mode, not across them.

The [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-published-target-handoff-20261212.json) and [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-published-target-handoff-20261212.csv) pin the runtimes, raw hashes and exact scopes. The full configured-capacity/mode grid continues, and remaining lifecycle, model-format, platform and release gates stay open. Production was restored unchanged after isolated tests; no candidate was deployed or pushed.

### G4.3d - Paired prefix restore keeps native coordinates

Independent prefix trims exposed a real restoration regression: two requests can have different valid saved cursors while their global rows remain disjoint. The restore helper now keeps those rows and takes the minimum valid cursor, matching native suffix removal. The parent regression fails; the retained implementation passes all three KV pairs in configured-two and configured-four sparse selections. The twelve normal/memcheck/synccheck profiles pass 18,984 assertions, including the existing single/sparse continuation suites. Unfiltered full-model race instrumentation exhausted host RAM and was killed; that exact profile remains unqualified. No CUDA kernel, checkpoint format or GPU allocation changes. See the [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-paired-prefix-20261212.json).

### G6.3e - Reconstruct interrupted cached sweeps

The stateful restart test exposed a public reproduction bug: skipping saved points on a new server lost the cache trajectory. Completed requests now rebuild that trajectory before a missing point is accepted. Their scores and raw files remain immutable; reconstruction checks prompt/token/sampler/slot/integer-work identity and saves separate unscored evidence. All 38 CPU tests and type checks pass. A real Gemma MTP3 configured-two test interrupts after A8K/A16K/B8K, reconstructs those three, then measures B16K; all 2,048 accepted IDs/counts match native and original checksums remain unchanged. See the [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-prefix-resume-20261213.json).

### G3.3 - Close retained bounded local attention

The closure audit joins the existing native/page/direct bounded component study, independent native-byte and shared-window sanitizer matrices, pruning/replay controls, real vision/cohort checks and asymmetric model comparisons. The admitted ordinary path reads the existing encoded local allocation directly; native vectors, C32 and unsupported formats remain intact. Five matched normal controls gain 1.05%-8.28% with exact IDs/counts. Historical component means include cold first executions and graphs-OFF host work and are published separately from production scores. No CUDA, engine or admission change is made by this closure. The [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g3-complete-cost-20261213.json) preserves dependencies, native choices and scope; final G4-G6 gates stay open.

### G6.4b - Correct heterogeneous benchmark-fixture typing

The CI-version type checker reproduced a static error in the cohort comparison fixture: inferred nested dictionary values included integers, so the later case-ID subscription was rejected. An explicit heterogeneous-record annotation fixes the fixture without changing runtime behavior. The three changed sweep/test files pass `ty 0.0.84`, and all 38 sweep tests pass. A broad workspace scan also included untracked historical experiment copies and missing optional CI dependencies; it is not counted as a clean-checkout CI pass. Final repository checks remain open.

### G5.2d.14f - MTP3 single-active parity passes every context

All 192 configured-two/three/four A/B comparisons pass from 8K through near256K at the common 2,472 MiB arena. Every one of 98,304 candidate IDs and every reported integer work counter matches native. Worst pointwise retention is 98.23% at B88K/configured-four. Raw hashes are reverified before publication, and per-row CPU provenance distinguishes the unchanged first128 runs from the final64 after the paired-prefix cursor fix. No successful timing is replaced or repeated. The [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-mtp-single-parity-20261213.json) retains the complete matrix; target-only, multiple-selected and release gates remain open.

### G5.2d.14g - Target-only 120K speed RED retained

The configured-two cached target-only grid exposes a 120K miss: 16.42 versus native17.43 tokens/s,94.22%retention,while all512IDs and reported work counters remain exact. Median token spacing rises57.3to60.4ms; one large client pause does not explain it. The next128Kpointpasses. The original sample is preserved in the [RED receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-target120k-red-20261213.json); matched copy/placement/span/reader diagnostics wait for the safe32pointAdatasetboundary. No cause,fix or target-only closure is claimed yet.

### G5.2d.14g.1 - Matched target-only attribution

The unscored native/configured-two15-prefix captures match all15,360IDs/work counters but do not reproduce the original94.22%speedRED: sampled elapsed times are25.983/26.016s. Native adapts between32-page/full-ring spans; grouped has no equivalent choice. This confirmed structural gap motivates an experiment, not a claim of sole causality. CUDA batch-implicit traffic is essential to accounting: grouped total752.65GB is lower than native763.47GB here. The large grouped finish CPU time includes synchronization and does not prove useful CPU work dominates. The [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-target120k-attribution-20261213.json) preserves raw hashes and the functional span-trial RED. The implementation experiment is still uncommitted and must pass correctness plus normal performance gates.

### G5.2d.14g.2 - Bounded consumer trials rejected

The [new span-tuning variant](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-target-span-rejection-20261213.json) passes its scoped numerical/device checks but fails the performance gate at four cached target-only contexts. All 7,680 sampled output IDs and integer counters match native. The implementation and experiment-only tests have been archived outside the retained tree and reverted. The original target-only 120K miss remains open; matched diagnostic replay did not reproduce it. Independent retained-build format/lifecycle and CPU qualification can proceed without declaring speed acceptance.

### G6.1c - Fresh CPU builds pass

Fresh CUDA-disabled Release and Debug ASAN/UBSAN builds both produce the server and pass all 17 adjacent memory/KV-stream CTest suites. The [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-cpu-builds-20261213.json) preserves build/test hashes and the disabled leak-detection scope. These 34 suite executions qualify the retained host source without waiving the target-only throughput gate or the separate CUDA/Windows matrix.

### G6.1d - Seven CUDA fallback targets pass

Targeted changed-factory compilation and CPU-only factory checks pass for SM60/70/75/80/89/90/120. Pascal/Volta use official CUDA 12.6.85 packages extracted into the experiment directory; the system toolchain is unchanged. The [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-fallback-builds-20261213.json) distinguishes these checks from full backend, Windows and physical older-GPU qualification.

### G6.4b - Clean-source checks pass

The isolated tracked-only checkout passes full CI-dependency typing, 89 sweep/server-harness unit tests, editorconfig and all 155 model mappings. Six historical CSV line endings were normalized without changing parsed cells; the normalized policy CSV checksum and original raw checksum are both retained. [Check receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-source-checks-20261213.json).

### G6.1e - Complete CUDA build without Flash Attention

The fresh backend/server build with Flash Attention disabled exposed two missing direct library dependencies in the kernel capability test. Linking cuBLAS and the CUDA driver explicitly fixes the normal CMake target. The build, 42-assertion unavailable-factory check and registered CTest pass with no visible GPU. Inference code and kernels are unchanged. [RED/GREEN receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-no-fa-build-20261213.json).

### G6.2a - Q8V4 target/MTP real-model cohorts pass

Both target-only and MTP3 match the independent original native-attention CUDA reference across six sparse/cohort/cached-continuation scenarios each. All 14,336 candidate output IDs and reported integer work counters are exact; selected 1/2/3/4-slot overlap is checked. The Q8 projector is loaded, but these requests are text-only. [Qualification receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-q8v4-cohorts-20261213.json). Other formats, real images and lifecycle gates remain separate.

### G6.2b - Q8V8 target/MTP real-model cohorts pass

Both target-only and MTP3 match the frozen native-attention CUDA reference under the same f685 host engine across all six sparse/cohort/cached-continuation scenarios. All 14,336 candidate IDs and reported integer counters are exact. The projector is loaded; these requests remain text-only and unscored. [Qualification receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-q8v8-cohorts-20261213.json).

### G6.2c - Q4V4 target/MTP real-model cohorts pass

Both target-only and MTP3 match the frozen native-attention CUDA reference under the same f685 host engine across all six sparse/cohort/cached-continuation scenarios. All 14,336 candidate IDs and reported integer counters are exact. The projector is loaded; these requests remain text-only and unscored. [Qualification receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-q4v4-cohorts-20261213.json).

### G6.2d - Final-host real vision/cohorts pass

Both modes complete text -> three real images -> two text requests -> reused nonzero slot, preserving all 7,168 candidate output IDs, generation settings and integer timing counts against native attention. Six actual 768px/256-token encoder executions return every vision grant. The source image is 128px; this is a fixed-geometry correctness/phase check, not a maximum-capacity or throughput claim. [Receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-final-vision-20261213.json).

### G4.3e - Final-host admission/cancellation checks pass

Sixteen native-attention/retained runs cover target-only and MTP3 late admission/waiting plus prefill/decode cancellation. All 9,216 completed candidate IDs, the checked cancelled prefixes and four 16-token retries match the reference; probabilities are finite. Uncancelled integer work is exact. Cancellation work differences remain explicit and unscored. A private parser initially included prefill token-zero placeholders; correcting its event predicate revalidated the saved outputs without repeating requests. [Receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-final-lifecycle-20261213.json).

### G5.3b - Final retained-host Qwen controls pass

All eight sampled controls pass exactness and their pointwise 97% speed floor across target/MTP3/DFlash7/DFlash7+K4V. The 8,704 candidate output IDs, draft/integer counts and prompt/sampler identities are exact; worst retention is 98.55%. Runs use temperature 1, the loaded projector and compact rollback at a common 2,292 MiB arena, with no warmups/retries or compiler/profiler/GPU co-tenant. [Receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-final-qwen-20261213.json).

### G5.2d.14g.3 - Consumer-only slicing rejected

The per-call96-page consumer prototype passes all 8,869 normal/device assertions while preserving larger DMA reservations, native output bytes and mode/format exclusions. Its single normal15-prefix pilot nevertheless misses104K/112K/120K at73.59%/81.07%/88.03%retention. All7,680outputIDs and integercounters are exact. The owned source/test changes are archived and reverted; no speed cause or retained improvement is claimed. [Rejection receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-consumer-slice-rejection-20261213.json).

### G5.2d.14g.4 - Partial-launch latency is the rejected variant's cost

Minimal policy replays keep identical298/137resident/ring quotas with zero repartitions and zero layer-deadline misses. The component trace replaces36whole attention kernels (22.48ms) with72partials (42.14ms); even the12-block tail costs0.570ms against0.625ms for the140-block whole grid. All-API traces do not support attribute calls as the added cost. These are scoped diagnostics, not new throughput passes or spill counts, and do not explain the retained120Kmiss. [Attribution receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-consumer-cost-20261213.json).

### Next-append prefetch experiment rejected (2026-12-13)

The API scaffold reproduces exactly 30 missing-prefetch failures per head dimension, with 600 independent native outputs. The implementation reuses the ring and copy queue and passes 15,284 functional/device assertions across D512/D256 and three KV pairs, including scoped Q8V4 race checks. Its fifteen-prefix pilot preserves all 7,680 IDs and work counts but reaches only 96.96262035004159% of native at 120K (16.90099 versus 17.43041 tokens/s). Fourteen earlier points pass. The failure is preserved without rounding or retrying. The prototype is archived and reverted; the original retained 120K miss, full target matrix and release gates remain open. See the [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-next-append-rejection-20261213.json).

### Ordinary single-target page pilot passes (2026-12-13)

The existing D512 Q8V4 page kernel now handles an ordinary single-target streaming layer when its complete working set is ready. Resident-only layers, MTP/reuse, wider queries, D256 and other formats retain their dispatch. The scoped tests pass 10,538 assertions against 504 independent native outputs. Fifteen SWE-A prefixes preserve all 7,680 IDs/counts and pass the 97% floor; 120K reaches 17.526 versus 17.430 tokens/s. The A/B capacity/context matrix continues; this pilot does not close G5 or release qualification. See the [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-single-target-pages-20261213.json).

### Readiness and conditional bounded-page audit (2026-12-13)

The [parent audit](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-parent-audit-20261213.json) links existing delayed-producer, ownership, capacity, resident-SWA and fallback evidence to G4.1, and records the measured G4.2 decision to defer new bounded page waves. It also reconciles the completed G5.1 four-way two-slot table. No measurement or runtime identity is rewritten. Filtered delayed-GEMM sanitizer scopes, the final speed matrix and remaining lifecycle/platform limits stay explicit.

### Configured-two single-active target parity complete (2026-12-13)

Both 32-point A/B trajectories pass from 8K through the natural near-256K endpoint at the common 2,950 MiB arena. All 32,768 candidate IDs and integer work counts match the preserved configured-one references, and every point passes the 97% floor. This qualifies one active target-only request in a configured-two server; it is separate from two-request aggregate throughput. Configured-three/four and final release gates remain open. See the [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-target-two-parity-20261213.json).

### Configured-three single-active target parity complete (2026-12-13)

Both 32-point A/B trajectories pass through the natural near-256K endpoint with all 32,768 candidate IDs/counts exact at the common 2,950 MiB arena. Worst configured-one retention is 98.48%. This is one-active-request parity, not three-request aggregate throughput. See the [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-target-three-parity-20261213.json); other release gates remain separate.

### Configured-four single-active target parity complete (2026-12-13)

Both 32-point A/B trajectories pass through the natural near-256K endpoint with all 32,768 candidate IDs/counts exact at the common 2,950 MiB arena. Worst configured-one retention is 98.71%. This is one-active-request parity, not four-request aggregate throughput. See the [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-target-four-parity-20261213.json); other release gates remain separate.

### Full target single-active context grid passes (2026-12-13)

The new target-only matrix passes all 192 comparisons: A/B, configured capacities two/three/four, and 32 points from 8K to the natural near-256K endpoint. All 98,304 new candidate IDs and integer work counts match, with throughput retention 98.48%-109.32%. The unchanged 192-point MTP component retains its original provenance. The earlier 120K failure remains recorded and is resolved by the changed page-admission implementation. Fresh/post-parallel, final regression/build, parallel-sweep and release gates remain separate. See the [matrix receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-target-single-parity-20261213.json).

### Changed fresh long-context target passes (2026-12-13)

The new page-admission implementation passes the fresh 136K configured-four control at 13.745 versus the preserved configured-one 13.400 tokens/s (102.58%). All 512 IDs, sampler settings and integer work counts match with zero cached tokens, warmups, retries or observers. This closes the changed fresh-path check; post-parallel/sparse and final release gates remain separate. [Receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-final-fresh-target-20261213.json).

### Qualified identity-page tests registered (2026-12-13)

Both new GPU modes now run through CTest on the backend's existing qualified all-quant build. Actual device checks and skip status protect CPU/unqualified builds; a broken qualified factory still fails. The normal CMake C++ command compiles, all four skip controls pass, and both physical CTests pass without skips. The independent native reference object and qualified CUDA runtime are reused unchanged. [Receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-identity-test-registration-20261213.json).

### Final host CPU builds pass (2026-12-13)

Fresh CUDA-disabled Release and Debug ASAN/UBSAN servers build after the single-target admission and test-entry changes. All 17 adjacent suites pass in each build. Leak detection is disabled; memory and undefined-behavior errors remain fatal. [Receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-final-cpu-builds-20261213.json). GPU/Windows/lifecycle and remaining release gates stay separate.

### Post-parallel comparison localized (2026-12-13)

The sparse slot-3 continuation at 16K retains 97.24% of serial speed but differs in generated tokens. The older native CUDA backend, with the same host and episode, matches all 2,048 current setup/continuation IDs, sampler settings and integer counts. A already differs from serial during the initial parallel setup. This localizes the difference away from the optimized kernels without proving an unmodified stock server or waiving the cross-trajectory gate. A canonical-prefix diagnostic and remaining state attribution are pending. [Receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-postparallel-native-triage-20261213.json).

### Canonical-prefix post-parallel target passes (2026-12-13)

A canonical A prefix is first evaluated alone, then cached A participates in a genuine three-request episode before continuing alone in nonzero slot 3. All 8,192 target continuation IDs/settings/work counts match the preserved configured-one references through 136K. All 15 new scored points pass the 97% floor; 16K is an explicitly unscored reconstruction of its earlier diagnostic. The original fresh-batched-prefix result remains preserved, and MTP is still running. [Receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-canonical-postparallel-target-20261213.json).

### Canonical-prefix post-parallel MTP passes (2026-12-13)

All 16 MTP3 continuations through 136K match 8,192 configured-one IDs, settings and draft/integer work counts after the explicit canonical-prefix and genuine three-request setup. Every point passes the 97% floor. Source-isolation checks also preserve all 512 A outputs when the other histories change. The original fresh-batched-prefix comparison remains recorded with its native-control and scope limits; diagnostic timings are not promoted. [MTP receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-canonical-postparallel-mtp-20261213.json), [diagnosis](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-postparallel-prefix-isolation-20261213.json).

### Nine-slot model cohort and lifecycle audit complete (2026-12-13)

Target-only and MTP3 each execute nine distinct short requests concurrently in a configured-nine server. All 576 candidate IDs, sampler settings and integer counts match the same-host native CUDA controls, and a positive common decode interval plus actual selection nine are checked. Existing cached/vision/checkpoint/admission/cancellation and independent device receipts reconcile the G4.3 parent requirements at their actual scopes. Full nine-request contexts, strict full-model profiles beyond host RAM and performance/max-capacity claims remain unqualified. [Receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-short-nine-model-20261213.json).

### Final Qwen identity controls pass (2026-12-13)

All eight current-runtime target/MTP3/DFlash7/DFlash7+K4V controls pass with 8,704 exact candidate IDs and all draft/integer work counts. The worst retention is 98.31%. These temperature-1 IQ4_XS/Q8V4/compact controls use the loaded projector and common 2,292 MiB arena; they are distinct from the greedy Gemma figures and do not claim a new all-context/rollback/image matrix. [Receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-final-qwen-identity-20261213.json).

### Four-slot host RAM attributed (2026-12-14)

The final retained-runtime sweep completes 64 of 68 parallel comparisons, all above their matching aggregate-context serial references. Target-only and MTP3 both encounter Linux host OOM at four slots x 56K; those points and the near-64K endpoints remain unqualified. No CUDA failure is identified.

An unchanged-engine, unscored four-slot trajectory at 8K/16K/24K matches all 6,144 original output IDs. Each request adds five roughly 325 MiB SWA checkpoints per slot because near-end eligibility uses the global 256-token microbatch while each slot receives roughly 64 tokens. Retention grows to 20/40/60 checkpoints, with 10.43/18.10/25.81 GiB process RSS. The default 32-per-slot limit is count-based, and checkpoint export precedes eviction. The first memory guard's empty-field parser failure is preserved; the corrected bounded diagnostic completes without triggering its limit. Production is restored with its original image/configuration. [Attribution receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-host-memory-review-20261214.json). A TDD checkpoint/retention fix and the four missing measurements remain open; no inference implementation changes are included in this investigation.

### Shared checkpoint fixes pass scoped model gates (2026-12-14)

The [resource controls](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-tail-memory-models-20261214.json) pass 12,288 exact candidate IDs/settings/work counts. At four slots x 24K, target-only RSS falls from 25.81 to 13.85 GiB and MTP3 from 26.25 to 14.31 GiB, with the actual component/final-runtime scopes retained. The unchanged parent does not reproduce an older asynchronous MTP cached episode; that failure stays recorded. A separate atomic-cohort control supplies matched parent oracles and identical per-slot prefill frontiers.

All eight [Qwen performance controls](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-tail-qwen-performance-20261214.json) match 8,704 IDs/settings/work counts and retain 99.47%-100.76% of parent speed. In the four-slot DFlash7+K4V case, checkpoint exports fall from 20 to eight and reported payload from 3,337.22 to 1,334.89 MiB. Fourteen [rollback-placement/cached-replay profiles](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-tail-qwen-placements-20261214.json) match another 3,352 candidate IDs. The RAM/DFlash pair uses its independently fitted 2,264 MiB arena, not compact's 2,292 MiB value.

The [edited-tail controls](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-tail-edited-replay-20261214.json) preserve both models' 64 output IDs while requiring 128 additional prefill tokens when an intermediate restore point is absent. The [short retention profiles](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-retention-models-20261214.json) preserve 2,048 IDs/settings/work counts and the final retention policy; startup dominates global VmHWM, so no exact process-peak improvement is inferred from that field. Custom-spacing/user-boundary batch splitting, final context sweeps and release closure remain open.

### Checkpoint-dependent batch boundaries preserved (2026-12-14)

The new [batch-boundary RED](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-batching-red-20261214.json) catches 15 failures where a removed payload changes the next prefill cut. A scheduling frontier now preserves that decision independently of recovery data. The [CPU GREEN](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-batching-green-20261214.json) passes 37,142 assertions and all three adjacent ASAN/UBSAN suites. This metadata neither stores KV nor provides a restore point. Focused model qualification on this final application remains open; earlier memory and throughput receipts retain their original source identities.

### Final operator and phase attribution completed (2026-12-14)

The [final capture](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-final-operator-attribution-20261214.json) separates D512 full attention, D256 SWA, attention fixups, matrix-multiply fixups, generic gathers, telemetry helpers, transfers and inclusive host waits. Target and MTP3 each preserve 1,024 exact IDs/settings/work counts at two 32K histories. The 2.513 s target window contains 2.268 s kernel-union activity; the 1.774 s MTP window contains 1.427 s. Matrix multiplication is the largest category in both. Actual committed layouts are stable and phase activation is outside both windows. These graph-disabled captures attribute the measured runtime; they do not replace graph-enabled throughput results.

### Atomic final sweep protocol prepared (2026-12-14)

The user selected a new 16-point four-slot target/MTP3 sweep with atomic cohort admission. All historical samples and the failed unchanged-parent reconstruction remain intact. The [public-script TDD](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-atomic-admission-tdd-20261214.json) passes 43 tests, including admission identity, a single vector submission, sparse IDs, stable slot mapping, late-admission rejection and immutable reconstruction. GPU execution and final endpoint qualification remain open.

### Final checkpoint scheduling controls pass (2026-12-14)

The [six final-server controls](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-batching-models-20261214.json) preserve all 8,192 candidate IDs, sampler settings and integer work counts. All four Qwen modes and Gemma target/MTP3 pass their pointwise 97% floors. The application source hashes match `a8f98d02a`, with unchanged native/CUDA libraries; the final controller exits successfully and restores the original production configuration. The new atomic four-slot sweep remains separate from these controls and from all historical scores.

### Cancelled-prefix scheduling frontier fixed (2026-12-14)

Two new assertion failures reproduce a virtual frontier surviving a rewind without any saved snapshot being erased. Resetting future scheduling metadata before refill restores the native batch trace. The [CPU GREEN](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-frontier-rewind-green-20261214.json) passes all 37,146 assertions and the three adjacent ASAN/UBSAN suites. The running atomic sweep keeps its frozen `a8` application identity; focused replay on this subsequent guard revision remains pending.

### Atomic target four-slot endpoints pass (2026-12-15)

All eight new [target-only points](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-atomic-target-sweep-20261215.json) pass the aggregate-context serial floor, delivering 16,384 new output tokens. Four 64,917-token histories complete 512 outputs each at 17.67 aggregate tokens/s versus 5.08 for the historical native serial A/B mean. The former four-slot 56K host-OOM point completes at 20.39 tokens/s. The raw arena ceiling is 2,980 MiB and the launch arena 2,964 MiB after the existing 16 MiB reserve. Sampled peak RSS is 33.69 GiB; the lowest sampled MemAvailable is 18.31 GiB. The [aggregate-context chart](../../media/gemma4-atomic-target-four-slot-aggregate-context.png) labels the historical serial reference. This is the new frozen-a8 atomic episode; all original asynchronous scores and failures remain intact. MTP3 remains in progress.

### Checkpoint source checks pass (2026-12-15)

A new clean tracked clone passes full typing, 43 sweep/prefix tests, five prefill-harness tests, 46 Gemma-harness tests and editorconfig with the existing pinned CI environment and CUDA hidden. The [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-source-checks-20261215.json) identifies the source commit and logs. This supplements the normal/ASAN C++ checkpoint tests; it does not claim hosted Windows or additional GPU qualification.

### Atomic four-slot sweep completed (2026-12-15)

All [16 new points](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-atomic-four-slot-sweep-20261215.json) pass the aggregate-context serial target, with 32,768 delivered output tokens and genuine four-slot admission/decode. Target-only gains are 2.39-3.48x and MTP3 gains 2.14-3.01x against their historical native serial references. At four 64,917-token histories, MTP3 delivers 39.26 tokens/s versus 14.47 serial with 74.0% whole-response draft acceptance. Its prefix-qualified raw ceiling is 2,498 MiB and launch arena 2,482 MiB after one 16 MiB reserve; 2,499 MiB is rejected. The MTP session's sampled RSS peak is 34.14 GiB, with 18.03 GiB lowest sampled MemAvailable. Both former 56K host-OOM cases and near-64K endpoints complete.

The controller exits successfully and restores the original production image/configuration and health. Both new charts are in the README. The new sweep keeps the frozen `a8` application and original native-reference identities; all 64 old asynchronous scores remain intact. Focused model replay/performance qualification of the subsequent rewind guard and broader release/lifecycle limits remain separate.

### Final profiler-isolation audit (2026-12-15)

The final guard controller stops before either new performance case because an `nsys` collector is present. Both completed edited-model replays pass and are retained. The [audit](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-profiler-isolation-audit-20261215.json) identifies a 16-day orphan with no launch parent or live instrumented target and a capture unchanged since creation. Its preserved report contains no CUDA/GPU-metric/NVTX event tables. The collection is stopped and shut down with `--kill=none`, preserving its report and signalling no application. Effects on earlier timings remain unquantified; existing records and README disclose that limitation. Only the two never-started final-code timing cases resume after cleanup; no successful timing or replay is repeated.

### Final rewind guard model controls pass (2026-12-15)

The [final guard receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-final-guard-models-20261215.json) matches 7,296 candidate output IDs/settings/integer work counts on source `d716e97c4`: 4,224 from Gemma/Qwen edited-prefix replays and 3,072 from the two speculative controls. The replay work matches the earlier tail-deduplicated reference, including cached/evaluated counts. Qwen K4V four 16K delivers 218.01 tokens/s (100.48% retention); Gemma MTP3 two 32K delivers 75.79 tokens/s (101.43%). Both new timings run after the stale collector is shut down, with the historical-reference audit retained. The first isolation stop causes no timing retry or repeated replay. The resumed controller exits successfully and restores the original production configuration and health.

The exact cancelled-tail/custom-user-boundary case remains covered by the independent CPU trace; these model controls do not claim a full weight-loaded cancellation matrix. The atomic16 plots retain the actual frozen-a8 runtime. Broader lifecycle/fault-injection/platform and arbitrary-long-session qualification remain explicit roadmap limits.

### Checkpoint export envelopes attributed (2026-12-15)

Existing verbose resource logs bracket checkpoint export, including native capture, quiescence, allocation/serialization and publication. Previously queued forward/prefetch work may contribute to synchronization; this is an inclusive call envelope. The [envelope receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-export-envelopes-20261215.json) verifies 20 -> 8 exported records and five -> two export cohorts per four-slot request. At 24K each, target totals 3.741 -> 1.463 s and MTP3 3.885 -> 1.452 s. These are archival unscored observations with uncontrolled CPU/environment effects. They describe where checkpoint time is spent; they do not establish pure transfer latency, statistical prefill speedup or steady-decode gain. Native phase activation and park costs remain in the separate G5 capture.

### Changing-cohort regression coverage passes (2026-12-15)

The [test-only extension](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-changing-cohorts-20261215.json) adds 108 scenarios where per-request quotas change as peers join or retire, including one/two/three/four/nine-slot shares and nondivisible remainders. Native user-message cuts remain identical and plain requests keep two new tail records. All 18 tests/37,362 assertions pass, as does the updated ASAN/UBSAN queue suite. Inference source hashes remain identical to the final guard model qualification; no GPU measurement is repeated.

### Checkpoint implementation and scoped final review (2026-12-15)

The [final review](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-final-review-20261215.json) records 18 CPU tests/37,362 assertions, updated ASAN/UBSAN coverage, the clean 94 Python tests/full typing, and final tracked-source editorconfig/hash/link checks. The test-only cohort extension leaves all three inference source files identical to the qualified guard build. Both model families pass exact replay and the two final speculative controls; all 16 atomic context points complete with source and profiler provenance preserved. Production is restored to its original image/configuration and health. No push or deployment of the new branch is performed.

The checkpoint implementation and these scoped controls are complete. Full weight-loaded custom-cancellation/fault-injection, stricter fresh clean-session sweep qualification, platform/card limits and arbitrary-long-session memory bounds remain explicit limits of the broader roadmap. They are not silently checked off by these results.

### Failure-safe publication finalization passes (2026-12-15)

The [publication RED](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-publication-red-20261215.json) exposes partial per-slot publication and lost latest recovery on preparation failure. The [GREEN](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-publication-green-20261215.json) stages every payload, list node and retirement mask before a nonallocating cohort commit. All 23 tests/40,967 assertions and host sanitizer suites pass, including allocation exceptions, retry, duplicate/frontier rejection and pressure after early retirement.

The [weighted controls](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-publication-models-20261215.json) match 5,504 candidate IDs/settings/integer work counts across serial capacity-one, grouped capacity-four and normal speculative profiles. Clean matched Qwen K4V/Gemma MTP3 throughput retention is 99.62%/99.78%. The core/CUDA libraries and snapshot format remain unchanged. Production is restored after the finite controller.

### Sustained retention requires a configuration decision (2026-12-15)

The [40-request probe](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-long-session-retention-20261215.json) demonstrates continued valid-snapshot accumulation under the existing limit of 32 per slot: nine complete requests reach 27.65 GiB RSS, and request ten is deliberately stopped at 30.05 GiB by the early diagnostic guard. This is not an observed global OOM or a full 40-request pass. With the existing limit of 8, all 40 requests complete and retained records settle at seven per slot, with 13.42 GiB final RSS and 14.82 GiB sampled peak. Both profiles use the same 8K-start/64-token-append workload and 64 natural outputs per slot; no cross-policy accuracy or throughput claim is made. Production is restored. User preference between a qualified existing count limit and a new byte-budget feature is pending; defaults remain unchanged.

### Publication finalization source review passes (2026-12-15)

A clean tracked checkout passes editorconfig; changed JSON parses, frozen weighted source hashes match, and stage commit messages contain no assistant trailers. Python code is unchanged from the previous 94-test/full-typing check. The [review](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-publication-finalization-review-20261215.json) closes the publication code/test/model gate while leaving the measured retention-configuration choice pending. Production remains healthy on its original image and configuration; no push or branch deployment is performed.

### Existing count-8 configuration qualified (2026-12-15)

The user selects qualifying the existing `--ctx-checkpoints 8` profile. Both target-only and MTP3 complete 40 four-slot short-append requests, delivering 20,480 natural tokens total. Retained records settle at seven per slot. Final RSS is 13.42/13.84 GiB and sampled peak RSS 14.82/15.23 GiB. The [qualification receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-count8-qualified-20261215.json) records the actual 8K-10,688 history range, 64 outputs per slot, fixed qualified arenas and scope. These resource observations do not replace the original count-32 throughput curves.

The finder and SWE script now accept/forward the same explicit count, record it in report/command metadata and reject mismatched fit reuse. Six intended tooling REDs become GREEN across 69 changed tests. A clean checkout passes full typing, all 120 sweep/finder/server-harness tests and editorconfig. README Bash/PowerShell steps append the setting to both CMD and FIT before sizing. Per-slot semantics and server defaults stay intact; no byte-budget feature is introduced. The finite MTP controller exits successfully and restores production's original configuration and health.

### Final checkpoint boundary and public lifecycle controls pass

The count-8 configuration is now selectable in the public Gemma lifecycle harness, including explicit no-warmup controls with earlier defaults preserved. Twenty intended forwarding assertions fail before the command fix; all 49 harness tests pass afterward. The expanded native-reference short/image/limit/retry/rewind matrix passes 24 tests and 44,831 assertions. Nineteen Release and nineteen ASAN/UBSAN suites pass on the current inference source. [Receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-release-boundary-tests-20261215.json).

### Final recorded performance and plot audit passes

All 384 configured-capacity parity comparisons pass exact IDs/counts and their pointwise 97% floors. All 68 historical parallel comparisons and 16 atomic four-slot comparisons exceed the corresponding aggregate-context serial means. Four PNG/SVG views and their 132-row CSV publish target-only/MTP3 scaling at aggregate and per-request context, with aligned acceptance. Original source/admission/checkpoint identities and profiler-isolation limits remain explicit. No accepted timing is repeated. [Audit](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-release-performance-audit-20261215.json).

### Final count-8 persistence and vision pass

The public lifecycle harness completes 40 native/streamed target/MTP3 cases and 16 save/erase/restore actions with no startup warmup. All 1,280 candidate IDs and prompt/draft work match. Final-host original-versus-retained vision controls preserve another 7,168 IDs, settings and all integer work through actual encoding and 1/3/2/1 cohorts. An external SIGTERM143 interrupted one native case; all completed observations were preserved and the three saved vision cases reconstructed exactly before completion. Production is restored after the finite controller. [Model receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-release-persistence-vision-20261215.json). Clean source checks also pass all 123 Python tests, typing, editorconfig and 155 model mappings. [Source receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-release-source-checks-20261215.json).

### Archived scaling figures reproduce from a clean clone

The standalone archived-CSV plot command uses the existing optional Matplotlib dependency and needs no weights, GPU, private paths or dataset download. It renders all eight PNG/SVG views; all four PNGs match the published bytes, invalid aggregate histories fail before output, and typing passes. The public benchmark guide now includes the qualified standard CMake build and separate new-measurement/replot commands. [Receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-release-plot-reproduction-20261215.json).

### Final sparse admission and cancellation pass

All sixteen final-host/count-8 native/retained target/MTP3 controls pass. Sparse late prefill/decode admission, cancellation in prefill and after32decode outputs, surviving siblings and16token retries preserve9,344compared IDs. Probabilities remain finite; uncancelled integer work is exact and cancellation workload differences remain unscored. The finite controller exits successfully and restores original production. [Receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-release-admission-cancellation-20261215.json).

### Qualified release closure

The final audit reconciles all historical parent requirements without rewriting raw data or successful timings. New target-only/MTP3 aggregate/per-request plots retain their count-32/historical/atomic provenance; the explicit count-8 resource and final lifecycle controls remain separate. Final clean-checkout typing/editorconfig/branch whitespace checks and all 140 then-tracked benchmark JSON files pass. SVG exporter trailing spaces are normalized with original exports preserved and no change to geometry, labels, PNGs or measurements. Windows/full legacy backend, physical older-GPU and beyond-card native profiles remain deferred. [Closure](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-release-closure-20261215.json).
