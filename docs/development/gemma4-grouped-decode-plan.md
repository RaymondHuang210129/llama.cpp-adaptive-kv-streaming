# Gemma4 grouped decode optimization plan

Status: G0-G8 are finalized at their recorded local scopes. G7 implements portable C1/C2/C4 direct pages for Q8V8, Q8V4 and Q4V4, with exact SM120a execution and separate older-target compiler/PTX evidence. The [G8 extension](gemma4-blackwell-c8-formats-plan.md) qualifies the Blackwell C8 span/page specialization for all three formats, including exact native comparisons and matched model controls. Windows, physical older GPUs and profiles beyond this card retain their explicit qualification limits. The original implementation base is V3 `defeec14a`; G7 research uses `e8f2e5094`.

## Target and comparison contract

Improve Gemma4-31B aggregate decode throughput by combining the measured D512 kernel improvement with Qwen's direct resident/ring page reads and larger ready attention grids. Preserve native query/key coordinates, masks, arithmetic, reduction partitions and resumable state. Keep one selected request efficient when several slots are configured.

The scaling goal is parallel aggregate throughput above the single-slot curve at every measured common aggregate-context point, with exceptions retained and investigated individually. This is a qualification target, not an existing guarantee. The archived Qwen sweeps already have exceptions: at 128K aggregate context, two-slot target-only measured 16.07 tokens/s against the single-slot A/B mean of 26.41; at 192K aggregate, two-slot DFlash7+K4V measured 55.14 against 68.94. These are different history/cohort workloads, so the curves do not isolate batching alone. Near-equal or interpolated curves are not proof of an all-context result.

Distinguish three comparisons:

- **Optimization attribution:** before/after must use identical prompts, slot count, model/mode/quantization, output count, sampler and arena; require exact token IDs and draft counters.
- **Aggregate-context scaling:** plot total selected history on X and total delivered tokens/s on Y. Use matching serial dataset cohorts for speculative modes; target-only may share the measured A/B mean across AB/ABC/ABCD parallel points, as requested after checking that its A/B speeds are nearly identical. Match total history, retain the existing A/B single-slot mean, label shared references and annotate draft acceptance and memory traffic.
- **Per-request-context scaling:** retain a second view using each request's history length. Parallel execution then reads more total history; it is a different comparison from aggregate-context scaling.

Keep a 97% throughput floor for one active request in configured-many versus configured-one servers at each tested context. Gains elsewhere cannot compensate for a failing point. Any universal model/quant/mode claim needs its complete measured matrix.

## Retained zero-spill prototype

The selected prototype uses 512 physical threads: 256 loading/decoding threads and the original 256 math threads. Warp-group budgets are 48 registers per producer and 208 per consumer, totaling 65,536 register words. Both dense-strided and general D512 C8 specializations compile with zero spill stores/loads. The original 16-byte automatic local frame remains.

A 16 KiB shared-memory feature buffer overlaps the next decoded K/V chunk with current MMA work. Current C8 usage is 83,752 dynamic plus 16,384 static shared bytes, within the measured block limit. No extra VRAM KV bank or arena margin is added. The feature order, native block IDs, logical math-thread coordinates and checkpoint bytes are unchanged.

Forward publication uses producer arrival/consumer wait on named barrier 1; reverse reader retirement uses consumer arrival/producer wait on barrier 2. The acknowledgement prevents buffer reuse or barrier-generation lapping. Uniform CTA initialization retains barrier 0. Earlier numerically correct versions failing synchronization checks are rejected; unaligned-barrier versions that reintroduced spills are also rejected.

Matched Gemma Q3_K_S + Q8 MTP3 controls use Q8V4, the loaded Q8 projector, four configured slots, 262,144 combined context, a 2,464 MiB arena and 512 temperature-1 outputs/request:

| Active histories | V3 aggregate tokens/s | Zero-spill prototype | Change |
| --- | ---: | ---: | ---: |
| 1 x 8,192 | 64.20 | 64.55 | +0.55% |
| 3 x 21,845 | 26.34 | 30.67 | +16.44% |
| 4 x 16,384 | 40.25 | 46.72 | +16.08% |

The fresh three-slot format-only control measured 27.43 tokens/s; the larger kernel adds 11.81% over that control. Every token and both draft counters match V3. All 32 native-output/checkpoint profiles pass; a separate production-conversion-policy profile is exact against frozen V3 with the same policy. Both policies pass CUDA memory, race and synchronization checks. These are single matched measurements, not a full context sweep.

[Measured comparisons](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-zero-spill-20261207.csv) and [source/resource/audit record](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-reuse-audit-20261208.json) preserve the scope. Raw prototype sources, build manifests, failures and receipts remain in `/home/raymond/LLM/gemma4-zero-spill-20261207/`. Its private header macros and CUDA launch interceptor must be replaced by ordinary backend dispatch before product use. The prototype is not a clone-and-run repository feature yet.

## Completed D512 page experiment

The private direct-page extension reads ready D512/GQA8 Q8V4 resident/ring pages through the existing aggregate reader. Native C1/C2/C4 variants retain small-query geometry; C8 uses the selected zero-spill producer/consumer kernel. Original positions, masks, native grids, arithmetic, fixups and checkpoint layout remain unchanged. No extra KV bank or arena allocation is added. Unready/bounded views retain native fallback. D256/GQA2 SWA is unchanged.

Fresh controls use the same protocol/arena above and the common 32-to-480 output window, without timing warmups/retries:

| Active histories | V3 aggregate tokens/s | Combined prototype | Change |
| --- | ---: | ---: | ---: |
| 1 x 8,192 | 63.97 | 64.32 | +0.55% |
| 1 x 65,536 | 36.51 | 37.02 | +1.40% |
| 3 x 21,845 | 26.34 | 57.11 | +116.78% |
| 4 x 16,384 | 40.22 | 84.05 | +108.99% |

The fresh three-slot four-way comparison is V3 26.34, zero-only 30.68, page-only 54.21, combined 57.11 tokens/s. The combined version adds **86.12% over the selected zero-spill kernel** and 5.35% over page-only. Do not multiply the isolated gains. All six candidate/control pairs match every output token and both draft counters. Direct-page receipts confirm 2,110 three-slot and 1,890 four-slot executions; single-active runs retain the native contiguous path.

At about 64K aggregate history, three/four-slot combined throughput is 1.54x/2.27x optimized single-active throughput. SWE cohorts and per-request histories differ, including draft acceptance (43.87% single, 58.43% triple, 77.89% four). These are cross-cohort workload rates; only the matched before/after pairs isolate the optimization. This point does not establish an all-context scaling result or configured-one/configured-four parity.

- [x] Preserve 18 shape/conversion profiles and 345 assertions for each page-only/combined candidate, with native final output and complete workspace bytes exact.
- [x] Retain compiler zero-spill C8 results for both policies (16-byte automatic frame remains). Combined C8 uses 83,584 dynamic plus 16,384 static shared bytes.
- [x] Pass memory/race/synchronization checks at 529 and 8,193 active rows with 12 queries and both conversion policies.
- [x] Preserve Qwen D256/GQA6 Q8V4 page outputs/checkpoints/waves; compare other-format admission/fallback with the older frozen reference.
- [x] Measure actual page dispatch and matched three/four-slot and single-active controls; restore the original healthy production configuration afterward.
- [x] Replace the private module/span launch interceptor with normal production dispatch and finish G1-G6 qualification.

The frozen reference retains the old page opt-in and Q8V4-only page support. Its Gemma shapes were excluded regardless; the extension changes the D512 path and delegates D256 to that reference. Q8V8/Q4V4 page admission is unchanged there, and those newer main-branch paths are not numerically qualified by this experiment. The first page prototype failed full-workspace equality despite exact output; initializing the native state-ID table fixed it without weakening the oracle. The first forwarding run exposed the older reference's unsupported formats; logs are retained.

[Fresh measurements](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-page-combined-20261208.csv) and [qualification record](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-page-combined-20261208.json) summarize the experiment. Sources, module hashes, raw failures, successful receipts and report remain in `/home/raymond/LLM/gemma4-page-combined-20261208/`. This remains a private SM120a/Q8V4/MTP3 text prototype with projector loaded; full context/feature/architecture qualification and the SWA port remain open. Production was restored using its original image/configuration; the prototype was not deployed.

## Qwen strategies to reuse

Qwen's largest retained gain came from removing gather/wave fragmentation while retaining its native attention arithmetic. The historical profile had 13,515 attention launches below the GPU's 70-SM grid size, often only 12-48 CTAs. Eligible page attention instead used the complete native 132/136/140-block grids and read encoded KV in place. Matched historical gains include 30.48 -> 74.27 tokens/s for 2 x 64K and 62.05 -> 136.00 for 3 x 32K. These demonstrate the mechanism; they do not predict Gemma's gain.

| Retained Qwen strategy | Gemma status and intended reuse |
| --- | --- |
| One selected cohort shares the forward batch and matrix weights | Already generic. Preserve independent sequence masks and sampling; a new per-slot decoder loop is unnecessary. |
| One adaptive transport handles the aggregate KV demand | Existing aggregate reader/planner is reusable. Audit Gemma's full/SWA roles and shared-KV layer aliases before changing demand or capacity calculations. |
| Read resident/ring pages directly, avoiding a second global KV gather | Main missing Gemma fast path. Extend the load policy to D512/GQA8 and, independently, D256/GQA2 using native geometry. |
| Make the current layer's required pages ready, then expose the full native grid | Reuse readiness, leases, events and next-layer prefetch. Admit only the actual missing per-layer working set; preserve bounded native waves when it cannot fit. |
| Keep original KV coordinates and ordered finalization | Mandatory for Gemma too. A page map changes physical addressing, not sequence identity or floating-point reduction partitions. |
| Preserve sparse single-request continuations after parallel prefill | Generic reader proof/admission already exists, but Gemma kernel geometry currently excludes acceleration. Extend its tests without compacting native columns. |
| Preserve clean resident rows across adaptive repartition | Generic encoded device-copy path exists. Qualify mixed head dimensions, window advancement and shared-KV ownership; do not add another relocation subsystem. |
| Reuse validated column snapshots and batch registered copies | Generic changes already exist. Measure remaining Gemma costs before duplicating them. |
| Keep fixed target/draft workspace lifetimes and avoid unnecessary graph retirement | Reuse common ownership rules. Qwen's DFlash injection/prediction retention and terminal-drafter planning are specialized; audit Gemma's read-only MTP assistant separately. |
| Large native grid plus efficient loading inside each CTA | Combine the page load policy with the measured zero-spill producer/consumer kernel. Prepare and quote their combined footprint; do not multiply their isolated speedup estimates. |

## Concrete porting gaps

The current code has several independent restrictions; relaxing one gate is insufficient:

1. `kv-stream-partial.cu::page_shape` requires D256 and actual GQA6/8. `page_supports` additionally requires at least three query rows and the native MMA family. Gemma full attention is D512/GQA8; its SWA path is D256/GQA2. Both miss the shape gate.
2. `kv-stream-pages.cu` instantiates only D256 C4/C8 with an eight-head group. `fattn.cu::ggml_cuda_flash_attn_ext_mma_f16_pages` also fixes D256/G8, and page execution revalidates a D256 resume plan. The factory, physical launch, resource quote and continuation checks all need dimension/group-aware admission.
3. Page-kernel readiness is cached by device and K/V format only. It must distinguish the newly supported head/group/kernel variants so preparing Qwen does not publish readiness for an unprepared Gemma kernel. Prepare every executable variant before arena sizing; preserve explicit failure/retry and native fallback.
4. Small target-only batches need separate treatment. Gemma D512 uses native MMA even for small query counts; C1/C2 page variants are candidates for one-/two-row workloads. Base dispatch on the native family/geometry rather than a blanket query-count cutoff. Qwen's quantized two-row target-only path uses native vector attention and misses page acceleration; this is a profiling lead for its two-slot exceptions, not proof of their sole cause. Preserve native vector execution for eligible D256 small batches unless a separate vector-page implementation wins.
5. `attention_pages` and `start_aggregate` already provide shared ownership and readiness machinery. Whole-layer admission still depends on the missing pages fitting the shared ring and being readable. Audit the exact native column map, window-pruned demand, zero rows and shared-KV aliases; an unavailable live row cannot become an encoded-zero entry.
6. Qwen's current page arithmetic uses the ordinary native MMA body. A D512 page port must explicitly integrate the zero-spill role-aware loader to retain its benefit. Additional page-address temporaries can change register pressure; recheck zero spills and overlap on the combined kernel.

Useful boundaries are `src/llama-kv-stream-resident.cpp` (`start_aggregate`, `attention_pages`, `attention_impl`), `ggml/src/ggml-cuda/kv-stream-partial.cu` (page preparation/support/execution), `kv-stream-pages.{cu,cuh,h}`, `fattn.cu` (native plans and page launch), and the existing page/span tests.

## Capacity and layout rules

Use actual per-layer shapes and visible histories. The measured Gemma artifact has 50 D256/GQA2 SWA attention layers with a 1,024-token window and ten D512/GQA8 full-attention layers. Shared-KV aliases mean these are not 60 independent history stores. Preserve their existing bounded-storage and position/pruning contracts.

For Q8V4 with four KV heads, a D512 full-history row is 3,328 encoded K+V bytes, twice the comparable D256 row. At 256K combined history that is 832 MiB for a complete encoded layer before resident reuse, metadata, tails or scratch. Whole-layer readiness needs only the nonresident remainder, but it cannot assume Qwen's ring ceiling. SWA demand instead follows each selected window plus legitimate padding/tails. Measure the actual host/device bytes; do not reserve a full-history SWA layer from logical context alone.

When a complete missing layer does not fit, retain the valid native path. A separately qualified bounded page-wave path may eliminate gathers while keeping the original wave intervals, native block IDs, continuation records and ordered finalizer. The backend's wave-local page map support is reusable; the host reader currently attempts whole-layer pages before native waves. Do not claim whole-layer execution or a full native grid for a partial-ready wave.

Canonical histories stay in host storage. Physical resident/ring placement can change through certified leases and the existing relocation path. Page addressing must not concatenate requests into one sequence, erase native holes, alter shared-prefix visibility or change absolute key positions to obtain a speedup.

## Implementation roadmap

G0-G6 retain their original identifiers and qualified closure. G7 is a new portability extension. Completed experiment receipts are evidence for the design; they do not complete a production phase. A phase closes only when its repository implementation, tests, measured controls and documented limits are reviewable together.

| Phase | Result | Prerequisite | Current status |
| --- | --- | --- | --- |
| G0 | Reproducible references and a failing production-port test matrix | Recorded experiments | Complete: frozen references, independent RED oracles and fresh layer profiles |
| G1 | Native-dispatch D512 producer/consumer span kernel | G0 | Complete: normal dispatch, exact state/output, sanitizer/resource checks and matched speed retention |
| G2 | D512/GQA8 direct pages, including small query counts | G1 | Complete on qualified SM120a/Q8V4: factory, reader, device checks and matched model retention |
| G3 | Qualified D256/GQA2 SWA execution and page opportunities | G2 | Complete at recorded scope: native geometry, bounded storage/shared reads and complete-cost decision |
| G4 | Whole-layer readiness, bounded fallback and request lifecycle | G2; extend to G3 geometries as qualified | Complete at recorded scope: capacity, many-source, cache, final-source vision and admission/cancellation |
| G5 | Measured attribution, single-active parity and Qwen regression protection | G1-G4 | Complete at recorded scope: attribution, both 192-point parity grids and Qwen controls pass |
| G6 | Quant/architecture coverage, reproducible sweeps and release qualification | G5 | Finalized for the qualified release scope; platform/hardware limits remain explicit |
| G7 | Portable D512 C1/C2/C4 direct-page decode for Q8V8/Q8V4/Q4V4 | G6; scoped portability experiments | Complete at the documented local scope; physical older GPUs and platform limits remain explicit |
| G8 | Qualified Blackwell C8 span/page kernels for K8V8/K4V4 | G7; compile feasibility | Complete at the documented local scope; [TDD stages and acceptance](gemma4-blackwell-c8-formats-plan.md) |

Implement G0 -> G1 -> G2 first and repeat the measured controls before expanding the kernel set. G3 must establish whether SWA page reads are profitable. G4 preserves a correct native fallback regardless of that result. A rejected SWA optimization can close its investigation with retained measurements; it cannot be reported as a page-acceleration pass. A missed throughput target remains open even when numerical fallback is correct.

### Work and evidence contract

- Begin each subphase with a failing regression against an independently frozen parent, or an explicit unsupported-capability check for a new path. Tests must fail for the intended reason; a missing model, compiler error or OOM is not the numerical RED oracle.
- Reuse the existing native attention, page/span, reader, geometry and server fixtures. Add focused cases to them rather than another testing framework, allocator, scheduler or page-ownership system.
- Make each completed subphase a separately reviewable change. When committing the implementation, use a title-only commit per finished subphase, preserve the tested parent, and update its checklist and evidence together. This planning update does not start implementation or authorize deployment.
- Compare intermediate partials, ordered fixups, canonical continuation records and final output bytes against an independent native reference under the same conversion policy. Include the native state-ID table regression; matching final logits alone is insufficient.
- Keep successful timing measurements immutable. Do not add warmups, reverse-order timing or automatic retries. Fix a failed/crashed run, preserve its logs and resume only missing/invalid measurements. Keep profiler and sanitizer processes separate from scored timing processes.
- For each subphase record source/build/library hashes, compiler flags, device and compiled target, test commands/status, resource quotes, actual dispatch/fallback and benchmark settings. Hardware-counter restrictions remain explicit.
- Preparation belongs before arena admission. Reuse the current workspace/gather leases and lifecycle rules; do not conceal a late allocation behind an additional arbitrary margin. The established 16 MiB CUDA-graph reserve remains a separate, once-applied fitting policy.

### G0 - Freeze references and turn the prototype into repository tests

**Result:** a reproducible parent/control and tests that distinguish native, zero-only, page-only and combined execution.

#### G0.1 - Preserve existing evidence

- [x] Record the selected zero-spill and combined-page sources, module hashes, resource reports, numerical/sanitizer logs and failed experiments.
- [x] Preserve the fresh three-slot four-way comparison, four-slot pair, and single-active 8K/64K controls with their exact scope.
- [x] Record the frozen backend's legacy page opt-in and Q8V4-only page support separately from current V3 capabilities.
- [x] Freeze a clean, optimized repository baseline at the implementation start. Verify relevant native sources against the old reference and list every difference; do not label the complete runtimes identical from an attention-only comparison.
- [x] Preserve SWE A/B/C/D instance/token-bank identifiers, tokenizer/model/projector/draft identities, command lines and source/build hashes in a portable experiment manifest.

G0.1 evidence: [portable reference manifest](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-production-reference-20261209.json). The clean Release build and six CPU controls pass (101,505 counted assertions plus page-plan assertions). GPU numerical/resource qualification remains in G0.2. Headless qualification disables both UI build and prebuilt provisioning after an incompatible downloaded UI bundle was rejected; CUDA sources and optimizer flags are unchanged.

#### G0.2 - Add the independent RED matrix

- [x] Move the private numerical fixtures into `test-kv-stream-vector-spans.cpp` and the existing page/geometry tests. Keep native evidence independent of the candidate dispatch/factory.
- [x] Reproduce unsupported D512 page preparation, physical/logical thread mismatch, missing state-ID initialization and unprepared geometry/format admission as focused failures.
- [x] Cover D512 native C1/C2/C4/C8, query counts 1/2/3/4/8/12/16/256, dense/compact masks, both conversion policies, holes, tails, shared rows and independently strided K/V storage.
- [x] Add invalid shape/count/type, alignment/extent, aliased grant, stale generation and preparation-failure checks. Rejection must preserve public output, receipt and caller-owned state.

G0.2 evidence: [operator qualification record](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g0-operators-20261209.json). The 52 native profiles produce 156 independent byte oracles (3.56 GB), and separate parent replays match all bytes. Positive initialization/operator checks pass 2,542 counted assertions plus CPU page-plan checks. Four intended RED witnesses reject missing pages/resources/preparation and the archived checkpoint-map defect. These are fixture receipts; optimized runtime paths and throughput are still pending.

#### G0.3 - Locate remaining work by layer role

- [x] G0.3a: reproduce and fix the native two-slot target-only workspace failure before comparing kernels. Keep the measured arena capacity, native successful placements and allocation guards; qualify shrinking masks, scheduler copies, numerical output and model controls.
- [x] Profile native full-attention and SWA layers separately for target-only/MTP3 with one/two/three/four selected slots. Record actual native geometry, logical columns/live rows, resident/ring bytes, gather bytes, grid sizes, copy waits and host gaps.
- [x] Include identity and post-parallel sparse single-source projections. Distinguish shared-KV storage owners from attention consumers and read-only MTP access.
- [x] Record a low-memory configuration where whole-layer readiness fails, alongside the successful 64K aggregate configuration. Do not infer ring readiness from total logical context alone.

**Exit:** checked-in fixtures reproduce the intended parent failures, fresh native controls pass, and a role/geometry table identifies which operations each later phase can accelerate. Deliver the manifest, test registrations and a short profile report; do not score instrumented rates as model throughput.

G0.3a evidence: [workspace regression qualification](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g0-workspace-20261209.json). A smaller full-attention mask moved an inplace activation into the middle of the 3,090,432-byte graph grant, stranding the final 2,097,152-byte logits tensor. A metadata-only retry places inputs and scheduler copies from the range end; it preserves the original placement whenever it fits. The two-slot case completes at the original 2,464 MiB arena. All allocator cases pass without skips, including 80 new shape/offset/input combinations and exact CPU results with guard bytes. One-slot target/MTP controls retain all 256 output tokens and MTP counts. This host-allocation correction changes no attention kernel and is not a throughput claim.

G0.3 evidence: [fresh profiling record](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g0-profiles-20261209.json). Fourteen valid decode-only Nsight captures cover target/MTP, one through four selected slots, 64K aggregate streaming, asymmetry, cached single-source continuation and a 1,408 MiB arena. Callback metadata covers the whole request; unavailable plan fields are not classified as vector kernels. CUDA copy bytes and gather launch/time measurements are distinct from a representative decode-gated gather counter, which preserves all 256 output tokens per slot. Unattributed device gaps are not automatically CPU bottlenecks, and register counts alone do not prove spilling. This completes baseline diagnosis, not optimized throughput qualification.

### G1 - Productize the selected D512 span kernel

**Result:** the measured larger kernel runs through normal backend dispatch, with native continuation state and no private launch interception.

#### G1.1 - Make physical and logical geometry explicit

- [x] Replace the private `threadIdx`/`blockDim` macros and CUDA launch interceptor with explicit producer/consumer roles and logical math-thread coordinates.
- [x] Keep 512 physical threads, 256 logical math threads and the measured 48/208 register budgets for qualified SM120a C8/Q8V4 execution. Preserve feature visitation, native block IDs and checkpoint indexing.
- [x] Preserve the measured paired publication/retirement barriers. Add a failing synchronization case for early staging reuse or barrier-generation lapping; retain the uniform initialization barrier.
- [x] Keep native C1/C2/C4 and unsupported C8 executions valid. Select by actual shape, conversion policy, resources and compiled capabilities, without a model-name or slot-count shortcut. Retain the selected prototype's Q8V4 C1/C4 format specializations as well as its C8 role kernel; omitting the companion changes would not reproduce the measured zero-only control.

G1.1 evidence: [normal span qualification](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g1-span-qualification-20261209.json). The complete dependency-tracked build needs no private header macros, kernel overlay or launch interception. All six new specializations have zero compiler spills; the 16-byte automatic frame remains. All 92 native-byte profiles, 22 positive sanitizer processes, model controls and existing D256/page/resource regressions pass. An isolated shared-bank reuse defect produces explicit racecheck errors through normal dispatch. Standard Nsight observes 400 production role launches with 512 threads, 128 entry registers and 16 KiB static shared storage. Speed retention remains open in G1.3.

#### G1.2 - Quote and prepare the complete kernel

- [x] Account for static plus dynamic shared memory, descriptors, role register limits, entry launch bounds, fixups and original logical checkpoint storage. Physical threads must not double checkpoint or recurrent-state storage.
- [x] Prepare general/dense and guarded/unaligned variants, first/last speculative batch widths and fallback kernels before arena admission. Inject partial preparation failure and verify retry without publishing incomplete readiness.
- [x] Add resource-boundary checks, including one-byte-short shared-memory rejection. Record the remaining automatic stack separately from compiler spill stores/loads.

G1.2 evidence: [resource admission qualification](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g1-resources-20261209.json). The normal application quotes 100,136 total shared bytes for encoded C8 spans. A 100,135-byte limit rejects preparation/execution without changing requirements, output or scratch; restoring exactly 100,136 permits an identical output/state replay. All 15 assertions pass without skips. The independent native parent fails the named missing-bank quote assertion. G1.1's complete variant preparation, logical-state proof and zero-spill resource reports remain applicable; the kernel library is unchanged.
- [x] Build unsupported compiled targets through existing guards/fallbacks. Do not emit SM120a-only instructions into generic or older kernels.

#### G1.3 - Reproduce the span controls

- [x] Repeat the frozen native output/checkpoint matrix through ordinary repository dispatch, including encoded and prepared delivery and bounded continuation waves.
- [x] Pass memcheck, racecheck and synccheck for dense/general policies, short tails, long repeated handoffs and multiple native output tiles.
- [x] Repeat the single 8K/64K and three/four-slot controls at unchanged arena/settings. Verify actual optimized dispatch and exact output IDs/draft counters.

**Exit:** no private header macros, `LD_PRELOAD` or launch interception is required for this path; both C8 policies retain zero compiler spills; all state and sanitizer checks pass. At the frozen points, target retention within 3% of the matched selected prototype and investigate any miss. Keep an explicit native fallback for every unsupported case.

G1.3 evidence: [matched controls](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g1-span-performance-20261209.json), [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g1-span-performance-20261209.csv). All four points retain at least 97% of both references with exact 512-token outputs and draft counters. Normal throughput is 69.43/37.56 tokens/s for single 8K/64K, 31.76 aggregate for three 21,845-token histories and 48.35 for four 16K histories. The multi-slot improvements are 19.57%/19.21% over native and 2.58%/2.53% over the retained prototype. These are span-only attribution controls with temperature 1; complete aggregate-scaling claims remain G2-G6.

### G2 - Integrate D512/GQA8 direct-page attention

**Result:** ready full-attention KV is read directly from resident/ring storage using native query geometry and the G1 C8 kernel.

#### G2.1 - Factory, readiness and load policies

- [x] Extend the existing page factory/launch adapter with dimension/group-aware selection. Instantiate D512/G8 C1/C2/C4/C8; retain existing D256/G8 behavior.
- [x] Key preparation and readiness by the effective device/compiled target, K/V pair and kernel geometry/implementation needed by execution. Preparing Qwen D256 must not admit unprepared Gemma D512, or the reverse.
- [x] Share the existing quote, plan and fixup helpers. Avoid a second host implementation of native scheduling/layout like the private experiment adapter used.
- [x] Establish independent bit oracles for both D512 feature halves, quant conversion, zero rows, page crossings and independent K/V strides before attention tests. Preserve the selected feature order.

G2.1 evidence: [normal page-factory qualification](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g2-page-factory-20261209.json). The initial supported D512 family is actual GQA8/Q8V4 on the qualified SM120a build. All four column geometries and both policies prepare before atomic family publication; a second-attribute failure and retry prove D256 readiness cannot leak into D512. The 120 independent row-load bit pairs pass before integration. All 92 normal page/fallback profiles match 276 frozen native snapshots: 80 eligible whole-layer page calls must execute, while 196 bounded/prepared steps retain native execution. D256 GQA6/GQA8 page and G1 resource regressions pass. Compact masks retain physical validation separately from logical family selection. All eight page variants compile without spills; C8 uses 99,968 total shared bytes. Model dispatch and speed acceptance remain open.

#### G2.2 - Whole-layer reader integration and small queries

- [x] Reuse `attention_pages`, aggregate ownership and existing metadata grants. Require the actual missing pages to be ready; gather eligibility from actual geometry rather than configured slot count.
- [x] Use native D512 C1/C2 for small admitted MMA operations. A two-slot target-only Gemma operation has an explicit reader test and actual C2 model dispatch receipt.
- [x] Keep Qwen's one-/two-row D256 vector path native. Do not remove the common three-row gate globally or force Qwen into MMA to admit Gemma; any Qwen vector-page optimization is separate work.
- [x] Preserve original block partitions and ordered uniform/general fixups. Initialize native state-ID metadata exactly, including whole-layer calls that do not read checkpoints.
- [x] Reject unsupported/unready views before mutation. Prove eligible calls execute a full native grid without an intermediate global KV gather, and that invalid/oversized maps retain native execution safely.

G2.2 evidence: [reader/admission and real-model dispatch](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g2-reader-20261209.json). D512 two-slot, three/four-slot and sparse single-source reader profiles preserve native output, ownership and retirement, with positive full-grid/no-gather receipts. One-byte-short metadata rejects without mutation across the 92-profile frozen matrix. Qwen small queries retain vector geometry and existing multi-format reader controls pass. Valid unscored model traces confirm native C2 target-only and C4 cached verification; all generated tokens/draft counts, including three-slot MTP, match the independent parent. The three-slot Nsight trace has raw-event string processing errors, so its partial counts/timings are discarded pending recapture. C1 execution is fixture-qualified, not claimed from the cached model trace. Page sanitizers and throughput remain G2.3.

#### G2.3 - Numerical and model acceptance

- [x] G2.3a: reject disabled compiled-pair and FA configurations before preparing Gemma factories. Use actual backend definitions in the device-free regression test and preserve all enabled kernel instructions.
- [x] G2.3b: port and pass the 18-profile/345-assertion private matrix against the independent reference; extend it to compact interval masks, shared rows and resource/ownership failures.
- [x] Pass the component and reader sanitizer matrices. Require a positive page count for eligible tests; a successful fallback is not an acceleration pass.
- [x] G2.3c: run the four-way native/zero/page/combined attribution case at approximately 64K total history using production dispatch.
- [x] Add fresh two-slot 32K+32K controls for target-only and MTP3. Repeat three/four-slot and single-active controls, with exact token IDs/draft counts and fixed arena.

G2.3a evidence: [build capability regression](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g2-build-gates-20261209.json). Disabled-pair value 0 and FA-disabled profiles reproduce the parent failure and pass with corrected guards. The default CTest uses backend compile definitions and runs without a CUDA device. All 14 enabled variants preserve their exact SASS instructions/encodings. This build-only subphase does not complete G2.3 sanitizer/model/performance acceptance.

G2.3b evidence: [shared-row and device qualification](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g2-device-qualification-20261209.json). Four new shared-row profiles produce 12 snapshots independently replayed by the unoptimized native backend. All 50 positive sanitizer processes pass. Lifecycle race/sync checks target attention and gather kernels while the deliberate producer-delay GEMMs run normally; unfiltered lifecycle memcheck and full numerical checks remain. A same-bank fault produces actual page-kernel race reports with those filters. The full-process instrumented model profile hit a graph-instantiation OOM; unprofiled fixed-arena controls and complete attribution remain G2.3c rather than being counted as a pass.

G2.3c evidence: [graphs-on matched controls](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g2-performance-20261209.json), [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g2-performance-20261209.csv), and separate [operator profiles](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g2-operator-profile-20261209.json). All 16 runs preserve every output ID/draft counter and pass the 97% floors. Three/four-slot throughput rises 26.56->58.51 and 40.59->86.10; two-slot target/MTP rises 14.32->51.83 and 16.96-> 35.46. Single 8K/64K stays within 1%. The original arena and CUDA graphs remain enabled for scoring. Graph-disabled diagnostic traces avoid the instrumentation OOM and preserve the graphs-on outputs, but do not establish graphs-on timing shares. They identify thousands of small D512 committed-read waves; G4 is prioritized within its existing G2 prerequisite. Complete context/cohort scaling remains G5/G6.

**Exit:** clone-built binaries reproduce the D512 page benefit with normal dispatch and the prepared resource set. Small-query Gemma and small-query Qwen follow their own native geometries. Performance retention at the recorded prototype points targets 97% or better under matched settings; a miss stays under investigation. D256 page numerical regressions remain blocking.

### G3 - Qualify and optimize Gemma's SWA path

**Result:** SWA uses its actual bounded visible history efficiently, with page acceleration only where it beats the qualified native choice.

#### G3.1 - Derive the native GQA2 geometry

- [x] Freeze each observed D256/GQA2 vector/MMA geometry for target-only and MTP verification, including query-count boundaries and partially filled query tiles.
- [x] Audit native selection for wider GQA2 query tiles, including C16/C32 if selected. Existing continuation-layout admission accepts only C1/C2/C4/C8; do not widen the factory while leaving layout, quote or checkpoint validation inconsistent.
- [x] Separate resident-only SWA operations from streamed/aggregated ones. Measure whether gathers, page-map construction, zero-filled projection or native math dominates at the actual 1,024-token window. The archived three-slot capture already shows ordinary D256 C16/G2 SWA with a full 140-block grid; reprofile after D512 integration before extending streaming admission to this path.

#### G3.2 - Implement only justified load paths

- [x] Reuse native-compatible encoded loads for admitted MMA geometry, with allocation/preparation tests. Use pages when physical layout requires them; read an existing bounded device allocation directly when that is cheaper. Do not pad GQA2 to eight heads or change tile/reduction order to reuse D512/Qwen kernels.
- [x] Retain native vector execution for small-query SWA unless a separate vector-page kernel has independent numerical and performance evidence.
- [x] Preserve window positions/masks across wrap and pruning, pending appended rows, shared-KV aliases and read-only draft access. Validate image/text and noncausal visibility where already supported.
- [x] Keep host canonical history and bounded SWA storage rules intact. Count visible encoded bytes and legitimate padding/tails; never allocate a full-context SWA KV layer from its logical extent.

#### G3.2a - Read the existing resident allocation directly

- [x] Compare native conversion, pages and direct encoded reads at actual 32/16 heads and 1K windows. Preserve independent native bytes before admission; retain C32 native execution when new C32 variants miss the spill requirement.
- [x] Test actual production metadata (`n_kv_max=0`) as well as an explicit1K bound. The mask remains authoritative. Require a real-model positive dispatch witness rather than treating native fallback as acceleration.
- [x] Remove FP16 projection allocation only for the admitted operator. Cover 64 bounded-hint and 80 zero-hint window/dense/noncausal profiles,unsupported allocation guards and all three device sanitizers.
- [x] Prepare all six C4/C8/C16 and conversion-policy variants before first use. The observed-only parent must fail; subsequent query/layout changes must not repeat initialization.
- [x] Retain exact model IDs/draft counts and 97% throughput floors at all five matched controls. Preserve existing native/page machine code and disabled-build/CPU controls.

Evidence: [resident SWA receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g3-resident-swa-20261209.json), [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g3-resident-swa-20261209.csv). Direct bounded reads avoid unnecessary page metadata and whole-FP16 projections. Queries 1/2 and wider C32 remain native; no continuation quote/checkpoint geometry is widened. Additional visibility, shared-reader and asymmetric evidence is summarized by G3.2b and G3.3 below.

#### G3.2b - Qualify bounded storage reuse and shared reads

- [x] Reuse one bounded 2,048-row allocation/graph across six logical frontiers, including wrap boundaries and positions beyond 64K. Keep the actual 1K mask window and zero production hint.
- [x] Exercise two readers of the same encoded rows with different frontiers, native one-query and accelerated three-query alias reads, both layout policies and causal/noncausal visibility.
- [x] Freeze independent native outputs and replay them before comparison. Require exact repeated output, no effect from invisible-row poisoning and a positive visible-value mutation witness.
- [x] Pass all 32 profiles and all three CUDA sanitizers without kernel filters. Keep full host-cache pruning,real-image and changing-server-cohort qualification separate.

Evidence: [bounded storage/shared-read receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g3-swa-lifecycle-20261209.json). All 384 shared-reader outputs across 192 logical states match the independent native bytes. The production CUDA backend is unchanged; no GQA2 continuation geometry is widened.

#### G3.3 - Measure the complete cost

- [x] Compare native versus page loading, complete attention including metadata/fixup, and model throughput. Use real window sizes, one/two/three/four requests and symmetric/asymmetric histories.
- [x] Pass byte-exact output/continuation tests and all three CUDA sanitizers across window advancement and shared-source cases.
- [x] If page reads lose, retain native dispatch and document the measured decision. Do not force them on to claim broader page coverage.

**Exit:** each observed SWA geometry has a tested native or accelerated choice and explicit visibility/storage ownership. Close the optimization only with measured benefit, or close the investigation with a documented native-retention decision. An unexplained SWA slowdown or numerical/layout mismatch remains open.

G3.3 closure: [complete-cost and evidence audit](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g3-complete-cost-20261213.json), [historical component means](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g3-complete-cost-20261213.csv). The retained choice reads the existing bounded allocation directly for admitted 3-16-query ordinary operations; vectors, C32 and unsupported formats stay native. Five matched model controls retain exact IDs/counts and gain 1.05%-8.28% over the pre-SWA candidate. The page/direct component study includes cold first executions and graphs-OFF host work, so it is not promoted as steady production throughput. Checkpoint/live-window, shared-reader, real-vision and asymmetric receipts retain their original scopes. This closes the retained local-attention investigation; final G4-G6 integration/release gates remain open.

### G4 - Readiness, bounded waves and request lifecycle

**Result:** full/SWA readers remain correct and efficient when layers cannot all be ready at once or the selected cohort changes.

#### G4.0 - Remove measured committed-read fragmentation

- [x] Reproduce the current admitted Gemma assistant read on a nonzero owning layer as a focused failure: valid committed data still takes page-sized native waves. Preserve independent native output/state bytes and actual source admission.
- [x] Allow an explicitly frozen committed-layer range to reuse aggregate readiness/page execution. Prepare only declared layers; retain source generations, mirror epochs, lease ranges, producer completion and reader retirement. Do not impersonate a layer-0 writer frame or schedule unrelated layers.
- [x] Keep committed reads outside target policy training, preserve the original serial policy and avoid an extra KV bank. Retain bounded native fallback when the missing working set cannot fit or a proof is unavailable.
- [x] Require positive full-grid/page receipts for eligible C1/C2/C4 reads, plus no intermediate gather. Cover unready capacity, gaps/shared rows, revoked admission and mirror epoch, reader retirement and repeated target/read-only/target transitions; exact capacity and broader epoch/cohort stress remain G4.1/G4.3.
- [x] Pass focused numerical/lifetime/sanitizer checks and matched two-/three-/four-slot MTP3 controls, with exact IDs/draft counters. Preserve single-active 8K/64K retention and measure actual kernel-count reduction.

The G2 diagnostic two-slot interval contained 23,130 D512 runtime launches at 4-8 blocks, versus 300 full-grid target page launches. At that baseline, `reader_admission` selected synchronous attention and pipeline initialization began only at layer 0. This measured issue justified G4.0 before completing the lower-cost SWA investigation. G3's remaining numerical/window/format coverage is retained.

G4.0 evidence: [qualification/performance record](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-committed-read-20261209.json), [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-committed-read-20261209.csv). The existing committed-read frame reuses placement and prepares only its owning layer. All focused source/lifetime/epoch/native-bit controls, six CUDA sanitizer processes and six CPU suites pass. Matched MTP3 throughput rises 35.46->72.68, 58.51-> 100.53 and 86.10-> 139.94 for two/three/four requests; single-active 8K/64K retains its floor. A valid separate operator trace replaces the 23,130 small waves with 90 original-grid C2 page launches. All outputs/draft counters remain exact; no new CUDA kernel or KV bank is introduced. Broader G4.1-G6 requirements remain open.

#### G4.1 - Prove demand, capacity and ownership

- [x] Test exact-fit and one-page-short D512 ring demand, counting resident rows separately. Qualify SWA resident-view visibility and window/wrap bounds; the retained SWA path has no nonresident ring demand to size.
- [x] Use device-resident data directly. Preserve adaptive aggregate sizing and the original serial policy; do not add an unconditional second KV bank or fixed double-buffer minimum as a shortcut.
- [x] Verify producer completion before reads, all active readers before overwrite, shared-alias lifetime and next-layer prefetch. Exercise delayed host producers, multi-wrap reuse and mixed head dimensions.
- [x] Trace native/gather/page fallback when the complete missing layer cannot fit. An unavailable live row must never be encoded as a zero row.

Evidence reconciliation: [readiness audit](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-parent-audit-20261213.json). The delayed-producer, ownership and fallback proofs are in G2; G4.1a/b add the explicit capacity boundaries and G3 supplies resident SWA/window qualification. Each sanitizer and runtime scope is preserved. This closes these readiness requirements, not the final performance or release gates.

#### G4.1a - Qualify the committed-reader capacity boundary

- [x] Preserve the admitted read-only placement and test 47/48 physical live pages against 39 resident pages and an eight-page ring. Charge only the nonresident tail, independently of holes in the native projection.
- [x] Require one original full-grid page call and no gather at exact fit. One page short must retain native continuation and match the independent final output bytes.
- [x] Cover C2/C4/C8, ordinary/compact masks, interleaved/holey columns, policy invariants, retirement, canaries and mirror revocation.
- [x] Pass normal execution and all three CUDA sanitizers on all 24 profiles. Keep the production backend unchanged and leave broader G4.1 requirements open.

Evidence: [capacity receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-capacity-20261209.json). Both boundaries pass 4,899 normal assertions and every device tool. This is qualification of existing behavior; no new intermediate-checkpoint golden corpus or performance gain is claimed.

#### G4.1b - Qualify the single-source boundary and C1

- [x] Test a single committed source with 18 resident pages per layer and an eight-page ring. Histories of 26/27 physical pages require exactly eight/nine streamed pages.
- [x] Preserve native execution for the contiguous single-source case. At exact fit, require one original-grid page call without gathering for nonidentity coordinates; one page short retains native continuation.
- [x] Cover C1/C4/C8, compact/dense masks, leading gaps, scattered/permuted coordinates, final native bytes, policy invariants, canaries, retirement and mirror revocation.
- [x] Pass all 36 profiles and all three CUDA sanitizers without changing the production backend. Keep broader G4.1 requirements open.

Evidence: [single-source capacity receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-single-capacity-20261209.json). All 3,044 normal assertions pass. Together with G4.1a this covers the admitted D512 C1/C2/C4/C8 capacity boundaries; resident-only SWA introduces no nonresident ring demand.

#### G4.2 - Add bounded pages only if needed

- [x] Record whether whole-layer rejection materially limits the measured long-context profile. G4.2a finds no later-operation fragmentation that justifies a new bounded-page kernel.
- [x] Retain existing native continuation bounds, global coordinates, checkpoint/state IDs and independent golden coverage. New wave-local page maps remain conditional on implementing bounded pages.
- [x] Retain the existing fail-before-write metadata/grant/range rejection and drain/retirement tests. Additional bounded-page acquisition fault tests remain conditional on a future kernel.
- [x] Record the measured deferral and native coverage without waiving any failing long-context performance target.

The [readiness audit](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-parent-audit-20261213.json) reconciles these conditional requirements with G4.2a. No bounded-page implementation or unrun page-wave test is claimed. Reopen this decision if later measurements identify a capacity bottleneck.

#### G4.2a - Qualify long-history host-wave behavior

- [x] Run four natural histories of 64,768 tokens with 512 outputs each; compare every output ID and draft count against the preserved independent execution.
- [x] Validate the forwarding-only counter probe on the existing short control and separate initial input-extent callbacks from later grown histories.
- [x] Record actual full-grid page submissions and existing bounded-native fallback coverage. Defer new bounded D512 page waves when the measured later target operations already use one page submission each.
- [x] Keep host callback counts separate from GPU timing/phase attribution and retain the final long-context throughput gate in G5/G6.

Evidence: [long-history decision](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-long-decision-20261209.json). All 2,048 long-run tokens and draft counts match. Once history grows beyond 259,072 input tokens, all 1,850 observed 16-query full-attention operations use one original 70-block page submission each. Initial-extent native waves must not be averaged into a claimed steady-decode fragmentation rate. No bounded-page production change is justified by this profile; revisit only if subsequent measured performance or lifecycle evidence requires it.

#### G4.3 - Qualify changing requests and phases

- [x] Exercise append, rewind, cancellation, slot reuse, prompt-cache hit/miss, image -> prefill -> decode and prefill admission while another slot is prefilling.
- [x] Exercise selected cohorts 1 -> 3 -> 2 -> 1, sparse logical IDs and a single continuation after parallel prefill. Preserve sparse native coordinates instead of compacting them for speed.
- [x] Test more than four selected sources with short synthetic histories and larger configured capacities. Query-tile packing and physical thread count must not become a logical slot limit; unsupported shapes use valid native fallback.
- [x] Prove output, receipt, lease generation, arena canaries and original partial/checkpoint bytes through lifecycle tests and the existing sanitizer fixtures.

Parent reconciliation: the cached, real-vision, checkpoint-prefix and final admission/cancellation subphases below supply the corresponding lifecycle checks. The [real nine-slot short-cohort receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-short-nine-model-20261213.json) adds actual configured-nine scheduling with 576 exact candidate IDs, supplementing the independent five-/nine-source device fixtures. Preserve each receipt's model, sanitizer and hardware scope; full nine-request contexts and strict full-model profiles beyond available RAM are not claimed.

#### G4.3a - Qualify short source sets beyond four

- [x] Exercise five and nine independent sources with four/eight query rows each (20, 36, 40 and 72 total rows). Preserve native tiles, block IDs and logical checkpoint geometry.
- [x] Cover ordinary/compact masks, interleaved/holey coordinates, page execution without gathering and valid native replay fallback. Match independent native final-output bytes and retain canary/reader checks.
- [x] Pass all 16 profiles and all three CUDA sanitizers. Keep the production backend unchanged.
- [x] Record the limit explicitly: this is a short resident-source unit qualification, not proof that nine full-model requests fit this card. Many-source streaming, changing cohorts/phases and larger configured servers remain open.

Evidence: [many-source receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-many-sources-20261209.json). All 2,292 normal assertions pass; the original native grid handles up to 72 query rows without treating the 512 physical role threads as a logical slot limit.

#### G4.3b - Qualify a cached nonzero-slot model continuation

- [x] Run three distinct 8K SWE prompts with 512 outputs each, then continue the returned A slot using its prompt plus generated tokens.
- [x] Require an actual one-selected-slot continuation in nonzero slot 3 and at least 8,703 cached tokens of the 8,704-token prompt.
- [x] Match all 2,048 output IDs, draft/integer counts and prompt hashes against an independent current-V3 execution,with CUDA graphs enabled.
- [x] Keep configured-one parity,cancellation and broader lifecycle coverage separate from this unscored qualification.

Evidence: [cached model receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-cached-model-20261209.json). The retained CUDA backend is unchanged.

#### G4.3c - Qualify real vision and changing model cohorts

- [x] Run text -> three actual image encodings -> text -> reused nonzero-slot requests in one server lifetime, with selected cohorts 1 -> 3 -> 2 -> 1.
- [x] Cover target-only and MTP3 with the same greedy sampler, common arena and 512 outputs per request. Match all 7,168 logical-request token IDs and draft/integer counts between current-V3 and retained builds.
- [x] Require positive encoder weights/tokens and all vision grants returned. The 128px source image executes as 768px/256 image tokens; a literal text placeholder or loaded-only projector cannot pass.
- [x] Retain the tested image geometry and API protocol. Keep cancellation,prefill-admission timing,maximum image capacity and the full performance matrix open.

Evidence: [vision/cohort receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-vision-cohorts-20261209.json). Six actual encoder phases per build return their grants, and both modes finish the 1/3/2/1 sequence with exact output trajectories.

#### G4.3d - Preserve paired checkpoint-prefix coordinates

- [x] Reproduce native-row relocation after independently trimming two saved request prefixes, using an independent native full-cache suffix-removal oracle.
- [x] Preserve valid nonoverlapping global rows and combine valid saved cursors with native's earliest-freed-row rule. Keep bounds, overlap and unavailable-state fallbacks.
- [x] Cover configured-two and configured-four sparse slots 0/3 across Q8V4/Q8V8/Q4V4, and retain the existing single/sparse checkpoint continuation tests.
- [x] Pass all twelve normal, CUDA memcheck and synccheck profiles. Record the full-model race instrumentation host OOM as unqualified; do not count its partial zero-hazard output as a pass.

Evidence: [paired-prefix receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-paired-prefix-20261212.json). The new paired oracle checks restored full-cache metadata, not full neural continuation or SWA serialization equivalence. Independent CUDA operator/ownership race tests remain separately qualified; no kernel, GPU allocation or checkpoint format changes here.

#### G4.3e - Recheck final-host late admission and cancellation

- [x] Run target-only and MTP3 native-attention/retained pairs for late-prefill admission, late-decode waiting, prefill cancellation and decode cancellation at a 32-token floor.
- [x] Preserve sparse logical slots 0/2/3, finite probabilities and all 9,216 completed candidate token IDs. Require identical generation settings and uncancelled integer work.
- [x] Compare the cancelled decode prefix and four 16-token retries. Retain timing-dependent cancellation work differences explicitly and make no matched-throughput claim for them.
- [x] Correct the private comparison parser's progress-placeholder error by replaying saved raw output; preserve valid generated token zero and every original artifact.

Evidence: [final-host lifecycle receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-final-lifecycle-20261213.json). These are short-history lifecycle checks, separate from large-context speed/parity and the final SWE curves.

**Exit:** no stale read, early ring reuse, duplicate visibility or public mutation on rejection; adaptive capacity handles actual per-layer aggregate demand. Whole-ready and capacity-constrained paths both have numerical/lifetime receipts. No extra scheduler, authoritative host-history relocation or slot-specific ring policy is introduced.

#### G4.3g - Qualify an actual nine-slot short model cohort

- [x] Configure nine slots and require nine distinct 128-token prompts, a positive common decode interval and actual selection nine under target-only and MTP3.
- [x] Match all 576 candidate IDs, sampler settings and integer work counts against the same-host native CUDA controls. Preserve clean teardown and finite probability checks.
- [x] Keep the explicit short-context/text-only/common-arena scope separate from full-context performance or maximum capacity.

Evidence: [nine-slot model cohort](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g4-short-nine-model-20261213.json). Both modes complete 32 outputs per request at a 4K combined budget. This closes the larger configured-server lifecycle check on this card without inferring that nine long contexts fit it.

### G5 - Attribute gains and enforce regression limits

**Result:** production dispatch retains the prototype benefit, preserves one-active-request speed and leaves existing Qwen behavior intact.

#### G5.1 - Complete the matched attribution table

- [x] At the same arena, compare V3, zero-only, page-only and combined for the approximately 64K aggregate point, now including two slots and both target-only/MTP3.
- [x] Add 32K+96K, 1K+128K and 32K+32K+64K workloads when their combined budget permits. Use A/B/C/D prefixes and identical inputs within each before/after pair.
- [x] Record full/SWA attention time, total helper/metadata/fixup time, gathers, native blocks, page calls, transfers and host waits in separate attribution captures. Scored throughput stays uninstrumented.
- [x] Report phase/arena activation time separately from fixed-plan decode time. Split intervals whenever selected slots, decode parallelism or the arena plan changes.

The [final operator/phase capture](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-final-operator-attribution-20261214.json) and [table](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-final-operator-attribution-20261214.csv) qualify this attribution at two 32K histories on the recorded 5bb application. Both graph-disabled profiles preserve all 1,024 output IDs/settings/work counts. Actual committed layout snapshots remain stable throughout each sampled decode interval; no phase activation occurs inside it. Kernel/copy interval unions, inclusive CUDA waits and whole-request activation/park envelopes are reported separately. Generic row/rectangle and sampling gathers are not mislabeled as streamed-KV gathers. This capture is not a new production throughput measurement.

#### G5.1a - Complete the two-slot kernel attribution table

- [x] Fill the missing span-only/page-only target and MTP3 controls at two 32K histories and the common 2,464 MiB arena. Reuse completed native/combined results without retiming.
- [x] Retain every output ID, draft counter,integer count and prompt identity across variants. Require the retained build to pass the 97% combined-kernel floor.
- [x] Report the G4 committed-reader and final G3 SWA additions separately from the four-way kernel ablation.
- [x] Publish the source-only page ablation against its exact G2 base,with no private overlay or production toggle. Keep asymmetric/cohort scaling and the full attribution captures open.

Evidence: [attribution receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-attribution-20261209.json), [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-attribution-20261209.csv) and [benchmark-only source ablation](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g2-page-only-ablation.patch).

#### G5.1b - Qualify asymmetric model histories

- [x] Compare current-V3 and retained target-only/MTP3 at 32K+96K, 1K+128K and 32K+32K+64K using distinct frozen SWE prefixes and a common arena.
- [x] Preserve all 512 output IDs per request,draft/integer counts,prompt hashes and sampler settings. Require every retained point to pass the 97% native floor.
- [x] Publish aggregate rates plus whole-response acceptance counters,keeping implementation comparisons separate from serial cohort scaling and timed-window acceptance.
- [x] Preserve all completed timings without warmups,retries or reverse-order passes. Keep the remaining full-grid gates open.

Evidence: [asymmetric receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-asymmetric-20261209.json) and [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-asymmetric-20261209.csv).

#### G5.2 - Enforce single-active parity

- [x] Compare one active request in `--parallel 1` against one in configured-two/three/four servers at every qualified context. Include fresh, cached and post-parallel sparse continuations and nonzero slot IDs.
- [x] Use a common fitted arena for the parity test to isolate configuration overhead. Report each path's own fitted maximum separately for deployment capacity/performance.
- [x] Require exact output IDs/draft counters and at least 97% of configured-one throughput at every matched point. Do not compensate for a failing point with gains at another context.
- [x] Record cold phase activation and graph/code preparation separately; no late loader allocation or repeated preparation should enter steady decode.

#### G5.2a - Establish fresh single-active parity controls

- [x] Compare configured-one/two/three/four servers at 8K and 64K using one active SWE-A request and a common 2,464 MiB arena.
- [x] Match prompt hashes, all 512 output IDs and draft counters under the pinned temperature-1/common-window protocol. Reuse successful configured-four references without retiming.
- [x] Require each configured-two/three/four rate to retain at least 97% of configured-one. All six comparisons pass; the largest gap is 1.42%.
- [x] Keep the remaining contexts, cached/sparse continuations, other feature/model combinations and each path's fitted maximum explicitly open.

Evidence: [seed parity receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-parity-seed-20261209.json), [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-parity-seed-20261209.csv). These are initial pointwise gates, not completion of G5.2's full matrix.

#### G5.2b - Reproduce selected/configured capacity independently

- [x] Add optional `--configured-slots` to the public sweep while preserving the existing default case grid and run identity.
- [x] Keep actual selected request counts separate from server capacity in commands, props, fitting, prefix fingerprints and measurement validation. Require a genuine single-selected decode when benchmarking one active request in a larger server.
- [x] Document common-arena parity runs and per-dataset/context 97% checks, with configured capacity visible in figures and selected-arena metadata.
- [x] Pass the parent RED/new GREEN tests and all 33 sweep/prefix tests. Keep actual full-grid GPU parity open.

Evidence: [parity reproduction receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-parity-reproduction-20261209.json) and [caller instructions](../../benchmarks/SWE-CONTEXT-SWEEP.md#check-one-active-request-in-a-larger-server).

#### G5.2c - Reduce configuration-parity failures against the original implementation

- [x] Finish all 512 common-arena parity executions and preserve all 384 comparisons, including failed points. Validate raw checksums, identical prompt hashes and sampler settings before diagnosis.
- [x] Separate output-token differences, draft-count differences and throughput misses. Do not call a completed execution a parity pass or attribute differing MTP acceptance entirely to kernel overhead.
- [x] Compare original native and retained builds under the same 8K-fresh/16K-cached prefix protocol, A/B, configured-one/two and a common 2,464 MiB arena. Preserve all 512 outputs/request and compare every output ID.
- [x] Trace actual near-prompt checkpoint creation and restoration with unchanged binaries, outside scored measurements. Both paths save 7,936/8,188-token checkpoints, but their next 8,187-token common-prefix selection differs.
- [x] Keep the full parity gate failed and the fix pending. Exact original-versus-retained agreement at these reduced controls does not qualify every context or speculative mode.

Evidence: [parity and reduced-control receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-parity-triage-20261209.json).

#### G5.2d - Qualify cached-prefix numerics and fix single-active overhead

- [x] Compare fresh requests at the target-only 136K and MTP3 128K failing contexts using common arenas and identical inputs. Separate raw one-active execution overhead from cached-prefix/draft differences.
- [x] Qualify cached-prefix differences against fresh execution and original native behavior before choosing a checkpoint-policy change. Add a reduced parent-RED test for any demonstrated state-restoration defect; preserve native bounded-window visibility and full encoded history coordinates.
- [x] Reuse existing native state/prefix facilities and arena workspace. Preserve recurrent/unsupported-model fallback; never truncate recurrent state or stale bounded rows by assuming full KV backing is sufficient.
- [x] Pass new GREEN/native state and model-token tests, then rerun changed or invalid failing cases with exact IDs/draft counts and the 97% throughput floor. Keep all unchanged successful measurements intact.
- [x] Investigate any remaining fresh/cached speed misses individually before G5/G6 closure; keep Qwen, sparse continuations, vision and multiple-selected-slot regression checks explicit.

#### G5.2d.1 - Separate fresh execution cost from cached-output changes

- [x] Run fresh SWE-A requests at the target-only 136K and MTP3 128K failure points, configured-one/two, fixed common arenas and the existing 512-output/common-window greedy protocol.
- [x] Require zero cached tokens, identical input hashes and exact output IDs/draft counts. Verify raw checksums and recompute every score without successful timing retries.
- [x] Record the remaining 14.05% target-only and 10.88% MTP execution gaps as failed performance gates, rather than attributing the earlier 41% mixed-workload gap entirely to execution overhead.
- [x] Compare these outputs with the original cached controls. Fresh configured-one matches cached configured-two at both points, so legacy cached output is not assumed to be the correct reference for a checkpoint-policy change.

Evidence: [fresh-control receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-fresh-peak-controls-20261209.json) and [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-fresh-peak-controls-20261209.csv). This diagnostic completion is not a throughput fix or complete numerical-parity qualification.

#### G5.2d.2 - Calibrate cached-prefix differences against unmodified upstream

- [x] Build the common upstream base without inference-source edits and verify all 3,765 tracked source blobs. Keep it separate from the original Oceanus kernel baseline.
- [x] Run a native no-arena 32K-budget reference for the same 8K setup/16K cached/16K fresh SWE-A requests, with 64 greedy outputs and pre-sampling top-eight probabilities.
- [x] Verify nine raw request records and six exact token/probability comparisons. Match both Oceanus fresh capacities to upstream fresh execution and Oceanus serial cached execution to upstream cached execution.
- [x] Preserve the inherited cached/fresh divergence as an explicit limitation of this reduced protocol; do not call it a newly introduced kernel defect, an all-context guarantee or a passed cross-capacity determinism gate.

Evidence: [unmodified-upstream control](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-upstream-prefix-control-20261209.json). The 32K native budget fits this card; all tested prompts and outputs fit without context shifting, and effective RoPE parameters match.

#### G5.2d.3 - Measure earlier stable-history prefetch

- [x] Reproduce missing frame-start prefetch as a runtime RED against the unchanged implementation, then implement a private trial using the existing ring and copy queue.
- [x] Pass native-exact delayed-producer, cancellation, source-admission and layout controls: 15 D512 profiles and 45 D256 profiles, with 4,986 assertions. Pass the full D512 CUDA memory check without kernel filters.
- [x] Measure fresh configured-two target-only 8K/136K and MTP3 128K controls with unchanged CUDA kernels, common arenas, 512 outputs and CUDA graphs enabled. Preserve all output IDs and draft counts.
- [x] Reject the trial after only 0.44% target and 0.17% MTP observed changes, still below the 97% native floor. Preserve its patch/runtime/results and revert its source changes; do not claim race/synchronization qualification for the rejected trial.

Evidence: [earlier-prefetch trial](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-eager-prefetch-trial-20261209.json). The retained production implementation is unchanged. Uninstrumented graph-mode controls are the next diagnostic; the full parity/performance gates remain open.

#### G5.2d.4 - Check graph-mode and profiler sensitivity

- [x] Run uninstrumented graph-disabled configured-one/two controls at the same 136K prompt and 2,950 MiB arena, preserving all 512 IDs and sampler settings against their unchanged graph-enabled references.
- [x] Verify the loaded CUDA library, actual graph-disable environment and absence of preload/profiler hooks. Keep the native baseline intact.
- [x] Record 13.38 tok/s native and 11.48 tok/s grouped: 85.79% retention. Disabling graphs does not recover the gap; do not ship it as a workaround.
- [x] Preserve the smaller-arena, instrumented timeline and prior transfer census as diagnostic evidence with explicit limits. Next count actual graph-enabled transfer bytes and submissions at the ordinary common arena.

Evidence: [graph-mode controls](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-graph-mode-controls-20261209.json). No production source or graph policy changed; single-active and complete parity gates remain open.

#### G5.2d.5 - Count ordinary graph-enabled transfer work

- [x] Calibrate a forwarding-only host CUDA API observer against a CPU fake backend, including exact argument/return forwarding, byte counts, failed calls and gate boundaries. Add no GPU events, allocations or kernels.
- [x] Pass an actual 8K GPU canary and fresh 136K configured-one/two controls with all 512 output IDs/prompt/sampler settings exact. Count successful submissions in the 32..480 client window at the unchanged 2,950 MiB arena.
- [x] Reconcile every copy-size histogram with its total. Record 15.67% more grouped host-to-device payload and 384.79 GiB additional device-to-device payload; keep batch direction and host-submission limits explicit.
- [x] Compare graph capture/instantiation counts: grouped 35 versus native 896. Keep policy/relocation tracing and the original-V3 long-context control as subsequent diagnostics, rather than declaring the copy-volume difference a completed fix.

Evidence: [CUDA API copy census](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-copy-census-20261209.json). The observer is unscored; no production source changes or causal timing shares are claimed.

#### G5.2d.6 - Compare the original V3 capacity paths

- [x] Measure the original V3 kernels with the qualified allocator prerequisite at fresh 136K, configured-one/two, the common 2,950 MiB arena and the unchanged greedy 512-output protocol.
- [x] Verify raw checksums and exact IDs, counters, prompt hashes and sampler settings across both original configurations and their retained references.
- [x] Pass the 97% no-new-regression floor for each corresponding path: retained/original is 100.59% native and 99.98% grouped at this point.
- [x] Record original native/grouped 13.32/11.52 tok/s, confirming an existing capacity gap. Keep the separate 97% capacity-parity target and the broader context matrix open.

Evidence: [original long-context controls](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-original-long-controls-20261209.json). This baseline is not the unmodified upstream build used for numerical calibration.

#### G5.2d.7 - Trace quota changes and resident relocation

- [x] Calibrate forwarding-only CPU policy/relocation observers against the unchanged functions, then pass the 8K GPU canary and both fresh 136K controls with exact 512-token trajectories.
- [x] Collapse native's two proposals per forward to the final quota and verify all 447 successor links for each path. Count actual changes rather than raw proposals: native 9, grouped 112.
- [x] Prove the grouped resident quota drops 273 -> 161 pages per layer while the ring grows 369 -> 1,489 pages. Match all 112 successful relocation calls and their two-pass bytes exactly to the observed device-copy total.
- [x] Preserve the effective per-forward CSV, allocation plot and feedback limits. Keep the specific persistent miss and its capacity sensitivity open; test startup telemetry separately before changing transport or policy.

Evidence: [policy/relocation receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-policy-census-20261209.json), [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-policy-census-20261209.csv) and [allocation plot](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-policy-census-20261209.png). No production source changes in this diagnostic.

#### G5.2d.8 - Isolate startup deadline telemetry

- [x] Calibrate a diagnostic wrapper that omits only the first eligible complete-layer telemetry probe per run. Preserve every DMA, mandatory acquisition/wait, release and attention callback, including acquisition failure propagation.
- [x] Run the same fresh 136K/common-arena/512-output control with policy and API observers. Require all IDs, integer counts, prompt hashes and sampler settings to match.
- [x] Confirm repartitions fall 112 -> 7, final resident capacity 161 -> 266 pages/layer, ring 1,489 -> 439 pages, and device copies 384.79 -> 29.88 GiB.
- [x] Record observed diagnostic throughput 13.43 tok/s without calling it product qualification. Begin an explicit startup-state TDD fix that preserves later steady deadline training and all consumer guards.

Evidence: [startup-feedback ablation](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-startup-feedback-ablation-20261209.json). The diagnostic wrapper is not shipped; no-observer measurements and regression qualification remain required.

#### G5.2d.9 - Correct cold aggregate feedback eligibility

- [x] Observe twelve functional parent failures across D256/D512, one/two/four sources and two/four physical full-attention layers. Require later steady probes, native output bits and lifetime/canary checks in GREEN.
- [x] Classify old-history cold fill explicitly. Exclude its first successor deadline from capacity training; disable upload fallback when the pipeline contains no steady deadline. Preserve all mandatory consumer waits and subsequent steady measurements.
- [x] Pass all six unfiltered CUDA sanitizer runs, 3,911 existing relocation/revocation assertions, CPU defaults and no-device CTest behavior. Register the new CUDA test modes.
- [x] Measure the source implementation without hooks: target-only 136K improves 11.52 -> 13.44 tok/s and matches native 13.40 within 0.3%, with all 512 output IDs/counts exact.
- [x] Preserve all 8,704 Qwen output IDs/counters across eight target/MTP3/DFlash7/K4V regressions; all pass the 97% floor. Gemma MTP3 remains unchanged at 22.01 tok/s, below native 24.70, so its separate bottleneck remains open.

Evidence: [startup feedback source fix](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-startup-feedback-fix-20261209.json). The CUDA library is unchanged. This closes the reported source-fix controls, not broader parity, speculative-mode performance or final release qualification.

#### G5.2d.10 - Attribute remaining MTP3 KV traffic

- [x] Compare native/grouped MTP3 at fresh 128K and the common 2,472 MiB arena with exact 512-token/draft-count checks, then calibrate read-only versus verification attribution at 8K.
- [x] Verify stable quotas, four-query target batches and zero repartitions/device copies. Keep this bottleneck separate from startup-driven ring growth.
- [x] Attribute every registered upload in the long window: 528 read-only operations access layer 9 in the same reader, with three identical committed-frontier reads per target round.
- [x] Record 124.01 GiB of read-only KV uploads, of which 82.67 GiB repeats payload beyond the first read. Add no cache speedup claim before implementation and matched measurement.

Evidence: [MTP read-only census](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-mtp-readonly-census-20261209.json). Next qualify opt-in immutable read-only reuse in the existing ring, with generation, ownership, layout, frontier and admission invalidation tests.

#### G5.2d.11 - Reuse immutable borrowed history in the existing ring

- [x] Enable retention only for explicitly admitted read-only frames with exclusive storage proof and one physical cache role. Support arbitrary logical source counts; add no GPU bank, kernel, stream, event or user flag.
- [x] Capture content identity/generation, mirror epoch, token frontiers and layout revision before the read. Revalidate after drain/synchronization; retire permission on mutable, opt-out, fallback and failed paths. Preserve logical ownership and native attention for reused pages.
- [x] Observe six intended parent failures, then pass 6,214 candidate assertions across D256/D512, one/two/three/four logical histories, fresh queries, asymmetric lengths and native column layouts. Cover generation/frontier/layer/admission/epoch invalidation and ordinary-copy fallbacks.
- [x] Pass twelve unfiltered memcheck/racecheck/synccheck processes, CPU defaults, four no-device skip modes and CPU-only CMake configuration. Register all four cache test modes with CTest.
- [x] Measure fresh graphs-on MTP3 at 128K without observers: 22.01 -> 24.25 tok/s (+10.18%), 98.19% of native 24.70, with exact 512 IDs and 579/317 draft counts. Preserve target-only 8K/136K throughput and exact outputs.
- [x] Pass all eight Qwen mode regressions against the frozen startup-fix implementation: 8,704 exact output IDs/counts, minimum throughput retention 99.67%. Keep complete context/parity/lifecycle/release gates open.

Evidence: [immutable ring reuse](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-readonly-ring-reuse-20261209.json), [model controls](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-readonly-ring-reuse-20261209.csv). This closes the scoped source-fix stage. The CUDA binary and VRAM allocation remain unchanged; full G5/G6 qualification is not complete.

#### G5.2d.12a - Qualify native bounded checkpoint prefix projection

- [x] Reproduce the current parent at the 8K -> 16K cached boundary: native reuses 8,187 tokens, grouped reuses 7,936, with different output IDs and pre-sampling probabilities.
- [x] Project a checkpoint through unbound metadata using native parsing, visibility validation, suffix removal and writing. Use validated host payload fragments instead of device tensor access; preserve metadata and output on rejection.
- [x] Match all encoded output bytes against an independent native restore/remove/export control. Reject missing visible rows, invalid coordinates, oversized/truncated/trailing data and live device ownership; permit safe reuse after failure.
- [x] Pass 6,840 fixture assertions and all three unfiltered CUDA sanitizers. Retain native GPU code and allocation; keep server integration and host sanitizers separate.

Evidence: [prefix primitive](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-checkpoint-prefix-primitive-20261209.json). The helper alone does not change server checkpoint selection or close cached parity.

#### G5.2d.12b - Integrate safe grouped prefix restoration

- [x] Restore an accepted authoritative host prefix and its native bounded state at the same legal replay boundary as native execution. Preserve full coordinates, native allocation cursor and slot ownership.
- [x] Reject unsupported recurrent/auxiliary/spatial cases before mutation and retain the existing earlier-checkpoint fallback. Do not trim recurrent state or infer a complete local window from full-history availability.
- [x] Pass the parent RED/new GREEN cached model control with exact output IDs and pre-sampling probabilities, plus native-state, failure and lifetime tests.
- [x] Run matched cached/MTP/sparse and Qwen regressions before rerunning the complete configuration-parity grid.

Evidence: [safe prefix restoration](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-checkpoint-prefix-restore-20261209.json). The 8K -> 16K control now matches native's 8,187 cached tokens, all 64 output IDs and every reported pre-sampling top-eight probability. Q8V4/Q8V8/Q4V4 prefix-replay fixtures preserve every native logit in slots 0/3, including under host ASAN/UBSAN; CUDA memory/synchronization checks pass. Cached Gemma MTP and all four Qwen modes retain exact IDs/counts. These are scoped numerical checks, not a full-grid speed pass.

#### G5.2d.12c - Requalify the complete configured-capacity grid

- [x] Rerun the changed configured-two/three/four single-selected paths at every 8K step through the natural near-256K endpoint, for target-only/MTP3 and both frozen A/B inputs. Preserve 512 outputs and the 32-480 scoring window.
- [x] Reuse only independently identified unchanged native configured-one references, verifying raw hashes, input/sampler identities and the common 2,950/2,472 MiB arenas. Add no warmups, successful timing retries, compiler co-tenants or extra VRAM reserve.
- [x] Compare exact output IDs/draft counts and the 97% throughput floor point by point as records finish. Preserve and investigate every miss; keep changed or invalid work separate from unchanged successful measurements.
- [x] Retain fresh, cached, sparse/cohort and format qualifications at their actual scopes; do not infer final lifecycle or release closure solely from the grid.

Closure evidence for this parent grid is in G5.2d.14f and G5.2d.14g.7: each mode completes 192 comparisons at its recorded component runtime. The later checkpoint tests do not relabel those source identities. Fresh/sparse controls and broader release limits remain separately scoped.

#### G5.2d.12d - Preserve live bounded headroom before cache reuse

- [x] Reproduce short identical-prompt retries against native live state. At 8K/16K, grouped reuses 8,188/16,380 tokens rather than native's 8,191/16,383; 16K output IDs differ.
- [x] Preserve existing allocated local rows across single-selected-slot parking when ownership and linear coordinates permit it. Add no GPU buffer, and keep public checkpoints in their native visible-window form.
- [x] Reuse a current authoritative prefix only after native local-window coverage validation. Preserve the native cursor and all still-live rows; retain recurrence, auxiliary-role and unsupported-coordinate fallback.
- [x] Match native live removal/replay logits for slots 0/3 and all three KV pairs, plus retry/extension token/probability controls. Verify canonical checkpoint compatibility and changing-cohort fallback.
- [x] Measure serialized bytes and transition cost separately from fixed-plan decode; pass host/device safety checks and mode regressions before the final parity grid.

Evidence: [live bounded headroom](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-live-bounded-headroom-20261209.json). All 19 replay/safety profiles pass; live, checkpoint and cohort-growth logits remain native-exact for Q8V4/Q8V8/Q4V4. Short and 512-token retry controls match native cache boundaries, IDs and probabilities. All cached Gemma MTP and Qwen mode regressions pass. Q8V4's parked RAM snapshot grows by about 81.25 MiB with zero added VRAM; one observed fresh-8K park/activation total rises 443 -> 523 ms. This transition cost is explicit and separate from the pending fixed-plan throughput grid.

#### G5.2d.13 - Attribute remaining cached MTP execution cost

- [x] Finish all 32 changed configured-two SWE-A points, preserving 512 outputs, raw checksums and every 97% floor. Pause at the completed dataset boundary when systematic misses require diagnosis.
- [x] Verify all 16,384 output IDs and prompt/sampler/cache/draft counts against the unchanged native references. Keep the 20 speed misses open.
- [x] Replay the complete 14-request cached trajectory through 112K in separate native/grouped CPU-copy and graph-enabled GPU captures. Preserve exact IDs/counts; use the actual common arena without timing retries or diagnostic rates as performance passes.
- [x] Distinguish bytes, host graph calls, actual attention kernels, relocation and interval overlap. Reject the initial inference that extra graph launches imply extra attention kernels.
- [x] Record the configured-capacity staging discrepancy as the next reduced TDD investigation. Keep the complete A/B/configuration grid, performance fix and release gates open.

Evidence: [cached MTP census](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-cached-mtp-census-20261212.json) and [pointwise CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-cached-mtp-census-20261212.csv). Both GPU captures execute 208 full-attention main kernels with effectively equal compute time. Grouped copying lasts longer, overlaps less compute and leaves larger activity gaps. No production implementation changes in this diagnostic subphase.

#### G5.2d.14a - Size encoded staging from actual selected sources

- [x] Reproduce the configured-capacity overreservation through the existing real workload quote. Cover sparse slot IDs, configured capacities two/four, one/two selected sources, query widths one/four and all three KV pairs.
- [x] Observe 12 intended parent assertion failures without exceptions, then pass all 144 quote assertions after the one-line selected-count change. Keep the existing multiple-selected budget intact.
- [x] Preserve every native replay/cohort logit in slots 0/3 for Q8V4/Q8V8/Q4V4. Pass CPU defaults and the Q8V4 full-model cohort CUDA synchronization check.
- [x] Freeze the complete CPU runtime and unchanged CUDA binary. Report freed internal arena space separately from total reserved VRAM and leave throughput qualification open.

Evidence: [selected staging receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-selected-staging-20261212.json). One selected Gemma Q8V4 source returns 14.625 MiB to placement within the unchanged parent arena. No GPU kernel, stream, event or external CUDA allocation is added.

#### G5.2d.14b - Measure the selected-staging candidate

- [x] Recheck the changed cached MTP path through 112K at the common arena, with exact native IDs/counts and the 97% floor. Preserve every point without warmups, successful timing retries or observers.
- [x] If the reduced gate passes, continue the complete A/B context/configuration matrix. If it fails, preserve the completed prefix and investigate the remaining copy/overlap/host gaps before more configurations.
- [x] Revalidate changed Qwen paths and remaining memory/lifecycle/format controls before closing the broader G5/G6 gates.

#### G5.2d.14b.1 - Reduce the remaining copy-submission gap

- [x] Measure the staging-only candidate through 112K, preserving all 14 points and exact native IDs/counts. Retain four throughput misses and stop at the planned gate.
- [x] Test a larger DMA across adjacent registered host buffers. Reject it after the isolated Q8V4 unit returns CUDA invalid argument; preserve all registration boundaries and raw failure evidence.
- [x] Test CUDA's copy-engine preference independently. Pass its numerical/device controls and native canaries, but reject the hint after its 112K speed remains below the floor.
- [x] Sample the same native/grouped cached trajectory with a locally extracted CPU profiler. Separate shared slot-search cost from extra batched-submission and reader-setup work, without treating inclusive samples as exclusive timing.
- [x] Verify the retained many-registration path across Q8V4/Q8V8/Q4V4 under normal execution and all three CUDA sanitizers. Keep the full speed target and the next source-readiness implementation open.

Evidence: [copy-submission triage](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-copy-submission-triage-20261212.json). Both CUDA trials are reverted. Neither is a release optimization or a complete throughput pass.

#### G5.2d.14c - Test explicit host-source access ordering

- [x] Test explicit owner permission, a versioned optional transport method and committed-prefix/unpublished-tail dispatch. Observe the independent parent failures and pass the scoped native-bit/lifetime checks.
- [x] Pass 39 pilot profiles, including full memory/synchronization matrices, single-source race checks and the D256 many-source race matrix. Verify a weighted streamed request against an actual version-two backend.
- [x] Preserve every device instruction/resource and reuse existing memory/events. Keep the held D512 many-source race matrix explicitly unrun after the performance gate rejects the candidate.
- [x] Run native canaries and all 14 cached points through 112K. Preserve exact IDs/counts, reject the candidate below the 97% floor and restore the retained interfaces.
- [x] Extract first-layer transfer timing from the existing matched GPU traces. Keep the scheduling opportunity separate from a measured improvement.

Evidence: [first-layer scheduling and rejected source-access trial](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-first-layer-scheduling-20261212.json). The candidate reaches about 45.88 tok/s at 112K versus native's 49.04. Its API extension and source-order change are not retained.

#### G5.2d.14d - Move the first historical transfer ahead of leading layers

- [x] Establish functional parent REDs for target and borrowed early transfer. Reuse the existing ring, prepared copy bank and completion events; add no GPU buffer or margin.
- [x] Guard priming with source/layout/ownership/frontier proofs. Preserve provisional-row producer ordering and retire unused prefetch on cancellation or invalid admission.
- [x] Integrate the read-only first-layer intent before assistant computation, retaining repeated immutable-ring reads and avoiding duplicate preparation.
- [x] Test sparse single-source native layouts without duplicate copies. Keep multiple sources/roles and unsupported cases on their existing paths.
- [x] Preserve native bits and cold-start feedback in the recorded D256/all-pair and D512/Q8V4 scope. Pass full ordinary/memory/synchronization matrices and scoped unfiltered race checks; verify actual fresh and cached model adoption.
- [x] Measure the guarded 14-point cached prefix. All 7,168 IDs/counts match, but 112K remains at 93.91% of native throughput. Preserve the miss and investigate before extending the grid.
- [x] Complete the remaining Qwen, D512-format, lifecycle, full-race and context/release gates on the final candidate; this subphase does not close them.

Evidence: [earlier-transfer implementation and measurements](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-first-layer-prefetch-20261212.json). At cached 112K, all 16 target forwards adopt early transfers and 32 of 48 borrowed reads reuse cache. The first target attention now starts at native-like timing, but the first borrowed copy starts 5.10 ms after the target's final full-attention kernel, versus 0.14 ms in native execution. The 97% aggregate gate remains open.

#### G5.2d.14e - Reuse the completed target layer for the first borrowed read

- [x] Establish a parent RED for an explicitly admitted mutable-frame handoff. Keep existing mutable opt-out and invalid-admission rejection.
- [x] Retain only fully validated last-layer pages in the existing exclusive ring. Record the physical rotation and prove every reused logical page; add no GPU allocation or second KV bank.
- [x] Confirm the exact authoritative append publication before making retained data available to a borrowed read. Reject failed/foreign publications, changed layout/epoch, unsupported roles and ambiguous mutations. Use the existing copy fallback whenever the proof fails.
- [x] Cover partial tails, rejected speculative suffixes, cancellation, revocation, epoch/generation changes, slot reuse and unsupported ownership with native-exact outputs, output/copy bounds controls and all three CUDA sanitizers. Add host ASAN/UBSAN checks for count mismatches and callback exceptions.
- [x] Pass the guarded cached prefix without instrumentation, then complete configured-two A/B contexts and Qwen placement controls. Start the remaining configured-capacity grid after the pointwise floor passes; complete G5/G6 closure remains separate.

The two parent admission failures are followed by native-exact handoff tests for all three KV pairs and both head dimensions. The 12-case device matrix passes all three unfiltered CUDA sanitizers; the expanded 14-case host ASAN/UBSAN matrix also checks empty/extra confirmation vectors. All 1,506 prefetch-metadata assertions pass. An actual 800 MiB weighted pilot confirms 16 append publications and all 48 borrowed reads without historical reuploads in its streamed interval. The original 32-96 observation window was fully resident at the borrowed layer; outputs 320-384 exercise streaming. No guard or implementation was relaxed for that observation.

All 64 configured-two single-active A/B points pass through the near-256K endpoint, preserving 32,768 output IDs and integer counts. Worst throughput retention is 98.50%; the previously failing 112K point reaches 48.34 tok/s versus native's 49.04 (98.58%), up from 46.05 before handoff. Eight compact Qwen controls and six additional RAM/full-VRAM placement comparisons preserve 11,776 candidate output IDs and counts, with at least 99.70% baseline throughput. The remaining configured capacities and target-only grid have resumed. [Handoff receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-published-target-handoff-20261212.json) / [configured-two CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-published-target-handoff-20261212.csv).

#### G5.2d.14f - Complete the cached MTP3 single-active grid

- [x] Compare configured-two/three/four against the unchanged configured-one native references at all 32 natural 8K steps, with both frozen A/B histories and the common 2,472 MiB arena.
- [x] Require all 98,304 candidate output IDs, prompt/sampler identities and every reported integer work counter to match; preserve every successful original raw sample and runtime provenance.
- [x] Pass the 97% throughput floor at every one of 192 comparisons. Retain separate target-only, sparse/cohort, format and final release gates.

Evidence: [MTP3 parity receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-mtp-single-parity-20261213.json), [all points](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-mtp-single-parity-20261213.csv). Worst retention is 98.23% at B88K/configured-four. The first 128 comparisons retain the unchanged d8 single-source component; the final 64 use f685, whose cursor-aggregation change affects multiple state records. This closes the MTP3 matrix, not the remaining target-only or parallel-throughput gates.

#### G5.2d.14g - Resolve the residual cached target-only speed miss

- [x] Preserve the 120K/configured-two RED with exact native output/work identity: 16.42 versus 17.43 tokens/s, or 94.22% retention. Distinguish sustained median token-spacing loss from one client pause.
- [x] Complete matched native/configured-two cached-prefix copy, placement, span and reader attribution after the current safe dataset boundary. Do not instrument scored runs or assume a cause before the evidence.
- [x] Reproduce the proven mechanism with a functional test before changing implementation. Preserve native arithmetic, ownership, original serial behavior and the completed MTP3 component qualification.
- [x] Recheck changed failing paths and finish the remaining target/configuration context gates. Keep every original accepted and failed sample; do not use a successful timing retry to hide the RED.

Evidence: [target-only RED](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-target120k-red-20261213.json). The next128K point passes; the speed miss has no output or reported-work mismatch. MTP3's completed192comparisons remain separately qualified.

#### G5.2d.14g.1 - Attribute the target-only miss before selecting a fix

- [x] Replay the matched 15-prefix trajectory for native/configured-two with current-header, forward-only policy/copy/reader observers. Verify all 15,360 output IDs and integer work counters.
- [x] Count CUDA batch-implicit traffic as well as ordinary H2D; retain exact policy/span distributions and separate synchronization CPU time from useful CPU computation.
- [x] Record that the instrumented replay does not reproduce the original speed loss. Preserve its RED and test the confirmed missing serial span adaptation as an experiment, without claiming sole causality.
- [x] Reproduce the missing bounded consumer trial functionally: three expected failures across KV formats, while the other 2,661 assertions, native bytes and MTP/wider-query exclusions pass.

Evidence: [attribution receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-target120k-attribution-20261213.json). No new implementation or performance acceptance is closed by this subphase; the tuner experiment and its broader gates remain open.

#### G5.2d.14g.2 - Reject the bounded-span experiment

- [x] Exercise stable/provisional tails and growing histories with an independent native oracle, all three KV formats, normal/memory/synchronization checks and scoped changed-path race checks.
- [x] Measure a new implementation variant across the fifteen cached SWE-A prefixes through 120K, preserving exact output IDs and integer work counters.
- [x] Reject the variant after four pointwise speed misses, archive its patch/test receipts and restore the retained source. Keep G5.2d.14g open.

Evidence: [span experiment rejection](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-target-span-rejection-20261213.json). Retention falls to 94.30%, 90.85%, 87.65% and 87.87% at 96K, 104K, 112K and 120K. All 7,680 output IDs and integer counters match native. Functional and sanitizer passes do not justify retaining this regression; the checked-in engine does not contain this experiment. The original retained implementation's separate 120K miss remains unresolved.

#### G5.2d.14g.3 - Reject consumer-only slicing

- [x] Reproduce nine missing D512 consumer-limit assertions while the other 1,731 assertions and all 1,560 D256 assertions pass. Preserve 432 independent native output oracles.
- [x] Keep the existing DMA planning/preseed limits and cap only eligible consumers. Pass all-format normal/memory/synchronization checks and scoped changed-path race checks: 8,869 assertions, no errors or hazards.
- [x] Measure the new variant once through fifteen cached prefixes. Reject its 104K/112K/120K misses, preserve all 7,680 exact output IDs/counters and restore the retained source.

Evidence: [consumer-slicing rejection](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-consumer-slice-rejection-20261213.json). Retention is 73.59%, 81.07% and 88.03% at those points. Correctness does not justify retaining the slowdown. Minimal policy/placement attribution follows before another implementation choice; the original retained 120K gate stays open.

#### G5.2d.14g.4 - Attribute the consumer-slicing loss

- [x] Replay both implementations through thirteen cached prefixes with only a forward policy observer; preserve all 13,312 native output IDs and integer counts.
- [x] Rule out ring growth at 104K: both sampled windows hold 298 resident pages/layer and a 137-page ring, with no moves or layer-deadline misses.
- [x] Trace matched small operators and all CUDA APIs. Attribute the partial-launch cost without treating instrumented rates or resource counters as a new speed/spill qualification.

Evidence: [consumer cost attribution](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-consumer-cost-20261213.json). The changed 36 whole calls take22.48ms; their72sliced replacements take42.14ms. The12-block tail still takes0.570ms versus0.625ms for the140-block whole grid. Preserve whole-ready attention. The original retained120Kmiss remains separate; next-append lookahead is a new testable hypothesis.

#### G5.2d.14g.5 - Reject next-append prefetch as a standalone fix

- [x] Reproduce missing early history copies with an API-only scaffold: 30 intended failures per dimension, all remaining guards/native bytes passing, and 600 frozen native outputs across three KV formats.
- [x] Implement a one-source, one-role, ordinary one-token append handoff using the existing aggregate copy queue/ring/events. Preserve committed frontiers, exclude the future tail, and require exact generation/epoch/storage/layout identity before adoption.
- [x] Complete all-format normal/memory/synchronization and scoped changed-path race checks. Verify cancellation, duplicate-copy avoidance, capacity/page boundaries, mode changes and drain-before-retirement.
- [x] Measure fifteen cached prefixes once, preserve all 7,680 exact IDs/counts and reject the 120K miss without rounding or retrying it. Archive/revert the prototype; keep the parent target-only and final Qwen gates open.

Evidence: [next-append experiment](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-next-append-rejection-20261213.json), [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-next-append-rejection-20261213.csv). All 15,284 functional/device assertions pass, but 120K measures 16.901 versus native 17.430 tokens/s: 96.963%, below the 97% floor. The other fourteen points pass. This is higher than the original retained 16.423 tokens/s measurement, but does not establish sole causality or close its RED. The prototype is archived and reverted; the retained source has no next-append API, state or behavior from this experiment.

#### G5.2d.14g.6 - Qualify ordinary single-target pages

- [x] Reproduce nine missing original-grid D512 page calls against the retained implementation while all other native-byte and mode checks pass. Independently replay 504 frozen outputs, including the resident-only control.
- [x] Admit the existing Q8V4 D512 page kernel for ordinary one-source/one-role q1 streaming layers with a complete ready working set and current storage permission. Preserve resident-only, MTP/reuse, wider-query, D256 and other-format dispatch.
- [x] Pass 10,538 functional/device assertions: both dimensions and all three formats under normal/memory/synchronization checks, plus scoped Q8V4 stable/provisional/growing race checks. Keep CUDA code and allocation sizes unchanged.
- [x] Pass fifteen matched SWE-A prefixes through 120K with all 7,680 IDs/counts exact and every throughput point above 97% of native. Keep the full matrix and release gates separate.

Evidence: [single-target page pilot](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-single-target-pages-20261213.json), [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-single-target-pages-20261213.csv). The 120K point reaches 17.526 versus 17.430 tokens/s (100.55%); the worst sampled retention is 98.94%. This qualifies the stated operator and pilot scopes. The original native path can also issue whole-span calls; no real-model launch reduction is inferred from this dispatch change. The previous next-append experiment remains reverted.

#### G5.2d.14g.7 - Complete the target-only matrix after page admission

- [x] Complete configured-two A/B at every 8K step through the natural near-256K endpoint, with one active request, a common 2,950 MiB arena and 512 outputs. All 64 points and 32,768 IDs/counts pass; [receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-target-two-parity-20261213.json).
- [x] Complete the corresponding configured-three A/B matrix: all 64 points and 32,768 IDs/counts pass. [Receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-target-three-parity-20261213.json).
- [x] Complete the corresponding configured-four A/B matrix: all 64 points and 32,768 IDs/counts pass. [Receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-target-four-parity-20261213.json).
- [x] Preserve every accepted and failed timing and require exact IDs/work counts plus the 97% floor at each point. Reuse completed MTP component records only with their original runtime identities and scopes.
- [x] Resolve every remaining pointwise target-grid miss. Keep changed fresh-context, post-parallel/sparse, Qwen/build/lifecycle and final parallel-sweep gates separate from this completed matrix.

Full-grid evidence: [192 new target comparisons](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-target-single-parity-20261213.json), [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-target-single-parity-20261213.csv). All 98,304 new candidate IDs/counts match and every point retains at least 98.48% of configured-one speed. The completed MTP component is linked with its original runtime identities; it is not relabeled as new measurement. This closes the grid, not G5 or release qualification.

#### G5.2d.14g.8 - Recheck the changed fresh long-context target

- [x] Run one fresh 136K target-only request in configured-four at the common 2,950 MiB arena, with no cache, warmup, timing retry or observer.
- [x] Match all 512 IDs, sampler settings and integer work counts against the preserved configured-one fresh reference; pass the 97% floor without rewriting that reference.
- [x] Keep post-parallel/sparse and the other final regression/release gates separate.

Evidence: [fresh target control](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-final-fresh-target-20261213.json). The new page-admission implementation reaches 13.745 versus 13.400 tokens/s (102.58%), with `cache_n=0`. This qualifies the changed fresh path, not all lifecycle or release work.

#### G5.2e - Attribute the post-parallel sparse-single comparison

- [x] Preserve the new sparse slot-3 episode: three 8K requests, then cached A at 16K. The serial-reference token comparison fails from generated index 32 even though counts/settings match and speed retains 97.24%.
- [x] Compare the same episode with the older native CUDA backend and the identical host. Require all 2,048 setup/continuation IDs and integer work/sampler settings to match; retain the unscored diagnostic separately.
- [x] Check that A already diverges from the serial reference during the parallel setup (index 39), before the transition under investigation. Do not attribute that difference to the new attention kernels.
- [x] Complete the explicit canonical-prefix diagnostic and source-isolation check. Preserve distinct same-episode and matched-prefix scopes; fresh cross-batch bit invariance remains unclaimed. [Evidence](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-postparallel-prefix-isolation-20261213.json).

Evidence: [post-parallel native triage](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-postparallel-native-triage-20261213.json). Both backends match the same episode exactly. The failed cross-trajectory comparison is preserved and is not silently relabeled as a serial numerical pass; unmodified-stock behavior and remaining host/state attribution are not established by this control.

#### G5.2f - Qualify canonical-prefix sparse continuation

- [x] Preserve the original unprimed mismatch and native-CUDA triage; define the additional canonical-prefix setup explicitly, using natural model output rather than forced tokens.
- [x] After a genuine three-request episode, continue A in nonzero slot 3 with one selected request. Match all 8,192 target continuation IDs/settings/work counts through 136K.
- [x] Pass all 15 new target performance points (24K-136K). Keep the completed 16K diagnostic's deterministic reconstruction unscored, without replacing or promoting its timing.
- [x] Complete all 16 MTP points through 136K with 8,192 exact IDs/settings/draft/work counts and the 97% floor. Retain other lifecycle/format/platform and release scopes. [Receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-canonical-postparallel-mtp-20261213.json).

Evidence: [canonical-prefix target continuation](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-canonical-postparallel-target-20261213.json). This isolates the phase/cache transition from different initial prefix-evaluation histories. It does not assert universal bit-invariance across fresh serial and batched prefill, or relabel the preserved unprimed comparison as a pass.

#### G5.3 - Protect Qwen and the memory budget

- [x] Run current-V3 Qwen D256/GQA6/GQA8 native/page/checkpoint controls for Q8V4/Q8V8/Q4V4. The older private forwarding test cannot qualify these current all-format paths.
- [x] Check Qwen two-slot target-only native-vector fallback, speculative verification pages, ordinary single requests and sparse single continuations. Keep existing DFlash/K4V graph/lifetime behavior unchanged.
- [x] At the final prepared kernel set, check code/module, operator/library and CUDA-graph allocation lifetimes; require a correctly fitted arena with the existing once-applied graph reserve.
- [x] Retain phase/task logs, actual selected counts and dispatch receipts so a serialized run, accidental fallback or allocation failure cannot be scored as a parallel kernel gain.

#### G5.3a - Protect Qwen's current modes and operator formats

- [x] Run eight fresh before/after Qwen IQ4_XS + vision controls across target-only, MTP3, DFlash7 and DFlash7+K4V at a common 2,292 MiB arena. Include two-slot target-only vector fallback, speculative verification and ordinary single requests.
- [x] Match all 8,704 output tokens per variant, draft counts, integer timing counts and prompt hashes. Pass the 97% throughput floor at every point without warmups or successful timing retries.
- [x] Prove both K4V copying and neural fallback execute. Accepted copied-token counts and neural-forward counts must match before/after.
- [x] Pass current-build D256 GQA6/GQA8 page/native/checkpoint and single/group-reader controls for Q8V4, Q8V8 and Q4V4. Keep real-model cached/sparse, vision, resource-ceiling and complete-format/context qualification open.

Evidence: [Qwen regression receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-qwen-regressions-20261209.json), [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-qwen-regressions-20261209.csv). Observed throughput changes range from -0.03% to +3.60%; these are matched before/after controls, not an upstream engine comparison.

**Exit:** all measured correctness pairs are exact; single-active parity passes point by point; Qwen has no unexplained numerical, allocation or throughput regression. Retain the measured Gemma gains through production dispatch. Any failure gets a reduced reproducer and fix before claiming G5 complete.

#### G5.3b - Recheck Qwen on the final retained host

- [x] Run eight matched IQ4_XS/Q8V4/compact controls with the projector loaded across target-only, MTP3, DFlash7 and DFlash7+K4V, including ordinary single, pair and four-slot cases.
- [x] Preserve all 8,704 output IDs, draft/integer counts and prompt/sampler identity. Pass the 97% floor at every point with no warmups, successful timing retries or compiler/profiler/GPU co-tenant.
- [x] Retain this sampled-control scope separately from full-context, real-image and other rollback-mode qualification.

Evidence: [final-host Qwen receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-final-qwen-20261213.json). Worst retention is 98.55%; all modes pass. These controls use temperature 1 and a common 2,292 MiB arena, distinct from the greedy Gemma prefix/parity sweeps.

#### G5.3c - Recheck Qwen after single-target Gemma admission

- [x] Run all eight normal IQ4_XS/Q8V4/compact controls with the projector loaded across target-only, MTP3, DFlash7 and DFlash7+K4V, including single, pair and four-request cases.
- [x] Preserve all 8,704 candidate IDs, sampler/input identity and draft/integer work counts. Pass every 97% floor without warmups, retries, observers or compiler/profiler/GPU co-tenants.
- [x] Keep sampled-control, full-context, rollback-placement and real-image scopes distinct; the new D512-only admission excludes Qwen D256.

Evidence: [final Qwen identity controls](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-final-qwen-identity-20261213.json), [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g5-final-qwen-identity-20261213.csv). Worst retention is 98.31%; all four modes pass. This is separate from the greedy Gemma context and parallel sweeps.

### G6 - Formats, architectures, sweeps and release qualification

**Result:** reproducible results and an explicit supported/accelerated/fallback matrix, with no reliance on private paths or an untested production toggle.

#### G6.1 - Complete format and architecture admission

- [x] Qualify Gemma Q8V4, Q8V8 and Q4V4 under native column geometry. Add only useful specializations and test both feature halves, conversion modes, masks, layout and resource failure per pair.
- [x] Gate the 512-thread register-redistribution kernel by actual compiled features and qualified hardware, initially SM120a. Ordinary page/native fallbacks must remain valid on their existing supported targets; zero spills on one target does not establish zero spills or benefit on another.
- [x] Compile native-MMA page candidates on existing CUDA architecture jobs. Use synchronous copies before Ampere and `cp.async` on Ampere and later only where supported by the compiled loader; preserve older-toolchain/native fallback builds.
- [x] Cover Linux Release/ASAN/UBSAN CPU and complete no-Flash-Attention CUDA builds. Keep Windows and full legacy-backend builds in the explicit deferred qualification list; targeted factory compilation is not a full backend pass.
- [x] Label compiler/PTX-on-SM120 checks separately from physical older-GPU correctness/performance. Unsupported/unmeasured acceleration stays on qualified native fallback.

#### G6.1a - Compile the direct-resident SWA fallback targets

- [x] Compile the unqualified SWA translation unit on SM75/80/89/90/120 with the installed CUDA13 toolchain and real all-pair build definitions.
- [x] Verify that host fallback getters remain defined while no new SWA device kernel or operator attribute initialization is emitted.
- [x] Keep compile-only evidence separate from older physical-GPU, Windows and older-toolchain qualification; retain those outstanding items above.

The [five-target compilation receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-swa-fallback-compilation-20261209.json) completes this narrow subphase without changing production code or broadening acceleration admission.

#### G6.1b - Qualify all three KV-format operator paths

- [x] Freeze and independently replay 180 actual-scale D512 profiles for Q8V4, Q8V8, Q4V4 before current comparison; retain all 540 intermediate/final byte snapshots.
- [x] Require actual Q8V4 page execution at scale 1 with both masks, original native grids and exact checkpoint/output bytes. Other pairs retain native execution and reject unsupported page preparation/admission without publication.
- [x] Qualify 96 SWA profiles and unchanged fallback allocation sizes, and 36 committed native-reader layout/lifetime profiles. Keep vectors/C32 and unsupported pairs on their native choices.
- [x] Pass all three sanitizers,with explicit full-attention subsets,all reader/SWA profiles and actual-scale page witnesses. Publish a helper-free independent-reference compile/link recipe.
- [x] Retain full-model format, platform, context and release limits; operator passes alone do not qualify those dimensions.

Evidence: [format/operator receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-format-qualification-20261209.json). No production CUDA or policy code changes are introduced by this qualification.

#### G6.1c - Preserve CPU-only builds

- [x] Build a fresh CUDA-disabled Release server and run all 17 adjacent memory/KV-stream CTest suites.
- [x] Repeat the build and 17 suites with Debug ASAN/UBSAN, halting on sanitizer errors. Keep GPU, Windows and other compiler gates separate.

Evidence: [CPU build receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-cpu-builds-20261213.json). Both builds and all 34 suite executions pass. Leak detection is disabled; memory and undefined-behavior errors remain fatal. This checks the retained host engine after the rejected span-tuner experiment was reverted.

#### G6.1d - Preserve older CUDA fallback factories

- [x] Compile and link the changed role/typed/D512 factories on SM75/80/89/90/120 using CUDA 13.0.88, alongside the independently compiled SWA fallback.
- [x] Use an isolated official CUDA 12.6.85 toolchain to compile the five affected translation units on SM60/70, preserving P100/V100 build compatibility.
- [x] Run all seven factory executables without a visible GPU; require unavailable acceleration and no operator-attribute initialization in the fallback objects.

Evidence: [seven-target fallback build receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-fallback-builds-20261213.json). These are targeted compilation and CPU factory checks. Complete backend builds, Windows and physical older-GPU numerical/performance qualification remain separate.

#### G6.1e - Preserve a complete Flash-Attention-disabled build

- [x] Reproduce missing direct CUDA library dependencies in the kernel capability test's normal CMake link command.
- [x] Link cuBLAS and the CUDA driver explicitly, following adjacent CUDA test targets. Keep inference and kernels unchanged.
- [x] Complete the fresh CUDA backend/server build with Flash Attention disabled; pass the 42-assertion unavailable-factory check and registered CTest without a visible GPU.

Evidence: [no-Flash-Attention build receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-no-fa-build-20261213.json). This is a complete Linux/CUDA13/SM120a build, not a model-throughput or Windows qualification.

#### G6.1g - Register the qualified single-target identity tests

- [x] Expose the backend's existing compiler/ISA qualification as target metadata without changing its admission or generated device code.
- [x] Register both all-quant identity-page modes with GPU resource locking, timeout and skip status. Verify the normal CMake compile definitions and actual CTest commands.
- [x] Return 77 on CPU/unqualified builds or unavailable/unsupported devices, while qualified missing factories remain hard failures. Pass all four skip controls and both physical GPU CTests without skips.
- [x] Retain the build scope: normal CMake-generated C++ command, unchanged independent native reference object and frozen qualified CUDA runtime. Do not imply a new full backend rebuild.

Evidence: [test-registration receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-identity-test-registration-20261213.json). Both registered tests pass on the qualified card. Inference, CUDA instructions and arena sizes are unchanged; final release gates remain separate.

#### G6.1h - Rebuild the final host without CUDA

- [x] Build fresh Release and Debug ASAN/UBSAN servers after the single-target admission and test-entry changes.
- [x] Pass all 17 adjacent memory/KV-stream suites in each build, without a visible GPU. Halt on memory/undefined-behavior errors; retain the disabled leak-check scope.
- [x] Keep CUDA backend, Windows, physical-device and lifecycle qualification separate.

Evidence: [final CPU builds](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-final-cpu-builds-20261213.json). Both fresh builds and all 34 suite executions pass. This checks the changed host/test source without adding a CUDA dependency to CPU-only builds.

#### G6.2 - Define the workload and feature matrix

| Dimension | Required coverage | Evidence |
| --- | --- | --- |
| Model/mode | Gemma4 target-only and matching MTP3 | Exact matched outputs/draft counts plus throughput |
| KV format | Q8V4, Q8V8, Q4V4 where model/backend supports them | Native, page and fallback checks per pair |
| Selected slots | 1/2/3/4; larger/sparse capacity correctness | Genuine selected count and fixed-plan intervals |
| Vision | Projector absent/present and real image-to-text transitions | Numerical/lease/phase checks; distinguish loaded-only text controls |
| Cache/window | Fresh, cached, post-parallel single, advancing SWA, append/rewind | Original coordinates, state bytes and visibility |
| Rollback/assistant | Current Gemma assistant state/lease rules; Qwen rollback modes where applicable | No invented Gemma recurrence; preserve shared/read-only histories |
| GPU/platform | SM120a hardware; other supported targets by explicit qualification level | Compiler, sanitizer and hardware receipts labeled separately |

There is no advertised Gemma DFlash7 pairing in this plan. Unsupported combinations remain documented as unsupported or native fallback; they are not silently removed from the matrix or called accelerated. The initial Q3_K_S/Q8 assistant/projector artifacts are pinned reproduction controls, not a restriction on accepted target weight quantization.

- [x] Define supported, accelerated, native-fallback and unqualified dimensions separately in the [qualification matrix](gemma4-grouped-decode-qualification.md).
- [x] Link numerical/device/model/performance receipts at their actual qualification level; keep full-model format/platform and remaining lifecycle gaps explicit.
- [x] Define the fresh matched-control, greedy cached-prefix cohort and common-arena parity protocols without combining their rates or acceptance counters.

#### G6.2a - Qualify Q8V4 real-model cohorts

- [x] Run target-only and matching MTP3 against the frozen original native-attention CUDA implementation with the same final host engine.
- [x] Exercise sparse single, sparse pair, asymmetric triple, four selected requests and paired cached 8K-to-16K continuations with the vision projector loaded.
- [x] Match all 14,336 candidate output IDs, prompts/settings and reported integer work counts; verify actual selected parallelism and overlapping decode windows.

Evidence: [Q8V4 real-model cohort receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-q8v4-cohorts-20261213.json). This unscored matrix compares attention implementations under the same host engine. It does not close Q8V8/Q4V4, actual image processing, lifecycle cancellation or target-only throughput gates.

#### G6.2b - Qualify Q8V8 real-model cohorts

- [x] Run target-only and matching MTP3 against original native-attention CUDA under the same retained host engine.
- [x] Match all 14,336 candidate output IDs and reported integer work counts across sparse single/pair, asymmetric triple, four selected requests and paired cached 8K-to-16K continuations.
- [x] Verify actual selected parallelism and overlapping decode windows with the vision projector loaded. Preserve native fallback for unqualified accelerated formats.

Evidence: [Q8V8 real-model cohort receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-q8v8-cohorts-20261213.json). These text-only correctness checks do not qualify model throughput, actual image processing or lifecycle cancellation.

#### G6.2c - Qualify Q4V4 real-model cohorts

- [x] Run target-only and matching MTP3 against original native-attention CUDA under the same retained host engine.
- [x] Match all 14,336 candidate output IDs and reported integer work counts across sparse single/pair, asymmetric triple, four selected requests and paired cached 8K-to-16K continuations.
- [x] Verify actual selected parallelism and overlapping decode windows with the vision projector loaded. Preserve native fallback for unqualified accelerated formats.

Evidence: [Q4V4 real-model cohort receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-q4v4-cohorts-20261213.json). These text-only correctness checks do not qualify model throughput, actual image processing or lifecycle cancellation.

#### G6.2d - Recheck final-host real vision and changing cohorts

- [x] Run actual image encoding under target-only and MTP3, with text/image/text/reused-slot requests and selected cohorts 1 -> 3 -> 2 -> 1.
- [x] Match all 7,168 candidate output IDs, generation settings and every reported integer timing count against the original native-attention CUDA reference under the same retained host engine.
- [x] Verify six retained encoder executions, positive weights/image tokens and all vision grants returned. Preserve the source and actual encoder geometry.

Evidence: [final-host vision receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-final-vision-20261213.json). The 128px source image encodes at 768px/256 image tokens. These are unscored checks at one image geometry; maximum image capacity, cancellation/admission and throughput remain separate.

#### G6.3 - Run reproducible SWE sweeps

- [x] Extend the existing `benchmarks/run-swe-context-sweep.py` workflow and its plotting/output support; retain dataset download and deterministic A/B/C/D selection for a clean clone. Runtime commands must not depend on a private overlay or `/dev/shm` experiment application.
- [x] Fit at the 256K combined limit once per final mode/slot/quant/feature configuration. Use the complete prepared kernel set and subtract the current 16 MiB graph reserve once. Launch one persistent server for that fitted configuration.
- [x] Grow each prompt by keeping its beginning and appending a suffix. Reuse cached prefill rather than selecting changing trailing windows or fitting/restarting for every context point.
- [x] Sweep 8K increments per request: single through near 256K, two through near 128K each, three through 80K each and four through near 64K each. Leave room for 512 outputs per request and mode-specific verification; record actual endpoint/native extents and genuine selected counts.
- [x] Run matching serial A/B/C/D references for speculative modes. For AB/ABC/ABCD parallel histories of H per request, use mean(A,B), mean(A,B,C) or mean(A,B,C,D) at total history N*H for the aggregate-context view, and at H for the per-request-context view. Target-only shares the measured A/B mean as requested; label that reference explicitly. Retain individual serial curves and the established A/B mean.
- [x] Validate natural token availability for every cohort reference before scheduling endpoints. The frozen Gemma D bank has 259,670 tokens, below a nominal 256 Ki-token serial prompt. Cap the final common endpoint by the shortest bank, generation boundaries and output/verification budget, or version an explicit natural trajectory extension. Do not pad, repeat or silently replace frozen prompts to fill the endpoint.
- [x] For each parallel context, finish the matching serial references and publish that comparison before moving to the next point. Preserve completed points, fix crashes and resume missing/invalid points without repeating successful timings.
- [x] Plot aggregate throughput versus aggregate history and per-request history, with aligned draft-acceptance panels and raw CSV/JSON. Include actual prompts/output lengths, sampler, arena, selected count, native/page status and failure reasons.
- [x] Reproduce greedy SWE figures and temperature-1 controls separately. Annotate acceptance differences; do not attribute a cross-cohort rate difference entirely to batching or compare interpolated points as measured evidence.

#### G6.3a - Plan complete cohort references and natural endpoints

- [x] Add an optional clean-clone cohort protocol that schedules A/B/C/D serial references at both H and N*H for N parallel requests, including C/D references and serial paths absent from the selected plot curves.
- [x] Cap actual aggregate endpoints by native token availability and output headroom. Preserve natural prefixes, unique ascending reference histories and the earlier benchmark defaults/identity.
- [x] Publish exact case IDs and arithmetic means only after all required measurements exist; retain the original A/B single curve.
- [x] Pass parent RED/new GREEN tests and the tracked-only checkout/prefix/fitting regressions. Keep real sweeps, additional figures and release qualification open.

Evidence: [cohort planner receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-cohort-plan-20261209.json) and [usage](../../benchmarks/SWE-CONTEXT-SWEEP.md#compare-matching-serial-cohorts). This subphase does not claim a new GPU performance result.

#### G6.3b - Plot aligned cohort throughput and acceptance

- [x] Generate aggregate-context and per-request-context PNG/SVG views from complete measured comparisons, with solid parallel curves and lighter dashed matching serial cohort means.
- [x] Align a draft-acceptance panel to each context axis. Use total accepted/proposed counts, preserve missing data and label target-only explicitly.
- [x] Retain raw acceptance/reference IDs, progress labels, actual contexts and measurement settings. Preserve the original default A/B figure behavior.
- [x] Pass the acceptance/figure RED-GREEN test, tracked-only four-mode figure generation and all 30 sweep/prefix tests. Inspect a clearly labeled synthetic layout; do not publish it as measured performance.

Evidence: [figure/output receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-cohort-plots-20261209.json). These checks qualify the reproduction script, not the remaining real GPU sweep/release matrix.

#### G6.3c - Share target-only serial references

- [x] Reuse the measured A/B mean for target-only references at H and N*H, while retaining AB/ABC/ABCD parallel requests and matching speculative serial cohorts.
- [x] Record the policy and actual reference IDs in plans, figures and comparisons. Preserve individual sample identities and completed historical records when resuming.
- [x] Pass both parent RED/new GREEN tests and all 35 sweep/prefix tests; leave GPU parity and release gates open.

Evidence: [shared-reference receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-shared-target-reference-20261209.json).

#### G6.3d - Record the completed Q8V4 context sweeps

- [x] Finish the target-only/MTP3 public prefix protocol for 1/2/3/4 selected slots, with 8K per-request increments and natural endpoints.
- [x] Fit each path at the 256K budget, apply the 16 MiB reserve once and retain the full 512-output requests without successful timing retries.
- [x] Verify every raw stream checksum, recompute all 245 scores and all 132 matching-context comparisons, and publish measured points/reference IDs as CSV.
- [x] Keep numerical equivalence, common-arena configuration parity, other KV formats/features and final README promotion separate. Current target-only parity has output differences and throughput misses; this measurement subphase does not waive them.

Evidence: [sweep receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-swe-q8v4-20261209.json), [matching comparisons](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-swe-q8v4-20261209-comparisons.csv) and [plot points](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-swe-q8v4-20261209-points.csv).

#### G6.3e - Preserve the cached trajectory when resuming an interrupted sweep

- [x] Reproduce lost cache state with a stateful restart RED, including a restart after a cohort switch and detection of mismatched reconstructed tokens.
- [x] Before accepting a missing point, reconstruct the necessary completed request trajectory in the new persistent server. Preserve every original accepted score and raw-sample checksum; keep reconstruction evidence separate from measured results.
- [x] Require identical prompt hashes, output IDs, sampler settings and integer work counters during reconstruction. Reject a mismatch before a new point is scored.
- [x] Reuse a wholly completed group without launching a server. Preserve raw-receipt recovery and the existing once-per-configuration arena-fit cache.
- [x] Pass CPU unit tests and a small real-model interruption/resume control. Fresh sweeps retain one measured request per point; reconstruction work occurs only after server state is lost.

Evidence: [interrupted-prefix receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-prefix-resume-20261213.json). All 38 CPU tests and the real Gemma MTP3 interruption after the A-to-B switch pass. Seven requests produce four accepted points and three separate unscored reconstructions; all original accepted hashes remain unchanged.

#### G6.3f - Attribute the four-slot host-memory failure

- [x] Preserve both final-sweep host OOMs at four slots x 56K, the 64 completed comparisons and the failed memory-monitor parser. Keep the four missing measurements unqualified.
- [x] Trace checkpoint geometry and retention before changing inference. Repeat only an explicitly unscored 8K/16K/24K diagnostic with the unchanged engine, 512 outputs per slot and a bounded host-memory monitor.
- [x] Match all 6,144 diagnostic IDs and record checkpoint counts, payload and process RSS separately. Verify restoration of the original production image/configuration.
- [x] Identify the global-microbatch/per-slot checkpoint mismatch and export-before-eviction peak. Keep checkpoint reduction, byte-aware retention and final sweep completion open pending TDD.

Evidence: [host-memory attribution](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-host-memory-review-20261214.json), [measurements](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-host-memory-review-20261214.csv). The 256-token global microbatch is divided into roughly 64 tokens per slot, but near-end checkpoint eligibility still uses 256. Each request creates five overlapping 325 MiB SWA snapshots per slot; minimum checkpoint spacing is bypassed near the end. The three-point trajectory retains 20/40/60 checkpoints and consumes 10.43/18.10/25.81 GiB RSS. Canonical full KV is referenced rather than copied by these snapshots. Count-based retention permits up to 32 per slot, and new snapshots are exported before old entries are pruned. This explains the dominant RAM growth; it is not a memory fix or new throughput qualification.

#### G6.3g - Remove redundant tail snapshots in the shared server path

**Target:** checkpoint creation follows the request's intended tail frontiers rather than the number of grouped prefill batches inside the global tail window. For a plain text request with both native tail opportunities available, retain at most two tail snapshots regardless of selected-slot count. Required user-message checkpoints remain separate; short prompts, coincident frontiers and explicit checkpoint limits may produce fewer snapshots. Preserve forward microbatch geometry, native checkpoint contents and restore semantics.

This is shared server work. Gemma checkpoints contain bounded SWA KV; Qwen checkpoints contain recurrent state. Both pass the same checkpoint eligibility and grouped export path in `tools/server/server-context.cpp`. Fewer unnecessary exports should reduce host retention and serialization in both models, and can avoid synchronization, state materialization or device-to-host copies depending on the storage path. The measured 325 MiB snapshot and five-per-slot growth apply to the recorded Gemma Q8V4 configuration only. Qwen's payload and benefit require their own measurement. Server context checkpoints remain distinct from speculative recurrent rollback storage; `ram`, `vram` and `compact` must keep their existing meaning.

##### G6.3g.1 - Establish independent checkpoint-count and restore RED tests

- [x] Extend existing server/prefill and context-checkpoint fixtures. Reproduce five tail snapshots per slot for a 256-token global batch split across four slots, with the intended two-tail contract failing before implementation.
- [x] Cover one/two/three/four/nine selected slots, nondivisible token budgets, asymmetric histories, changing cohorts and sparse logical IDs. Distinguish tail snapshots from user-message snapshots and prevent duplicate export at coincident frontiers.
- [x] Cover short prompts, cached suffixes, retries, checkpoint limits zero/one/two/default, minimum spacing and image boundaries. Preserve required user-message checkpoints and rejection of unsupported restore positions.
- [x] Freeze native restore/logit/state references for Gemma SWA and Qwen recurrent checkpoints. A lower count alone cannot establish correctness; do not disable checkpointing to make the RAM test pass.

The [tail-count RED receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-tail-snapshot-red-20261214.json) records 66 intended assertion failures and zero exceptions in the normal CPU-only build. The mechanically extracted legacy condition still produces five four-slot and eleven nine-slot snapshots. No compilation failure is counted as RED. Broader lifecycle/model qualification remains open.

The [changing-cohort extension](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-changing-cohorts-20261215.json) adds 108 native-reference trace scenarios and 216 assertions. Per-slot quotas vary through 1/2/3/4/9-slot shares and nondivisible remainders across uncached/cached histories, three prompt totals and spacing values 0/64/8192. Tail-only requests retain two new records; user-message traces and required recovery points match. All 18 tests/37,362 assertions and the updated ASAN/UBSAN queue suite pass. Sparse model IDs, byte/format and image/lifecycle components retain their separately recorded scopes; no nine-long-context weight-loaded claim is added.

##### G6.3g.2 - Select only the required per-request tail snapshots

- [x] Reuse the existing request progress, native tail offsets, checkpoint records and grouped export APIs. Add the smallest shared decision helper or state needed; avoid model-name gates, another scheduler or a new snapshot format.
- [x] Separate snapshot eligibility from prompt filling. Suppressing redundant exports must preserve the actual token batches, sequence masks, native coordinates and logits requests used by the matched parent.
- [x] Admit each intended tail opportunity once from actual per-slot progress. Keep distinct user-message checkpoints, explicit count limits and minimum-spacing behavior; handle joined/resumed slots without repeating an already represented frontier.
- [x] Preserve canonical host histories, SWA pruning/live headroom, Qwen recurrent materialization, speculative state capture and the existing checkpoint serialization/replay contracts. Do not alter arena sizing, rollback representations or CUDA kernels.
- [x] Pass the RED/GREEN count tests and independent restored state/logit comparisons. Commit this completed subphase with a title-only message and retain parent/raw failure evidence.

The [functional GREEN receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-tail-snapshot-unit-green-20261214.json) records all 393 assertions passing through the normal CPU CTest. Request-local scheduling state suppresses intermediate near-end exports after the first successful tail snapshot, while the final batch remains eligible. This is implementation and CPU qualification; fresh model/resource, restore and lifecycle gates remain open below.

##### G6.3g.2a - Preserve checkpoint-dependent prefill batch boundaries

- [x] Reproduce a user-message boundary moving when an intermediate tail snapshot is suppressed. Freeze the original batch-cut predicate and retain an actual assertion RED.
- [x] Keep scheduling-frontier metadata separate from retained recovery payloads. Preserve cancellation/clone/cache behavior and reset invalid metadata on checkpoint invalidation/load.
- [x] Pass the independent 432-case boundary matrix, adjacent ASAN/UBSAN suites and focused model controls on the final application.

The [batch-boundary RED](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-batching-red-20261214.json) records 15 intended failures among 37,142 assertions. With a 64-token slot quota and 64-token checkpoint spacing, the original batch runs from token 8,010 to 8,074, while using only retained snapshots cuts it at 8,060. This is a scheduling regression even when the saved snapshot contents remain correct.

The [CPU GREEN](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-batching-green-20261214.json) passes all 37,142 assertions and the three adjacent ASAN/UBSAN suites. One scalar records a scheduled frontier without a KV copy. Normal CMake also builds the final server against the unchanged native and CUDA libraries. Model controls on this server revision remain separate from the earlier resource measurements.

The [final-server controls](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-batching-models-20261214.json) preserve 8,192 exact IDs/settings/work counts across six Qwen/Gemma cases, with every throughput floor passing. These temperature-1 controls exercise the final scheduling metadata; the 432-case CPU trace matrix supplies the custom-spacing/user-boundary coverage. A full weight-loaded custom-boundary matrix is not claimed. The controller exits successfully and restores the original production identity and health.

##### G6.3g.2b - Invalidate virtual frontiers after a cancelled-prefix rewind

- [x] Reproduce a future scheduling frontier surviving a shortened prefix when no retained snapshot is erased. Keep the original batching reference and actual assertion RED.
- [x] Reset scheduling metadata beyond the retained token count before filling a new request. Keep equal/older frontiers, recovery payloads and serialization unchanged.
- [x] Pass the native batch-trace regression and adjacent sanitizer suites. Keep the running atomic sweep's original application identity; its default growing-prefix episode is separate from this cancellation edge.

The [rewind RED](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-frontier-rewind-red-20261214.json) records two intended failures among 37,146 assertions. The request is cancelled inside the tail, rewound to 8,020 tokens and extended; a removed virtual frontier must not suppress the original cut at 8,090.

The [rewind CPU GREEN](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-frontier-rewind-green-20261214.json) passes all 37,146 assertions and three adjacent ASAN/UBSAN suites. Before refilling, a marker beyond the retained token count is reset; a marker at the retained frontier stays valid. Recovery data and serialization are unchanged. The rebuilt application has the same native/CUDA libraries; its focused model replay and performance controls are recorded below.

The [final guard model controls](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-final-guard-models-20261215.json) preserve all 7,296 candidate IDs/settings/integer work counts. Both edited-prefix replays match the earlier tail-deduplicated reference with no additional prefill; the new Qwen K4V/Gemma MTP3 performance controls retain 100.48%/101.43% of their historical references. These new timings run after the stale profiler session is shut down. The historical-reference isolation audit remains explicit. The controller exits successfully and restores the original production configuration and health.

##### G6.3g.3 - Qualify both models and measure memory/phase costs

- [x] Repeat the explicitly unscored Gemma four-slot 8K/16K/24K resource trajectory using target-only and MTP3. Require the two-tail contract, exact matched output IDs/settings/work counts and lower retained checkpoint payload; record checkpoint counts, payload, allocation peak, process RSS and canonical KV separately.
- [x] Compare Qwen target-only, MTP3, DFlash7 and DFlash7+K4V with one and multiple selected slots. Include cached-prefix and post-parallel sparse continuations, with `ram`, full `vram` and `compact` recurrent rollback controls at profiles that fit the card.
- [x] Preserve append/rewind, cancellation, slot reuse, image/prefill/decode transitions and save/load behavior. Reuse existing lifecycle and format fixtures, including unsupported/rejected paths; a tail-only change must not discard a necessary user-message restore point.
- [x] Measure prefill/checkpoint-copy and phase-activation costs separately from fixed-plan decode. Require the existing 97% decode floor at every matched control; do not infer a steady-decode gain from lower RAM or shorter prefill.
- [x] Publish measured results for each model with unchanged protocol/runtime provenance. Five-to-two tail copies imply 60% less tail-snapshot payload for the same retained requests; treat that as a payload estimate, not a promised 60% RSS reduction or a measured Qwen speedup.
- [x] Commit the completed scoped model/resource qualification separately with a title-only message. Leave missing hardware or memory-limited profiles explicitly unqualified.

Scoped evidence: [Gemma memory and outputs](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-tail-memory-models-20261214.json), [Qwen matched speed controls](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-tail-qwen-performance-20261214.json), [placement/replay controls](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-tail-qwen-placements-20261214.json), [retirement model controls](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-retention-models-20261214.json) and [edited-tail recovery](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-tail-edited-replay-20261214.json). Target and MTP resource profiles retain their actual application/admission identities. Qwen's four-slot K4V control creates 20 -> 8 snapshots and reports 3,337.22 -> 1,334.89 MiB checkpoint payload; its eight unchanged-work speed controls retain 99.47%-100.76%. Fourteen scoped placement profiles match 3,352 candidate IDs/settings/work counts. RAM/DFlash sparse-pair fitting measures maximum 2,280 MiB and launch 2,264 MiB after the existing 16 MiB reserve, rather than borrowing compact's 2,292 MiB arena.

An edit whose common prefix falls inside a removed intermediate frontier can need extra native prefill. Both recorded target-only models preserve all 64 edited output IDs but re-evaluate 128 additional tokens. This is a cache-granularity tradeoff, not a matched-work speed comparison; unchanged/growing-prefix cases retain their exact-work gates. Native forward-batch splitting at user boundaries with custom checkpoint spacing remains a separate audit/test gate before closure.

The [archival export-envelope measurements](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-export-envelopes-20261215.json) and [CSV](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-export-envelopes-20261215.csv) separate checkpoint work from the forward/decode measurements without another GPU run. At four 24K histories, target/MTP inclusive export envelopes total 3.741/3.885 s for five cohorts before deduplication and 1.463/1.452 s for two afterward. These intervals include native capture, quiescence/synchronization, allocation/serialization and record publication. Previously queued GPU work may contribute to the wait; only the current forward batch is known to be submitted afterward. They are unscored archival observations with uncontrolled CPU/environment effects, not pure DMA times or a statistically established latency speedup. G5 records phase activation/park separately; the matched decode controls retain their own sampling/runtime identities and profiler-isolation caveat.

#### G6.3h - Bound checkpoint export peaks and finish the interrupted sweep

This follows the tail-selection fix. Eliminating redundant copies reduces the observed accumulation but a 32-per-slot count limit still permits large retained histories in a long session. Keep this retention investigation separate from the proven tail-selection defect.

- [x] Add an allocation-peak RED showing that exporting replacement snapshots before pruning retains old and new payloads simultaneously. Reuse the existing checkpoint/container ownership and accounting rather than adding another allocator.
- [x] Determine eligible evictions before exporting replacements and bound staging lifetimes. Preserve required restore frontiers and all-or-nothing checkpoint publication; failed exports must leave valid recovery state without partially publishing a cohort.
- [x] Measure the final sweep and sustained-retention profiles, and qualify the user-selected `--ctx-checkpoints 8` configuration at the recorded scope. Preserve per-slot count semantics. A global byte-budget feature is deferred; arbitrary workloads and process-wide memory bounds remain outside this qualification.
- [x] Use the corrected finite memory monitor, preserve both original OOMs and validate production restoration. Keep measured counts/RSS and separately reported or estimated payload/canonical/transient categories distinct; do not claim an exact allocation census from RSS samples.
- [x] Preserve the 64 earlier accepted comparisons and the failed unchanged-parent asynchronous MTP reconstruction with their original identities. The user selected a new versioned atomic-admission 16-point four-slot sweep rather than treating a new episode as an exact replay of the old one.
- [x] Complete the new atomic-admission target-only/MTP3 grid from 8K through near 64K each (16 points total), with genuine four-slot prefill/decode, unchanged slot mapping, 512 outputs per slot and the aggregate-context speed target. Preserve exact reconstruction gates within this new protocol and label imported historical serial references.
- [x] Update the figures and qualification receipts after the scoped RAM/restore gates and missing context points pass. Record the selected count-8 resource configuration separately from the original throughput observations. Make title-only stage commits and retain the broader G5/G6 release limits.

The [retention RED receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-retention-red-20261214.json) preserves three intended payload-lifetime failures among 36,696 assertions. All 36,288 independent parent-policy cases pass, as do latest-recovery, capacity-one and duplicate-frontier safety controls. This establishes the export-peak defect without allocating model-sized buffers or counting build errors as RED.

The [functional retention GREEN](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-retention-unit-green-20261214.json) passes all 36,696 assertions and the three adjacent CPU ASAN/UBSAN suites. Metadata planning selects the existing policy's victims, retains the latest recovery while exporting and completes retirement only after success. Duplicate replacements conservatively retain post-export trimming so coalescing order stays unchanged. No byte budget or new snapshot format is introduced. Actual model peaks, failed-export/cohort lifecycle and final sweep completion remain required above.

The [atomic-admission TDD receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-atomic-admission-tdd-20261214.json) records the legacy-transport failures and all 43 passing public sweep/prefix tests. The new protocol submits a complete vector-prompt cohort and has distinct run/fit identities. It leaves the default pinned protocol and all historical scores unchanged. The final model sweep remains open.

The [completed atomic16 sweep](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-atomic-four-slot-sweep-20261215.json) passes every aggregate-context floor and both former four-slot 56K host-OOM endpoints through near-64K. Sampled process RSS peaks are 33.69/34.14 GiB for target/MTP3. The new episode delivers 32,768 tokens without replacing any historical sample; its frozen application remains `a8`. The final rewind-guard revision and broader lifecycle/byte-budget/release limits keep their own qualification.

##### G6.3h.1 - Make checkpoint cohort publication failure-safe

- [x] Extract the current per-slot publication path into a shared internal helper and reproduce partial publication with normal assertion failures. Cover failure at every cohort index, allocation exceptions, capacity one and latest-recovery lifetime.
- [x] Prepare every snapshot/speculative payload, list node and retirement plan before publishing a cohort. Commit through nonallocating list operations; preserve the native final retention policy and scheduling markers.
- [x] Pass normal and ASAN/UBSAN failure/success/retention tests, then focused real-model and performance controls on the new source. Retain prior measurements with their actual source identities.

The [publication RED](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-publication-red-20261215.json) records 638 intended failures among 39,214 assertions, with zero exceptions or skips. The earlier 37,362 assertions remain passing. A later preparation failure can currently leave earlier slots published, and capacity one can lose the old recovery before payload preparation succeeds.

The [functional publication GREEN](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-publication-green-20261215.json) passes all 40,967 assertions and the adjacent ASAN/UBSAN suites, including successful retry after failure and failed preparation after real early retirement. Every payload, list node and retirement mask is staged before commit. The serial path also protects its latest recovery before capture. No CUDA code or snapshot format changes; weighted controls on this new source remain open.

The [publication model controls](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-publication-models-20261215.json) preserve all 5,504 candidate IDs/settings/work counts across serial capacity-one, four-slot capacity-four and normal speculative profiles. Clean matched Qwen K4V/Gemma MTP3 controls retain 99.62%/99.78% of their immediate references. Native/CUDA libraries are unchanged. The controller exits successfully and restores the original production configuration; this does not close the separate long-session RAM decision.

##### G6.3h.2 - Qualify sustained retention and choose the host-memory policy

- [x] Measure many small cached appends separately from the eight-point context sweep. Use the existing count limits, real four-slot allocation, natural outputs and a finite owned-process memory guard; retain guarded partial work as unqualified resource evidence.
- [x] Choose the finalization target: qualify and document the existing `--ctx-checkpoints 8` configuration, as selected by the user. Preserve the server default and per-slot count semantics; no global byte-budget feature is added.
- [x] Reflect the selected configuration in user commands/reproduction metadata and complete the retention-configuration ledger. Do not present a count limit as a process-wide byte guarantee.

The [sustained-retention probe](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-long-session-retention-20261215.json) compares the same new publication build with per-slot limits 32 and 8. Limit 32 completes nine requests and reaches the 30 GiB diagnostic guard during request ten. Limit 8 completes all 40 requests, settles at seven retained records per slot, ends at 13.42 GiB RSS and has a sampled peak of 14.82 GiB. This is an unscored resource comparison at 8K-10,688 tokens per slot with 64 outputs per request; it is not a full near-64K, throughput, cross-policy numerical or arbitrary-session bound. The [chart](../../media/gemma4-checkpoint-retention-count-limits.png) preserves the guarded incomplete request explicitly. The user selected qualifying the existing count of 8. The arena finder and SWE reproduction script now forward and record that value, with default identities preserved when the option is omitted; a separate MTP3 sustained-retention run completes its mode scope.

The [selected count-8 qualification](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-count8-qualified-20261215.json) completes 40 short-append requests per slot for both target-only and MTP3 (20,480 delivered tokens total), with stable seven-record retention and final RSS 13.42/13.84 GiB. Command/report propagation and configuration-identity checks pass independent RED/GREEN tests, full typing, 120 Python tests and clean editorconfig. The server default remains unchanged. The user-selected existing-count path closes this configuration decision; a global byte budget is deferred. This does not requalify old throughput observations as count-8 measurements or close unsupported platform/full-matrix limits.

#### G6.4 - Close the phase and prepare release

- [x] Check the single-active 97% floor and the parallel-above-single target at each directly comparable measured point. List and investigate each miss; a correct fallback or an overall average does not close a performance failure.
- [x] Keep historical runtime, current native baseline and final candidate results separately identified. Record maximum fitted and chosen launch arenas so capacity changes are not mistaken for kernel gains.
- [x] Run the required repository/CI checks and final numerical/lifecycle/initialization sentinels on the exact release build. Retain qualification limits for hardware/model combinations that cannot be tested.
- [x] Update README/feature tables with the actual accelerated shapes/formats and fallback behavior, reproduction commands and measured plots. Remove temporary hot-path logging/private toggles; retain optional diagnostics with negligible disabled cost.
- [x] Close only completed checklist items and retain deferred work with its measured reason. A later production rollout uses the qualified commit/configuration and explicit deployment instruction; it is separate from completing this plan.

#### G6.4a - Document the qualified implementation and controls

- [x] Describe native-geometry full-attention pages, register redistribution and direct bounded local-KV loads in the README.
- [x] Publish matched target/MTP3 controls with temperature-1 sampling, arena/input identity and attribution limits. Keep the original Qwen charts clearly identified.
- [x] State the Linux/CUDA13.0.88/SM120a/Q8V4 acceleration scope and native fallback for other pairs/shapes/builds. Link numerical, device, model and format evidence.
- [x] Keep full-sweep plots, complete parity/lifecycle/platform gates and final release closure open.

The README update describes the currently qualified code and measured controls; it does not claim completion of the remaining release matrix.

**Exit:** a clean clone can reproduce the benchmark protocol and plots; the support matrix and point-by-point numerical, allocation and performance outcomes are explicit. No all-context, all-format or cross-architecture claim exceeds the recorded evidence.

#### G6.4b - Run clean tracked-source checks

- [x] Install CI dependencies in an isolated clean local clone, including CPU PyTorch and the pinned type checker. Exclude user experiment files.
- [x] Pass full Python typing and all 38 sweep, 5 prefill-harness and 46 Gemma-harness unit tests.
- [x] Resolve historical CSV line-ending failures without changing parsed values, pass editorconfig and validate all 155 model mappings.

Evidence: [clean-source check receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-source-checks-20261213.json). Allowed unused-ignore typing warnings remain. No hosted Windows, GPU or throughput acceptance is implied.

### G7 - Portable C1/C2/C4 direct-page decode

**Target:** integrate the ordinary D512/GQA8 page kernels for Gemma full-attention decode on SM75, SM80/86 and SM89, covering **Q8V8, Q8V4 and Q4V4** at native C1/C2/C4 geometries without `setmaxnreg`. Preserve the existing qualified SM120a paths; extend its portable C1/C2/C4 format coverage through the same gates. Keep the native math, masks, absolute positions, reduction partitions, continuation format, resident/ring ownership and arena policy.

**Initial scope:** C1/C2/C4 means the existing one-, two- and four-query tiles. Portable C8 enablement and zero-spill C8 redesign are deferred. The qualified SM120a Q8V4 C8 producer/consumer kernel remains unchanged; other C8 operations retain their existing native fallback. Native tile selection is preserved: do not force a larger operation into C4 to claim acceleration. On Ampere/Ada, multi-slot MTP3 target verification commonly selects C8, so G7 does not claim acceleration for that operation. Turing already caps its native query tile at C4. Prefill continues through its existing native/span paths; page admission remains decode-only.

The portable kernels are not universally spill-free. G7.3a checks all three formats with CUDA 13.0.88: all 36 dense C1/C2/C4 variants across SM75/80/86/89 report zero compiler spill stores/loads. Some general-layout variants still spill, and automatic stack frames remain nonzero. Keep compiler spill reports, automatic local frames and measured latency separate. General-layout correctness and performance remain required; eliminating every general-layout spill is not part of this initial optimization.

| Target | G7 page target, after qualification | Existing C8 behavior | Current portable C1/C2/C4 evidence |
| --- | --- | --- | --- |
| SM75 / Turing | C1/C2/C4 for all three KV formats | Native C4 query tiling; no C8 page kernel | 432 exact target-PTX profiles on SM120; representative page memory/race/synchronization checks pass; no physical Turing result |
| SM80/86 / Ampere | C1/C2/C4 for all three KV formats | Preserve native selection and fallback | 432 exact target-PTX profiles each on SM120; representative SM80 page sanitizers pass; no physical Ampere result |
| SM89 / Ada | C1/C2/C4 for all three KV formats | Preserve native selection and fallback | 432 exact target-PTX profiles on SM120; no physical Ada result |
| SM120 / qualified SM120a | Ordinary C1/C2/C4 for all three formats, independent of role-kernel availability | Qualified SM120a preserves the Q8V4 C8 specialization; other builds/formats retain C8 fallback | Actual page operator/reader, all-format weighted cohort and matched performance controls pass at their recorded scopes |
| Other compiled targets / disabled FA families | Preserve native fallback until separately admitted and qualified | Unchanged | No new hardware qualification claim |

Each requested format must execute actual C1/C2/C4 page kernels in eligible, ready test cases before its page support is marked complete. A successful native fallback is functional evidence, not an acceleration pass. Resource-limited or unready views continue to fall back safely.

#### G7.0 - Record the accepted scope and prototype evidence

- [x] Accept portable C1/C2/C4 as the initial target and defer portable C8 enablement and spill redesign. Preserve the SM120a specialization.
- [x] Include Q8V8, Q8V4 and Q4V4 in the production target, while labeling the existing portability measurements Q8V4-only.
- [x] Record per-target/per-policy spill counts, four packaged compiler/SASS checks, source hashes and the existing numerical/sanitizer evidence.
- [x] Separate compiler checks, older-target PTX execution on the RTX 5070 Ti and physical older-GPU qualification. The 32 C8 profiles per Ampere/Ada target do not qualify C1/C2/C4.

Evidence: [portable-page research receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-portable-pages-prototype-20261219.json). Raw sources, commands, rejected candidates and measurements remain in `/home/raymond/LLM/gemma4-portable-pages-20261219/`. The dense Q8V4 small tiles compile without spills; this does not establish the same property for general layouts or other formats. Implementation and qualification are tracked below.

#### G7.1 - Productize the D512 shared-output retirement fix

- [x] Add a focused regression to the existing native/page fixtures for the multi-warp `np == 1` C4 geometry, including successive output-feature chunks and a CTA continuing into another output tile. Reproduce a real shared-memory race and numerical corruption against the frozen parent.
- [x] Promote the read-retirement barrier correction into the shared D512 math. Preserve D256 predicates, existing D512 `np > 1` barriers, math-thread coordinates, arithmetic and canonical state layout.
- [x] Compare corrected native and page output, ordered reduction metadata, partial checkpoints and normalized final bytes under the same conversion policy. Cover ordinary and compact-bound masks, padding, tails and whole/resumed delivery.
- [x] Require the same focused racecheck filter to detect the unfixed native/page race and report zero hazards/errors after the correction. Run memory and synchronization checks; retain tool time limits as incomplete runs, not passes.
- [x] Verify D256 and qualified SM120a regressions independently; do not change producer/consumer barrier counts or infer model equivalence from final operator output alone.

The prototype found 144 race errors in the old native/page C4 layout. The corrected research run completes 96 numerical profiles with focused instrumentation of all changed C4 cases and zero hazards/errors/warnings. Its broad racecheck hit a 900-second guard before final analysis completed. Preserve that distinction when promoting the regression.

##### G7.1a - Focused race regression and synchronization correction

- [x] Add an independent constant-row scalar oracle and real four-warp C4 geometry to the existing decode-chunk fixture, including two output chunks and successive output tiles. Do not rewrite device metadata.
- [x] Capture native-span/page numerical corruption and racechecker RED before the barrier change; preserve the initial mask-fixture setup error separately.
- [x] Pass exact output, memory/race/synchronization, existing conversion tests and registered CTest targets. Register explicit unavailable-device/build skip handling.
- [x] Compile independent parent/fixed Qwen D256 and qualified SM120a page families. All 12 D256 and eight SM120a function instruction sequences are identical.

Evidence: [focused retirement RED/GREEN](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-output-retirement-20261219.json). The new fixture compares 36,700,160 output words; every word matches after the fix. Full-model gates remain G7.4. This completes the focused subphase, not the integrated state/mask matrix.

##### G7.1b - Complete integrated continuation and mask controls

- [x] Complete the corrected-native/page partial-state, ordered-fixup, compact-mask, padding/tail and resumed-delivery matrix through the integrated factories. G7.2b records 132 exact available-device operator profiles, including 120 comparisons with an independent frozen backend. Supplemental compiled-target numerical and sanitizer coverage continues in G7.3.

**Exit:** the repository contains the targeted synchronization fix and a reproducible semantic RED/GREEN regression; no byte tolerance is relaxed and no private overlay is required.

#### G7.2 - Integrate portable factories, preparation and admission

- [x] Instantiate format-aware D512/GQA8 C1/C2/C4 page kernels for Q8V8, Q8V4 and Q4V4, using existing page lookup, conversion and native attention bodies. Reuse current internal interfaces or preserve their existing callers when extending them.
- [x] Select native physical thread counts for each compiled geometry. Keep the qualified SM120a Q8V4 C8 physical geometry and register redistribution unchanged; exclude C8 from new portable admission.
- [x] Gate by device/compiled features, KV format, head geometry, query tile and actual resources. Preserve SM60/61/70, Flash-Attention-disabled and unavailable-kernel fallback. Do not add a model-specific CLI flag or change the native query-tile choice.
- [x] Prepare only the eligible C1/C2/C4 family for each target and format before arena admission. Reuse the existing native launch/resource plan and real function attributes; avoid preparing an unsupported C8 variant that would reject an otherwise valid small-tile family. Per-format compiler resources are recorded in G7.3a; exact arena-fit qualification remains G7.4.
- [x] Test atomic preparation, injected failure, retry and format isolation. Prepared Q8V4 state must not publish Q8V8/Q4V4 readiness, select a wrong decoder or leak partial family initialization.
- [x] Reuse the existing resident/ring page plan, leases and retirement fences. Keep decode-only page admission, whole-layer readiness requirements and bounded native fallback; introduce no additional KV bank, scheduler, allocator or checkpoint format.

##### G7.2a - Typed portable factories and host capability gates

- [x] Reproduce missing portable geometry and format factories against the unchanged parent: 96 failures in 349 assertions. Preserve the Q8V4 wrapper while adding a format-aware factory.
- [x] Pass all 349 host assertions using the actual changed production CUDA factory objects, with CUDA devices hidden. This focused executable links unchanged dependencies from the frozen application; it is not yet a full candidate-backend runtime pass.
- [x] Verify all eight pre-existing SM120a Q8V4 C1/C2/C4/C8 function instruction sequences remain identical. The new object adds 12 Q8V8/Q4V4 functions; the Qwen D256 kernel bodies are unchanged.
Evidence: [typed factory RED/GREEN receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-portable-factories-20261219.json). This completes the focused factory subphase. The actual SM80 object also compiles 18 portable functions with no register redistribution; other target compilation, device execution, memory fit and performance remain separate gates.

##### G7.2a.1 - Keep host factory tests compatible with CUDA 12

- [x] Reproduce the CUDA 12.6 host-fixture compilation failure from mixed typed and untyped pair initializers on the SM60 fallback build.
- [x] Use typed arrays for the same format cases; preserve every assertion and leave production code unchanged.
- [x] Compile the current factory sources and fixture for SM60 and SM70 with CUDA 12.6. Both host runs pass 349 assertions with devices hidden and no D512 page device kernels. This is legacy fallback evidence, not physical P100/V100 execution or portable-kernel qualification on CUDA 12.

Evidence: [CUDA 12 fixture RED/GREEN receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-cuda12-fixture-20261219.json).

##### G7.2b - Preparation, query-tile admission and reader integration

- [x] Prepare exactly the eligible family, publish readiness only after every member succeeds, retry failures and keep formats and head dimensions independent.
- [x] Admit only requested native tiles with actual factories; larger unqualified tiles retain native fallback. Exercise actual page receipts through the existing reader, including one streamed target and resident-only/readonly fallback.

Evidence: [integrated admission RED/GREEN receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-admission-20261219.json). The full current backend passes 349 host factory assertions, 114 preparation assertions, 132 new operator profiles and 21 single-reader format/lifecycle scenarios. The independent parent rejects Q8V8 preparation; the corrected implementation initializes six kernels per new format without requiring C8. Existing Qwen, Gemma C8 and dimension-isolation checks also pass. Multi-source expansion, remaining tool checks, full-model and performance gates remain in G7.3/G7.4.

**Exit:** all three formats can dispatch their actual portable C1/C2/C4 kernels where admitted, while incompatible views and larger native tiles preserve correct fallback.

#### G7.3 - Complete numerical, format and lifecycle qualification

- [x] Extend the existing frozen native/page tests across SM75, SM80, SM86 and SM89, all three KV formats, C1/C2/C4, general/dense conversion policies and conversion flags. Complete the Ampere/Ada small-tile runtime matrix instead of reusing its C8 results. Execution is target PTX on SM120, not physical older hardware.
- [x] Cover one-/two-/three-/four-query operations, query tails, batches larger than one tile, sparse slot IDs, asymmetric histories, leading holes, permuted pages and independent K/V strides. Keep page pointers, generation checks, readable bounds and native block/state IDs valid.
- [x] Cover compact-bound masks, shared-prefix visibility, delayed uploads, ring wrap, cancellation/rewind, slot reuse and a single continuation after parallel prefill through the operator/reader suites and weighted lifecycle sentinels. Reject unready or stale views without altering output or workspace. G7.4f's new server cancellation/arrival matrix uses Q8V4; the all-format operator, cached/cohort and image matrices remain separate evidence, not an all-format fault-injection claim.
- [x] Require intermediate output, reduction metadata, canonical continuation bytes and final outputs to match corrected native references. Reuse G6 format oracles; do not loosen tolerances across different conversion policies.
- [x] Run memory/race/synchronization checks for the C1/C2/C4 format families using the representative SM75 and SM80 target implementations on SM120, with explicit evidence of real page dispatch and native fallback. SM86/89 have the full numerical matrix; no physical older-GPU sanitizer qualification is implied.
- [x] Match full-model Gemma target-only and MTP3 outputs, draft/work counters and settings on the available qualified hardware, including cached requests, vision, checkpoint count 8 and changing selected cohorts. G7.4c/e cover all three formats with the frozen production control; independent native byte controls remain separate. Record inaccessible native-reference or hardware profiles explicitly.

##### G7.3a - Compiler resources and inactive-build gates

- [x] Compile the production factory translation unit for SM75, SM80, SM86 and SM89: 18 functions per target, covering all three formats and both C1/C2/C4 loader policies. No object contains register-redistribution instructions.
- [x] Pass 349 host factory assertions per target with unavailable role/SWA factories. Keep the shared selector host object distinct from target-specific device compilation; these checks do not execute a GPU.
- [x] Pass the real FA-disabled and Q8V4-disabled build variants, 350 host assertions each. The latter retains actual Q8V8/Q4V4 factories. Keep the CUDA 12 SM60/SM70 fallback receipt separate.
- [x] Record all 72 compiler resource rows. Every dense variant has zero spill stores/loads; general variants that spill number four on SM75, five on SM80, and three each on SM86/SM89. Automatic stack frames remain nonzero and are not register spills.

Evidence: [compiler/build-gate receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-build-resources-20261219.json) and [resource table](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-portable-resources-20261219.csv). Independent compiler checks can complete alongside G7.2b; GPU numerical, full-model, fit and throughput gates remain open. No physical older-GPU or Windows qualification is implied.

##### G7.3b - Compiled-target numerical, tool and multi-source controls

- [x] Pass 432 primitive profiles per SM75/80/86/89 target, all three formats, general/dense policies and ordinary/compact masks. Compare complete partial output, ordered fixup metadata, canonical checkpoints and final output with an independent packed native input. These are target PTX executions on SM120; explicit small geometries also exercise batches larger than a tile without changing inference tile selection.
- [x] Extend the existing reader fixture to all three formats with two, three and four asymmetric sources, leading holes, permuted/interleaved rows and compact masks. All 45 profiles pass 3,456 assertions and require real page receipts with no gather for eligible reads.
- [x] Prove that the numerical/page-adoption checks fail for an incorrect valid map and a withheld extension. Prove sanitizer instrumentation with an intentionally invalid used device map; preserve ineffective setup controls separately.
- [x] Pass memory, race and synchronization tools over all 27 smoke profiles for both representative SM75 and SM80 page families. Every normal run has zero errors; racecheck has zero hazards/warnings. The intentional fault is not included in these passes.
- [x] Register the multi-source mode with unavailable-device/compiled-target skips. Rebuild and pass its CPU host code in Release and ASAN/UBSAN; retain the earlier complete six-suite runs.

Evidence: [numerical/lifecycle/tool receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-numerical-tools-20261219.json). Weighted model, actual server sparse-slot/cached/vision/cohort transitions, exact memory admission and throughput checks remain separate G7.4 work. Physical older GPUs and Windows remain unqualified.

##### G7.3c - Record the qualified Blackwell format resources

- [x] Parse the accepted production-object compiler log for all 18 SM120a C1/C2/C4 variants: three formats, general/dense layouts. Every variant has zero compiler spill stores/loads and a 16-byte automatic frame.
- [x] Match the object hash with the earlier typed-factory instruction-identity receipt and preserve the separate 72-row older-target table, including its general-layout spills. No inference source, object or successful timing sample changes.

Evidence: [Blackwell resource receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-blackwell-resources-20261219.json) and [18 compiler rows](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-blackwell-resources-20261219.csv). This records existing compiler output; it does not equate an automatic frame with a register spill or infer performance on other GPUs.

**Exit:** coverage is explicit per architecture, format and loader policy. Compiler-only and PTX-on-SM120 checks remain distinct from physical older-GPU and full-model results.

#### G7.4 - Protect performance, memory fit and Qwen

- [x] Measure C1/C2/C4 attention and complete reader cost separately from prefill and transition costs, then run matched server controls at recorded short, streamed and near-limit contexts. Score actual page adoption; keep C8 controls labeled as unchanged fallback or specialization.
- [x] Compare identical prompts, slot count, model/draft mode, KV format, output budget, sampler and arena. Use target-only and MTP3 with one to four selected slots; distinguish draft forwards, target verification and prefill geometries. The one-through-four format/cohort matrix is unscored; scored Gemma controls are the G7.4a single-active grid and two-slot Q8V4 MTP3 point.
- [x] Preserve the existing 97% per-point single-active parity floor and investigate every regression. Keep accepted timing samples immutable, with no warmups, reverse-order timing or successful timing retries.
- [x] Record register, shared-memory, automatic local-frame and spill counts for every format/target/policy. Confirm spill-free claims from actual compiler reports; evaluate general-layout variants by numerical correctness and measured latency rather than declaring them spill-free.
- [x] Initialize the actual kernel, local-memory backing and operator requirements before fitting. Validate bounded runtime admission and CUDA-graph instantiation without hiding late allocations in an additional arbitrary reserve; preserve the established once-applied 16 MiB graph reserve. G7.4d distinguishes fitted boundaries from full-history and image-capacity qualification.
- [x] Preserve qualified SM120a Gemma performance and Qwen D256 correctness/performance across target-only, MTP3, DFlash7 and DFlash7/K4V with Q8V8/Q8V4/Q4V4. G7.4g covers all 12 Qwen format/mode pairs at two 8K histories; it is not a new full-context parity grid. Sparse Gemma continuations, cache restoration and unchanged context/arena placement have their separate model/reader controls.
- [x] Pass relevant CPU Release/ASAN/UBSAN, CUDA build/factory, source/style and public server tests. G7.2b/G7.3b record the native test groups; G7.4c/e/f/g record model controls; G7.5 records source and public harness checks. Record supported-toolchain and Windows qualification separately from local Linux results.

##### G7.4a - Matched available-card production-weight guards

- [x] Compare Q3_K_M Gemma with the projector loaded, configured slots 4, selected slots 1, all three KV pairs, a fixed 1016 MiB arena and short/streamed/near-limit histories. Every point produces 512 outputs with temperature 1, seed 1234 and checkpoint limit 8.
- [x] Preserve all nine target-only pairs at 8K, 96K and 240K, including natural-prefix cache reuse for the long groups. No warmups, reverse-order timings or successful timing retries. All output IDs, settings and integer work/cache counts match.
- [x] Pass the existing Q8V4 MTP3 two-32K guard with exact 1,024 outputs and draft/work counts. Its aggregate throughput changes from 79.142 to 78.939 tokens/s (-0.26%).
- [x] Enforce the 97% floor per matched point. Target-only changes range from -0.25% to +6.46%; the improvement is the Q4V4 96K case, 17.536 to 18.669 tokens/s. This is a single matched observation, not a universal acceleration claim.

Evidence: [weighted throughput guards](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-weighted-guards-20261219.json) and [paired rates](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-weighted-guards-20261219.csv). These text requests load the projector but do not qualify image execution. They compare the old and new implementations with the same configured capacity; they do not repeat the entire historical configured-one-versus-four sweep.

The unchanged Q3_K_M/Q8V8 MTP3 baseline at the same 1016 MiB arena selects one request, not the requested simultaneous pair. That profile is unqualified for two-way performance and is not counted as a regression or successful parallel sample. Broader mode/cohort checks use the distinct previously qualified Q3_K_S configuration; exact arena and image qualification remain separate.

##### G7.4b - Separate attention kernels from complete reader cost

- [x] Collect unscored C1/C2/C4 native/page operator traces on the actual SM120a backend, with all three formats, 65,537 active rows and both conversion policies. Use per-operation NVTX/CUPTI correlations to retain kernel plus ordered-fixup durations separately from CPU validation and transfers.
- [x] Measure the complete ready-KV reader call for two/three/four queries using the existing 45-case fixture and a native-extension ablation. Record all 270 calls per path, including cold calls and fallback continuations; require exact native output throughout.
- [x] Keep observer cost controlled: disable per-wave callbacks for the complete-reader measurement and use the same outer callback/device synchronization on both paths. Preserve the earlier per-wave-instrumented diagnostics separately.
- [x] Keep component diagnostics separate from scored model guards. Q4V4 has a clear attention-component improvement in these samples; individual other-format cases can be slower than ideal packed native input. No component ratio is presented as a model speedup or a physical older-GPU result.

Evidence: [component-cost receipt](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-component-cost-20261219.json). Complete-reader mean latency in the ready fixture decreases by roughly 28-36% across the nine format/query buckets. The artificial device synchronization changes overlap, so these are diagnostic per-call latencies rather than normal server throughput.

Synthetic ready-KV attention timings exclude model weights, prefill, H2D transfers and gather copies. Their component speedups cannot be reported as full-model decode gains or performance on physical older GPUs.

##### G7.4c - Match weighted format/cohort behavior and protect Qwen

- [x] Match target-only and MTP3 on all three KV pairs using the previously qualified Q3_K_S configuration, projector loaded, four configured slots, checkpoint limit 8 and 512 outputs per request. Require actual selected counts 1/2/3/4, sparse IDs, asymmetric histories and cached-prefix reuse.
- [x] Compare all 43,008 candidate output IDs, sampler settings and integer work with the frozen production application. Keep this greedy, unscored qualification separate from Q3_K_M production-weight throughput guards.
- [x] Pass Qwen IQ4_XS/Q8V4 two-8K performance guards for target-only, MTP3, DFlash7 and DFlash7/K4V. All 4,096 IDs, settings and integer work match; changes range from -0.22% to +0.07%, within the 97% floor. Preserve the earlier all-format D256 operator and instruction-identity controls; these four model timings do not qualify every Qwen format/mode combination.

Evidence: [model/cohort and Qwen guards](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-model-cohorts-qwen-20261219.json). The control application already contains the qualified SM120a Q8V4 paths; it is not stock native attention for every case. Larger native tiles retain their specialization or fallback. Actual portable small-tile adoption is checked independently by the operator/reader fixtures. Real images, arena fitting and late-arrival/cancellation remain separate checks.

##### G7.4d - Qualify bounded runtime memory admission

- [x] Fit the Q3_K_M/projector-loaded configuration at a 256K context budget, four configured slots and checkpoint limit 8. Complete one-selected target-only fits for all three formats and a two-selected Q8V4 MTP3 fit; require real requested selections and CUDA graph execution.
- [x] Reject the next 1 MiB at each measured physical boundary and validate the launch arena after subtracting the existing 16 MiB graph reserve exactly once. No additional reserve is introduced.
- [x] Preserve the Q8V8 MTP3 two-selection capacity limit: its requested fitter profile has a 1295 MiB mandatory lower bound above the measured physical upper bound of 1023 MiB. The unchanged-parent 1016 MiB two-8K sample also lacked joint decode. Neither is counted as a parallel pass; the distinct Q3_K_S all-format cohort matrix remains valid.

Evidence: [arena-fit boundaries and capacity limit](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-arena-fits-20261219.json). Preflight uses bounded text histories and 16 outputs with the requested context budget; it does not certify full 256K histories, every possible two-request workload or maximum image capacity. Separate matched long-history and real-image checks retain their own scopes. These numbers do not change production configuration.

##### G7.4e - Match real image execution in all three KV formats

- [x] Run target-only and MTP3 with Q8V8/Q8V4/Q4V4, the Q3_K_S target/projector, four configured slots, count 8, normal graphs and 512 outputs per request. Match each pair against the frozen production application.
- [x] Exercise one text request, three real image requests, two text requests after vision and reuse of sparse slot 3. All six pairs pass with 21,504 exact output IDs, settings and integer work/draft counts.
- [x] Require actual vision phase receipts, released phase grants and encoder execution. The synthetic 128x128 source is encoded at 768x768 with 256 image tokens per request. Keep the single-geometry, finite-cohort and unscored limitations explicit.

Evidence: [all-format vision/cohort qualification](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-vision-formats-20261219.json). This closes real image execution for the recorded profile, not maximum image capacity or arbitrary image shape/fault qualification.

##### G7.4f - Match sparse arrivals, cancellation and slot recovery

- [x] Run target-only and MTP3 Q8V4 against the same frozen production application, count 8, four configured slots and sparse logical slots 0/2/3 or 0/3. Check late prefill admission and decode arrivals that must wait for the next phase.
- [x] Cancel during prefill and after at least 32 decode outputs. Require finite completed-request probabilities, exact sibling outputs/settings, matching cancelled prefixes and exact 16-token reuse of the cancelled slot.
- [x] Pass all eight pairs with 9,344 compared output IDs. Match every reported integer work count for uncancelled cases; keep timing-dependent cancellation work unscored.

Evidence: [arrival/cancellation/recovery qualification](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-lifecycle-20261219.json). This is the representative Q8V4 model lifecycle sentinel. All-format sparse/cached/cohort, image and operator checks retain their separate scope; arbitrary fault injection and maximum-context native allocations are not claimed.

##### G7.4g - Complete the Qwen format/mode throughput guards

- [x] Extend the accepted Q8V4 measurements to Q8V8 and Q4V4 without repeating successful timings. Run target-only, MTP3, DFlash7 and DFlash7/K4V on the same IQ4_XS/projector-loaded configuration, four configured slots and two 8K requests.
- [x] Require 512 outputs each, checkpoint limit 8, temperature 1/seed 1234, identical settings/work and the 97% floor per pair. All 12 pairs pass with 12,288 exact candidate IDs; no warmups, reverse-order runs, successful timing retries or profiler/compiler co-tenants.
- [x] Keep the short-context, common-arena before/after scope explicit. Preserve the existing all-format D256 operator tests and instruction-identity controls independently; no full-context or physical older-GPU speedup is inferred.

Evidence: [Qwen all-format guards](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-qwen-format-guards-20261219.json) and [paired rates](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-qwen-format-guards-20261219.csv).

**Exit:** each retained fast path satisfies its numerical, memory and matched performance gates. Preserve native fallback for resource-limited cases and retain explicit unqualified platform/hardware rows.

#### G7.5 - Document and close the tested portability scope

- [x] Publish the architecture/format/geometry matrix, actual page/fallback behavior, compiler requirements and precise spill claims. Keep portable C8 and additional format combinations outside the recorded scope until separately qualified.
- [x] Provide clean-clone build, numerical-regression and benchmark commands using the existing repository tools. Preserve source/compiler/library hashes, raw failures, intended REDs, successful dispatch receipts and before/after measurements.
- [x] Check completed subphases only after repository implementation and their evidence are reviewable together. Follow the existing title-only subphase commit contract; do not relabel standalone experiments as production implementation.
- [x] Reconcile G7 with the G0-G6 closure without rewriting historical measurements. Keep unavailable physical GPU, platform or full-model checks explicitly deferred; state the scope of any local implementation closure.

Evidence: [local G7 closure and source checks](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-closure-20261219.json). The [reproduction guide](gemma4-portable-page-qualification.md) contains the architecture/format matrix, clean-build tests, independent corrected-native capture and public SWE benchmark commands. All seven changed inference sources match the qualified implementation commit; later commits add tests, measurements and documentation.

G7 is complete at the recorded local scope: actual SM120a operator/model execution, older-target factory/compiler checks and target PTX execution on SM120. Physical older-GPU throughput, Windows/full legacy-backend builds, portable C8 and the Q3_K_M Q8V8 MTP3 two-selection capacity profile remain explicitly unqualified. Bounded fits, single-geometry images and finite model sessions retain their stated limits. Earlier pending-status wording is chronological; this closure does not rewrite historical measurements or convert unavailable checks into passes. The original production container is restored; no new-image deployment is included.

**Exit:** portable C1/C2/C4 support for Q8V8/Q8V4/Q4V4 is reviewable and reproducible at the recorded qualification scope, with no unsupported acceleration or zero-spill claims. Deployment remains a separate explicit action.

## Phase acceptance record

For each subphase, add a row with its implementation commit, independent parent/reference, intended RED failure, GREEN tests/sanitizers, build/resource manifest and scored measurements. Use `not run`, `unsupported` or `deferred with evidence` where appropriate; missing evidence is never a pass.

| Record | Status | Evidence |
| --- | --- | --- |
| Zero-spill experiment | Complete, private SM120a/Q8V4 prototype | `gemma4-zero-spill-20261207.csv` and reuse audit linked above |
| Combined D512-page experiment | Complete, private whole-layer prototype | `gemma4-page-combined-20261208.csv/.json` linked above |
| G0 production references/tests | Complete | Reference/operator/workspace/profile manifests |
| G1 production span kernel | Complete on qualified SM120a | G1.1-G1.3 and seven-target fallback factory compilation |
| G2 production D512 pages | Complete on qualified SM120a/Q8V4 | Factory/reader/device/build-gate/performance/operator manifests |
| G3 SWA qualification/decision | Complete at recorded scope | Native geometry, resident/shared reads, complete-cost and asymmetric controls |
| G4 reader/lifecycle qualification | G4.0/G4.1a-b/G4.2a/G4.3a-e complete at recorded scopes | Committed/capacity tests,long-history decision,many-source units,cached replay,final-host vision and sparse admission/cancellation; final count-8 lifecycle sentinels pass; larger-context limits remain explicit |
| G5 performance/regression gates | Complete at recorded component scope | Cold-feedback and immutable-read reuse pass target136K/MTP128K controls; both 192-point component parity grids pass with actual runtime identities |
| G6 product qualification | Finalized at qualified local scope | Compiler stubs,format operators,cohort planner,Q8V4 measurements and figures; local final-source release gates pass; unavailable platform/hardware qualification is deferred |
| G7 portable C1/C2/C4 pages | Complete at the recorded local scope | All three formats; corrected shared-output retirement, typed factories, readiness/admission, exact operator/reader/model tests, resources, fits and matched throughput guards; [closure](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-closure-20261219.json) preserves platform/hardware and capacity limits |
| G8 Blackwell C8 format extension | Complete at the recorded local scope | All three formats; zero-spill C8 span/page variants, 216 exact operator and 90 reader profiles, 28 matched throughput pairs, four real-image pairs and original production restoration; [closure](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-closure-20261220.json) preserves compiler, hardware and capacity limits |

The production G1/G2/G4.0 receipts supersede the private prototype at their stated scope. Later G3-G6 receipts close the local implementation, parity and release gates. Deferred hardware/platform qualification and measurement limits remain explicit below.

#### G6.4c - Finish checkpoint boundary and public lifecycle controls

- [x] Extend the frozen native-reference batch matrix to short/tail-boundary prompts, limits 0/1/2/8/32, image-chunk rejection and cached retry after rewind.
- [x] Expose the selected count in the public Gemma lifecycle harness. Preserve its count-4/startup defaults and make no-warmup explicit in both controls.
- [x] Require actual forwarding assertion REDs, all 49 Python harness tests and 19 Release plus 19 ASAN/UBSAN suites.

Evidence: [final boundary tests](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-release-boundary-tests-20261215.json). The 24 C++ tests pass 44,831 assertions. This test/tool change leaves inference code and frozen CUDA/native libraries unchanged. Final weight-loaded persistence and image/cohort sentinels remain separate.

#### G6.4d - Audit recorded performance and publish all slot-count views

- [x] Check both 192-point single-active grids directly from their committed CSVs. Every exact-ID/count comparison passes the 97% floor.
- [x] Check all 132 historical chart comparisons, including 68 parallel points, and all 16 new atomic four-slot comparisons. Every directly measured aggregate-context floor passes.
- [x] Publish aggregate-context and per-request-context views for target-only and MTP3, with matching cohort serial means, aligned acceptance and raw CSV. Preserve runtime, arena, protocol and checkpoint-count provenance.
- [x] Retain profiler-isolation limits and keep the count-8 resource qualification separate. Do not repeat or relabel accepted timing samples.

Evidence: [pointwise performance audit](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-release-performance-audit-20261215.json). The historical and atomic four-slot episodes remain distinct. This closes the recorded performance/plot audit, not a claim of new full-grid timings on the checkpoint-publication source.

#### G6.4e - Qualify final-source count-8 persistence and vision

- [x] Use the public Gemma lifecycle harness with explicit count 8 and no warmup. Match native target-only/MTP3 fresh/cached, save/erase/restore, cancellation recovery and process-restart cases.
- [x] Compare original and retained attention under the same final host through actual image encoding and selected cohorts 1 -> 3 -> 2 -> 1. Preserve exact output IDs, settings and all reported integer work.
- [x] Preserve the SIGTERM-interrupted attempt and completed observations. Reconstruct all three saved native vision cases exactly before completing the missing case; do not score reconstruction as throughput.
- [x] Pass clean-checkout typing, 123 related Python tests, editorconfig and all 155 model mappings.

Evidence: [final persistence/vision](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-release-persistence-vision-20261215.json) and [source checks](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-release-source-checks-20261215.json). All 8,448 candidate IDs match. The one-slot 16K persistence and four-slot one-image-geometry vision scopes are explicit; source/native/CUDA identities are unchanged. Final sparse admission/cancellation remains separate.

#### G6.4f - Qualify final-source sparse admission and cancellation

- [x] Compare original and retained attention on the final host with count 8 under target-only/MTP3, sparse slots 0/2/3 and 0/3, late prefill admission and queued decode admission.
- [x] Cancel during prefill and after at least 32 real decode outputs. Require finite probabilities, exact completed sibling IDs, matching cancelled prefixes and exact 16-token retries.
- [x] Match all integer work for uncancelled profiles; record cancellation workload differences without scoring throughput. Preserve every run and restore original production.

Evidence: [final admission/cancellation](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-release-admission-cancellation-20261215.json). All 16 native/retained runs pass, with 9,344 compared candidate IDs. This closes the selected final-host lifecycle sentinel; full vocabulary/fault/maximum-context profiles retain their explicit scope limits.

#### G6.4g - Reconcile evidence and close the qualified release scope

- [x] Reconcile all 36 remaining historical parent requirements with later receipts. Preserve original failures, rejected candidates, source identities and timing-isolation caveats.
- [x] Pass final-source native-reference boundaries, Release/ASAN/UBSAN, public persistence/restart, real vision, sparse admission/cancellation and clean-source checks.
- [x] Audit every directly comparable recorded performance point and publish clean-clone measurement and archived-plot commands. No accepted timing is repeated or relabeled.
- [x] Preserve server defaults and qualify explicit count 8. Leave global byte-budget design deferred by the user's configuration choice.
- [x] Record unavailable qualification separately and restore original production. No push, merge or deployment is part of this closure.

Evidence: [release closure](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-release-closure-20261215.json). Earlier paragraphs and receipts are chronological; this final audit supersedes their historical open-status wording without rewriting their measurements.

## Deferred qualification beyond the tested release profile

- [ ] **Windows and complete legacy-backend build jobs:** no Windows CUDA runner was available for this local branch. The changed factories compile on SM60/70/75/80/89/90/120, including pinned CUDA 12.6 Pascal/Volta checks; targeted translation-unit results are not full backend or hosted Windows results. Run the complete platform jobs before advertising those builds as qualified.
- [ ] **Physical GPUs other than the RTX 5070 Ti:** no additional hardware was available. The register-redistribution/SWA specialization remains gated to the tested compiler/ISA. G7 enables portable C1/C2/C4 pages on the listed compiled targets with separate factory, resource and target-PTX evidence; this is not physical older-GPU performance qualification. Larger unsupported tiles retain native execution. Do not infer zero general-layout spills or a speedup on other cards.
- [ ] **Strict full-native/model profiles beyond the 16 GB card:** native full-context allocations and long many-source fault/race profiles that exceed capacity remain unqualified. Independent bounded-state/operator tests, targeted sanitizers and finite real-model controls retain their stated scopes. Larger hardware is required to extend these measurements.

Measurement limits also remain explicit: historical profiler isolation is uncertain; count-32 throughput curves are not new count-8 or final-4fc full-grid timings; one vision geometry and finite sessions do not prove every image/workload or process-wide RAM bound. These are limits of the release claims, not tests silently marked passed. Production rollout remains a separate explicit action.
