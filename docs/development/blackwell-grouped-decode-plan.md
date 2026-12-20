# Blackwell grouped decode kernel plan

Status (2026-12-08): the Qwen direct-page path and its continuation, resident-preservation and single-active-slot safeguards are retained on V3 (`defeec14a`). See [measured results and qualification limits](blackwell-grouped-decode-progress.md). The original P0-P8 sequence below remains the historical design and broader qualification framework. The [Gemma4 extension plan](gemma4-grouped-decode-plan.md) adds the measured zero-spill prototype, audits which Qwen strategies transfer, and defines the remaining D512/GQA2 page-attention work. The Gemma prototype remains isolated and undeployed.

The query-aware masked-tile experiment remains parked in stash `71b75f49cc6d105e5d7254dcbbb5e192de9fa936`; its 11 implementation/test files and development note are not the basis of the retained implementation. Benchmark evidence and unrelated untracked files are retained.

The first deployment target is the RTX 5070 Ti, CUDA compute capability 12.0 (SM120). This plan does not equate GeForce Blackwell with data-center SM100, and it does not require a new quantization format, a new draft model, or a larger VRAM allocation.

## 1. Decision and intended result

Design larger **decode stages operating on every selected slot**, rather than one giant thread block or a separate full decoder per slot.

The primary streaming-attention design is:

1. Prepare the historical KV needed by one attention layer, across all selected requests, in the existing resident/ring allocation.
2. Keep the original native KV coordinates, masks, query order and reduction partitioning.
3. Read those KV rows directly through a device page map inside attention, eliminating the intermediate global-memory gather where the new path is eligible.
4. Submit one attention compute grid for the entire layer and cohort. Keep native finalization as a separate launch initially; fuse it only after an exactness gate passes.
5. Prefetch the following attention layer while subsequent computation runs, subject to the actual ring capacity and retirement events.

A second workstream fuses dense stages across the selected query columns: first batched gate/up/GLU, then compatible Q/K/V projections and activation preparation. Profiling determines which workstream is implemented first.

These are three different deliverables:

| Level | Meaning | Intended position |
| --- | --- | --- |
| One grouped stage launch | One compute kernel handles the selected slots for an attention layer or fused dense stage | Initial implementation |
| One host submission per forward step | A CUDA graph launches a forward/verification step containing several kernels and transfers | Later, if host submission is material |
| One actual kernel per whole-model forward step | A persistent device executor runs all model layers before returning logits | Separate research gate |

One whole-model forward step has known input tokens. Generating an entire autoregressive request in one launch is a further problem involving sampling, grammar, cancellation and speculative acceptance; it is outside the initial design.

## 2. Evidence and what must be remeasured

The parked late-mask experiment improved the fixed-arena 96K combined-history samples, but regressed the asymmetric 128K workload:

| Three-request history | Native tok/s | Parked experiment tok/s | Change |
| --- | ---: | ---: | ---: |
| 32K + 32K + 64K | 78.57 | 73.99 | -5.82% |
| Balanced 128K total | 49.93 | 53.23 | +6.62% |

Both are single matched pairs using Qwen IQ4_XS, DFlash7, Q8V4, compact rollback, a 2314 MiB arena and 512 outputs per request. Output tokens and draft proposal/acceptance counts matched within each pair. Across the two workloads, acceptance differed substantially, so their absolute speeds are not a pure test of asymmetry. The regression's device-level cause has not been established.

The failed approach still preloaded K for tiles whose arithmetic was later skipped. It also increased register use in checked kernels. Long masked runs, unequal block durations, memory traffic and reduced copy/compute overlap are hypotheses to profile, not established explanations. This plan does not restore that change as its foundation.

A separate historical compact-rollback Nsight profile attributed 74.1% of cumulative GPU kernel work to quantized matrix multiplication; capture plus replay was about 1.1% of observed decode wall time. That is useful prioritization evidence, but it is a different workload, and summed kernel time is not exclusive critical-path time. See [the existing qualification record](compact-recurrent-rollback.md).

P0 must measure the current short-context and long-context cases before assigning a speedup target to any specific fusion.

The profile must distinguish:

- Host CUDA submissions, CUDA graph submissions, and actual kernel executions. They are different counts.
- Per-layer activation packing, GEMM, gather, attention, fixup, normalization/RoPE, recurrent and sampling work.
- Live KV bytes versus the native KV extent, including interleaving and holes; contiguous-span coverage; H2D call sizes; readiness waits; and global gather read/write traffic.
- Attention CTA count and duration distribution relative to the 70 SMs, including low-occupancy waves and long finishing blocks.
- DRAM/L2 behavior, copy/compute overlap, logits/feature D2H traffic, and CPU gaps in the critical path.
- Duplicate activation encoding across compatible consumers and the fusions that actually fire for each query width.
- GPU clocks/power/temperature and exact runtime/model/workload identities.

Use Nsight Systems for the real asynchronous timeline. Use replay-based kernel profiling only on resettable, fixed-input fixtures; replaying an in-place recurrent or ring protocol without restoring its state can invalidate the experiment. Profiled rates do not replace uninstrumented measurements.

If only a fraction `f` of non-overlapped critical-path time can be removed by a launch-only change, its ideal speedup is bounded by `1/(1-f)`. Do not substitute a percentage of summed kernel time for `f`.

## 3. What the code already does

The current implementation is not generally launching an entire target forward pass once per slot:

- `llama_context::decode` builds a combined batch, with grouped execution binding its selected sources.
- Ordinary matrix multiplication consumes the combined activation columns. Selected slots already share matrix weights through batching.
- `llama_kv_stream_group_reader::attention_impl` passes the whole query operation to `resume_spans`. Each ready wave processes the cohort; the repeated launches are primarily across KV waves, not a simple loop of independent per-slot attention calls.
- Encoded span validation currently accepts at most three spans. Fragmented native layouts can instead use a gather staging allocation capped at 64 pages / 16 MiB. Gathering several pages reduces launches but still materializes another KV copy and resumes attention in waves.
- Ordinary subgraphs already use native CUDA fusion/capture. Managed streaming nodes explicitly execute outside capture.
- Existing RMSNorm/RoPE and gate/up fusions must be reused where applicable. Ordinary dense gate/up vector-fusion admission currently restricts `MUL_MAT` output columns to one. Multi-column MMQ is a distinct extension, not a flag change.
- The Blackwell MMQ configuration currently has native FP4 cases and falls back to the Ampere configuration for other weight types. IQ4_XS is not NVFP4.

Relevant code boundaries:

| Area | Existing entry points |
| --- | --- |
| Cohort and native row mapping | `src/llama-context.cpp`: `group_execution_resources::attention`, `decode` |
| Resident/ring acquisition and gather waves | `src/llama-kv-stream-resident.cpp`: `attention_impl` |
| Span limit and strides | `ggml/src/ggml-cuda/kv-stream-span.h` |
| Native MMA planning, partition IDs and finalization | `ggml/src/ggml-cuda/fattn.cu`, `fattn-mma-f16.cuh`, `fattn-mma-resume.h` |
| Encoding/load policies and other native families | `fattn-mma-span.cuh`, `kv-stream-instance.cu.in`, `kv-stream-mma-runtime.cuh`, `fattn-vec.cuh`, `fattn-tile.cuh` |
| Activation packing and quantized GEMM | `ggml/src/ggml-cuda/mmq.cu`, `mmq.cuh`, `mmvq.cu` |
| Fusion admission and capture boundaries | `ggml/src/ggml-cuda/ggml-cuda.cu` |
| Admission and workspace ownership | `src/llama-context-memory.*`, `src/llama-memory-workspace.*`, backend operator workspace providers |

## 4. SM120 resource and instruction contract

Context-free driver queries on the current machine recorded:

| Property | RTX 5070 Ti result |
| --- | ---: |
| SMs | 70 |
| Compute capability | 12.0 |
| Registers per SM | 65,536 32-bit registers |
| Maximum resident threads / warps per SM | 1,536 / 48 |
| Maximum resident blocks per SM | 24 |
| Shared memory per SM | 102,400 bytes (100 KiB) |
| Maximum opt-in shared memory per block | 101,376 bytes (99 KiB) |
| Maximum threads per block | 1,024 |
| Asynchronous copy engines | 2 |
| Cooperative launch / cluster launch | Supported |
| Native host atomics | Not supported on this host/device link |
| 64-bit stream memory operations | Supported |

Use live device and function attributes during admission. The copy-engine count does not establish two independent H2D channels or guarantee overlap. The [CUDA capability tables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) document SM120's limits and architecture-specific compilation rules.

Use the installed NVCC 13.0.88 / `sm_120a` build contract initially. Standard warp MMA and the existing quantization helpers are the arithmetic baseline. TMA is an optional VRAM-to-shared-memory loading mechanism; it does not fetch host KV over PCIe. Its alignment, stride and proxy-fence requirements must be validated before dispatch. [CUDA asynchronous-copy documentation](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html).

Do not assume SM100's `tcgen05`/TMEM pipeline is available on the 5070 Ti. NVIDIA documents a separate SM120 path, and provides a separate SM120 grouped-GEMM example. Those examples are architecture references, not permission to reinterpret GGML quantized data as native FP4. [NVIDIA pipeline distinction](https://docs.nvidia.com/cuda/cublasdx/performance_guide_api_blackwell.html), [SM120 grouped GEMM example](https://github.com/NVIDIA/cutlass/blob/main/examples/79_blackwell_geforce_gemm/79d_blackwell_geforce_nvfp4_grouped_gemm.cu).

### A larger launch is not a larger block

A representative native Qwen head-256, 64-column MMA configuration uses 128 threads and approximately 33 KiB of dynamic shared memory before auxiliary storage. The retained Q8V4 resumed-span resource record uses 238 registers per thread. These are configuration-specific examples, not universal resource figures.

Two such independent groups would require roughly 61K registers before allocation granularity and about 66 KiB of shared storage. That can fit one block per SM, but does not automatically improve on two existing single-group blocks. Three or four full groups exceed the register budget. Head-512 native configurations can consume most of the block's shared-memory allowance on their own.

Start with one native work group per CTA and a grid covering all slots. Test two groups per CTA only where function attributes show a benefit. There is no fixed four-slots-in-one-block design. A packing width of two must never become a maximum selected-slot count.

## 5. Primary kernel: page-addressed, whole-layer attention

### 5.1 Separate native coordinates from physical storage

Introduce an internal page-addressed KV load policy for the existing attention arithmetic. It resolves a native global KV row to encoded storage in the resident pool, ring, or a pending GPU producer region.

```text
Native attention columns:  A0 A1 B0 B1 A2 B2 ...
                           |  |  |  |  |  |
Immutable row references: page/row or explicit encoded-zero entry
                           |  |  |  |  |  |
Physical VRAM:            resident pages + ring pages + produced tail rows

One attention grid consumes the original Q rows and original masks.
Physical page placement changes; the native attention coordinate system does not.
```

Do not compact each request into a new contiguous attention matrix. [The restoration work](kv-state-numerical-restore.md) already demonstrates why changing global KV row positions changes floating-point reduction order.

The bounded metadata and its capacity contract are specified in section 5.4. No unchecked packing of arbitrary source IDs or offsets into fixed-width references is allowed.

### 5.2 Prefetch all history needed by the current layer

Prefetch the union of missing canonical KV pages in physically coalesced ranges. That union is independent of which slot supplied each range. Resident pages are reused rather than copied again.

Whole-model KV can exceed VRAM even when one layer fits. The proposal buffers layers, not the entire model's history at once; section 5.4 gives the concrete Qwen sizing example.

Compare two legal schedules at the same total arena size:

```text
One layer buffer:
  copy:     history L ------------------ history next-L --------
  compute:  QKV L -> wait -> FA L -> retire -> Wo/FFN/RNN -> ...
                                         ^ copy next-L overlaps this work

Two layer buffers, only when capacity admits them:
  copy:     history L -> history next-L ------------------------
  compute:  QKV L -> FA L -------------> following computation
                       ^ buffers remain distinct until retirement
```

For two buffers, calculate the current and next layer's real encoded requirements. Gemma's layer geometries/windows need not be identical. Do not simply double a nominal token count or override the existing adaptive growth policy.

Initially enable this mode only when the existing quoted pool can pin the complete current layer and honor existing lookahead. Later compare explicit ring repartitioning within the same arena. More ring space reduces resident KV; the net end-to-end result, not the attention microbenchmark alone, decides whether it is beneficial. Preserve the current serial policy when only one request is selected.

### 5.3 Handle new K/V without a host round trip

Historical KV can be prefetched while projections run. The verification block's new K/V does not exist until its layer's producer finishes.

Reuse the writer/publication protocol. Either reference its encoded GPU output directly for new native rows, or patch an existing ring tail page after its historical copy completes. Do not wait for D2H publication merely to copy the same new rows back to the GPU. A partially filled page must not be marked fully ready before both its history and new rows are valid.

The attention dependency is the conjunction of historical-copy readiness, Q readiness and produced-tail readiness for every referenced region. Host canonical histories and transaction commit/abort behavior remain authoritative and unchanged.

Prefetch destinations must be disjoint from still-live draft, recurrent and producer regions. Sharing a phase arena does not permit writing the next role's KV merely because a copy engine is idle. Ring payload may retire after the attention compute grid's final read; partial-output/finalization scratch can have a later retirement point. Record these separately instead of releasing either at host enqueue return.

### 5.4 Descriptor and capacity sketch

An immutable launch descriptor references:

- The existing Q/output tensors and native attention plan.
- A native-row map containing physical page/row references, hole tags, and pending-producer overrides.
- A current-layer page table with encoded K/V bases, token/head strides, readable extents and lease/content generations.
- The exact existing dense mask or compact bounds, plus layer-specific causal/window parameters.

Use a compact row reference only when its indices provably fit; otherwise quote a wider representation. Do not use a global slot bitmask that creates a hidden 32- or 64-slot limit. Cache identities and sequence IDs are not interchangeable with dense descriptor indices.

At 262144 native rows, a four-byte row map is 1 MiB. A 64-byte descriptor per 256-token page is about 64 KiB for 262144 live tokens, before partial pages and lookahead. These are sizing examples; checked actual counts determine the quote. Reuse immutable mapping metadata across layers/steps where its generation permits, updating append cells rather than rebuilding a full map for every layer.

Sliding-window and target/draft roles can have different native coordinate maps. Share a map only after proving identity, and quote separate current/lookahead metadata when needed. Do not allocate a full-context mapping copy for every model layer by default.

For the current Qwen full-attention geometry, head size 256 with four KV heads and Q8_0/Q4_0 uses 1664 encoded bytes per token per layer. A complete 128K-token layer is therefore 208 MiB; a 256K-token layer is 416 MiB. Sixteen such layers would require 3328/6656 MiB in total, but two complete layer buffers require at most 416/832 MiB before subtracting already-resident history. This is why one whole-layer launch can be feasible even when the model's entire KV cache cannot reside in VRAM.

Check capacity against the actual pool/slice layout and all live producers, not just a sum of free bytes. The example does not include graph, draft, recurrent or other arena consumers and is not a blanket admission claim. For Gemma, obtain each layer's head geometry and window from the actual model.

### 5.5 Compute once, without global gather materialization

The first kernel keeps the existing native query tiling, K tile boundaries, precision, Stream-K partitions and arithmetic. Replace the KV address resolver, not the softmax algorithm.

If a ready whole layer can already be represented by the existing valid three-span interface, use that kernel first. The page-addressed variant is for layouts where that representation would otherwise force staging or repeated waves; do not pay an indirect lookup unnecessarily.

- Resolve encoded row addresses and stage them directly into shared memory with the existing dequantization and stock-conversion rules.
- Use the baseline encoded-zero semantics for native holes and padding.
- Coalesce contiguous page/range cases; retain a bounded indirect-load path for interleaved layouts.
- Keep K and V strides independent and retain original head coordinates.
- Do not reintroduce the late-mask optimization. First measure removal of staging traffic, wave launches and intermediate checkpoints with the native arithmetic intact.

One full-range attention invocation should not save and reload intermediate wave checkpoints. The first version can use the established full-range/resume contract with no partial boundaries, then remove unused checkpoint storage only after the no-access property is tested.

Expected savings are intermediate gather reads/writes, repeated wave launches and wave checkpoint traffic. Costs are address translation, longer page pinning and possible loss of within-layer copy/compute overlap. Historical H2D byte volume is not reduced merely by changing the loader. Measure every term rather than predicting an end-to-end gain from launch count.

Initially retain the separate native ordered finalizer. Report this honestly as **one attention compute launch plus finalization**, not one kernel for the whole layer's projections and FFN.

### 5.6 Capacity and deadline fallback

Retain native wave execution when the page set cannot remain pinned, the layout/parameters are unsupported, or the whole-layer schedule is not profitable.

Do not reduce the selected cohort solely to make the accelerated path fit when the native path can serve it. Keep scheduler/context admission semantics and prefer a valid native fallback. A reduced cohort is never scored as the originally requested parallelism.

The prototype quotes both the native fallback storage and new metadata. It must not discover that it needs the old gather workspace after that workspace has been omitted. Removing the old staging envelope is a later phase-plan optimization requiring a safe rebind before fallback.

Prefetch in bounded coalesced chunks with explicit completion events. A fallback wave may use only chunks whose copies have completed; never infer that the front of an unfinished DMA is readable. Do not use an early CPU event query as a GPU deadline predictor: the CPU may be far ahead of queued projections. Measure GPU readiness gaps and adapt the next step's path choice at a legal boundary.

## 6. Optional grouped attention execution improvements

After whole-layer address resolution passes, evaluate whether owner-aware work routing still has useful headroom.

The unit of work is a native query/head tile and native K partition, not a slot with an arbitrarily large serial loop. Keep global row positions and partition IDs even if work is reordered among physical CTAs. Omitted masked regions must preserve native empty-state initialization, checkpoint continuation and ordered finalization semantics.

Visibility must come from the actual mask and sequence membership. Shared-prefix KV can be visible to more than one sequence; `columns.source` alone is not a universal visibility predicate. Causal tails, sliding windows, sinks and finite biases must retain their native semantics. Unknown mask forms select a conservative load path or the native fallback.

Any pruning must occur **before K/V preload**, rather than loading K and deciding later to discard its arithmetic. Test actual data loads and retirement, not just a counter incremented at a skipped compute branch.

For imbalance:

- Prioritize expensive ready native partitions and retain many independent jobs across the whole grid.
- Start with ordinary CUDA block scheduling; add a software queue or Cluster Launch Control only if measured tail behavior justifies it.
- Do not claim that work stealing accelerates an already-running indivisible partition or creates more PCIe bandwidth.
- Keep native partial output IDs independent of physical block scheduling. Never atomically accumulate floating-point results into the final attention output in arrival order.

If two native groups share a CTA, every scratch array, feature buffer, native thread coordinate and barrier must become group-local. Reusing helpers with raw `threadIdx.y`, `blockDim.y` or static shared storage can silently alias groups. Unequal groups cannot return while another group still expects a CTA-wide barrier. This is a separate refactor and numerical gate, not an initial implementation shortcut.

A useful two-group experiment is deliberate K/V-panel sharing: pair native query jobs with the same KV head and exactly matching native K intervals, stage one K/V panel, and update two independent query/softmax states. Unlike a pair of unrelated slot loops, this can remove redundant global KV loads. Each group retains its original warp roles, query coordinates and partial IDs. A shared panel needs a common lifetime/barrier protocol; unrelated jobs instead need disjoint panels and group-local synchronization. Do not pair incompatible nonuniform Stream-K ranges. Head-512 configurations and resource-heavy formats may remain single-group CTAs.

An eventual one-kernel resident finalizer may use last-arrival counters and fixed-order reduction tasks after all native partials are published. It must prove release/acquire visibility, exactly one finalizer, correct empty partitions, bounded queues and no dependence on unscheduled CTAs. Keep the separate finalizer if this proof or the performance result is unsatisfactory.

## 7. Dense-stage fusion across selected slots

### 7.1 Batched gate/up/GLU

This is the first dense-fusion candidate because the existing ordinary vector-fusion admission is restricted to one output column.

1. Preserve the current combined activation column order and MMVQ/MMQ route.
2. Extend the vector fusion only where the original batch already selects MMVQ. Verify the actual kernel's batch indexing; removing the host restriction alone is insufficient.
3. For wider speculative batches, implement a grouped MMQ main kernel for gate and up, sharing one compatible activation encoding.
4. Preserve both projections' native K partitioning and accumulation order. If they require partial reductions, start with one grouped compute launch and a separate native-order finalization/GLU launch.
5. Apply the correct GLU variant, biases, scales, clipping and intermediate rounding. Qwen and Gemma need not use the same activation.

Grouped GEMMs need per-matrix virtual grid/partition identities. Using the larger physical launch's `gridDim` to repartition each projection would change its native reduction. Partial-reduction buffers may also live concurrently where sequential native calls reused one scratch slice: quote that sum, or prove a safe alias, rather than assuming the old maximum-per-operation quote is enough.

Do not switch from MMQ to MMVQ, disable Stream-K, or change precision merely to enable fusion. Those are separate numerical and performance experiments.

Paired accumulators can raise registers and spills. Tune small, bounded physical tiles against actual SM120 resources; a larger output tile is not automatically better. Never duplicate a full model's weights in a new layout to make this kernel convenient.

### 7.2 Compatible grouped Q/K/V projections

The projections already batch slots; the new saving is sharing activation preparation and grouping compatible operators.

- Reuse an activation encoding only when precision, consumer packing, weight-type requirements, padding, shapes and strides agree. Pointer equality alone is insufficient.
- Initially group compatible formats; mixed formats retain native paths or a separately qualified uniform-per-CTA dispatcher.
- Use original output tensors and independent native partial-reduction identities for Q, K and V.
- Reuse existing norm/RoPE fusion where legal. Consider a finalizer that combines native-order projection reduction with head normalization/RoPE only after explicit rounding tests.
- Do not cross a managed `SET_ROWS`/publication boundary until the composite handler preserves its writer callbacks, mirror commit and error rollback.

The activation encoding lives only through its fused group. Prefer one internal fused operation over a new global cache of raw pool pointers. Any reuse key needs producer identity, content/arena generation and execution role, not just an address that may be recycled.

### 7.3 Blackwell-specific loading

For current non-FP4 GGUF weights, retain their native Q8 activation and weight-decoding semantics. Q8V4 KV, IQ4_XS weights and NVFP4 are different formats.

Try existing asynchronous loads first. Test TMA only for layouts whose real addresses, pitches, box sizes and shared-memory layout satisfy its requirements. Packed quantization headers can make a tensor unsuitable for a convenient tensor map. Fall back to the existing loader rather than adding a second padded weight copy. Construct and validate maps before the fitted allocation is finalized; do not initialize new CUDA resources on the first production request.

Do not add CUTLASS or cuBLASDx as a mandatory runtime dependency for the first implementation. Use their SM120 examples to inform experiments, then retain the repository's kernel/ownership conventions.

## 8. True persistent kernels and graph submission

### 8.1 Prefer whole-layer readiness before a persistent streaming consumer

A full model's KV may exceed VRAM while one layer's KV still fits. The page-addressed whole-layer kernel therefore avoids a host/device polling protocol in many important cases.

If a layer cannot fit or host submission remains critical, a persistent consumer across ring chunks is a later experiment. It requires:

- GPU-visible ready and consumed sequence numbers per ring region, with generation protection against reuse/ABA.
- Exactly defined publication after H2D completion and retirement after the last reader.
- A producer that can make progress while consumers wait; reserving all SMs for a spinning kernel is unacceptable.
- Native partial-state ownership across chunks, and a quote for every simultaneously live checkpoint.
- Abort/cancellation that releases queued waits and drains both streams before an arena rebind, vision/prefill transition, or backend replacement.

The local device reports no native host atomics. Do not design this around an ordinary CPU store to a shared flag and an assumed GPU observation. Stream memory operations require capability checks and a memory-ordering proof; their ordering is not automatically visible to the CUDA scheduler, and managed-memory pointers are not accepted. The plan must include legal CUDA-visible dependencies or retain wave execution if that cannot be established. [CUDA stream-memory operation contract](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MEMOP.html).

Programmatic dependent launch can improve an existing multi-kernel pipeline, but it does not guarantee concurrent execution and must not be a correctness dependency. Preserve the existing graph/PDL contract unless a new path is independently qualified. [CUDA PDL contract](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html).

### 8.2 One host submission per forward step

If profiling finds material CPU gaps, evaluate a bounded graph containing grouped dense kernels, copy dependencies and attention stages. Current managed nodes deliberately stay outside capture, so this requires explicit stable descriptors, owner lifetimes, graph-update rules and capacity quotes. Wrapping existing callbacks in stream capture is not sufficient.

### 8.3 One actual kernel for the whole forward step

Treat this as a device-executor project, not a final round of operator fusion. It would need embedding, all dense/recurrent/attention stages, deterministic reductions, device-visible dependencies and logits output inside a persistent task DAG.

Host cuBLAS calls cannot simply be made from a running kernel. Fixed CTA resources may be poor for the different operators. Cross-layer dependencies, external KV production and phase-arena liveness must be represented without deadlock. Keep shared-weight computation batched; independent per-slot model interpreters would repeatedly read the same weights and lose the benefit already provided by batching.

Proceed only if the earlier stages leave enough measured critical-path launch/submission cost to justify this work. A single CUDA graph submission may deliver the host-side benefit with substantially less new execution machinery.

## 9. Memory, numerical and dispatch requirements

All new page tables, task lists, counters, graph state and temporary encodings belong to quoted phase-arena/operator leases. No per-request CUDA pool growth, extra unquoted cuBLAS workspace, persistent full-context FP16 conversion, or duplicate recurrent bank is allowed.

A fixed arena can still lose resident KV when scratch/ring requirements grow. Report that change and its H2D consequences. Reclaiming the old gather region is permitted only when its consumers and the native fallback no longer need it during the quoted lifetime.

Numerical gates:

- Use a frozen native backend with identical input Q/K/V bytes, native coordinates, masks, batch boundaries and execution geometry as the operator oracle.
- Preserve conversion/quantization points, query scaling, MMA accumulator types, native partition IDs and reduction order.
- Compare intermediate partial/checkpoint states as well as normalized outputs. Include zero rows, padding, extreme finite values and underflow-sensitive cases.
- Explicitly test non-finite/error behavior; do not silently hide invalid input data through pruning.
- Do not use key compaction, new split-K geometry, unordered floating-point atomics or a relaxed tolerance to make a failed gate pass.
- Distinguish fixed-geometry exactness from differences already produced by native batching or prefill segmentation. Do not promise bitwise equality across different native kernel choices.
- Compare full-model frozen-token logits, native row/cache state and recurrent state, then free-running continuations and speculative decisions.

Dispatch is based on real capabilities, selected workload and phase. Small row count alone is not proof of decode. Preserve prefill/vision paths and the single-selected-slot policy, including when more slots are configured. All unaccelerated combinations retain an explicit native fallback with a valid quote. A new internal callback/vtable layout requires version checks; do not reinterpret an old backend ABI.

Do not hide the asymmetric sentinel with a magic history-length or length-ratio cutoff. Any path decision must have a mechanically meaningful basis, such as capacity, address-layout compatibility, ready-work size or measured copy deadline behavior, and be validated beyond that one cohort. Keep the legacy single-slot kernel variants intact; an independently qualified dense fusion may improve them without changing their attention-prefetch policy.

## 10. TDD implementation stages

Each stage produces a reviewable patch, a failing regression or structural test where applicable, an exactness result, and a measured resource receipt. Do not combine a failing arithmetic change with another optimization to hide it.

| Stage | Deliverable | Tests and exit gate |
| --- | --- | --- |
| P0 | Current-path profile and oracle capture | Record physical slot/query order, KV layout, selected count, actual kernel grid/launch counts, graph submissions, copy waits, native MMQ/FA geometry, register/shared/stack use and critical-path timing. Cover short, streamed and asymmetric cases. Rank attention versus dense fusion from these measurements. |
| P1 | Page-map/descriptor and quote contract | CPU RED cases for overflow, bad indices/strides, stale generations, sparse IDs, empty/no-launch cases, shared-prefix visibility, pending tails, one-byte-short budgets and unchanged output on rejection. Prove no hard two-slot limit. |
| P2 | Resident page-addressed attention | Synthetic native-layout fixtures first. Bitwise native output/partial-state equality across head sizes and KV formats. Instrument one compute launch for all selected slots and zero intermediate global gather writes. Native finalizer may remain separate. |
| P3 | Streamed whole-layer readiness | Delayed-copy, wraparound, pending-writer and retirement tests. Compare one/two-buffer schedules at fixed arena. Prove no early reads or overwrite-before-retirement. Keep native wave fallback. |
| P4 | Batched gate/up/GLU and compatible QKV groups | Extend existing fusion tests with multi-column MMVQ/MMQ, mixed-format rejection, fan-out/evaluation hooks, native partial ordering, biased/scaled GLU and explicit rounding. Reuse compatible activation encoding once per group. |
| P5 | Resource and scheduling tuning | Profile SM120 tiles, one/two-group packing, TMA eligibility and ready-work scheduling. Structural load tests must show that any pruned tile avoids its K/V preload. All performance tests include the known asymmetric regression sentinel. |
| P6 | Product qualification and default dispatch | All supported feature combinations work through the accelerated path or a documented native fallback. Fit the real workload, verify no late allocation/library initialization, then enable only configurations with proven benefit and numerical parity. |
| P7 | Optional in-kernel finalization / persistent streaming | Add only if profiling justifies the complexity. Prove fixed-order reduction, task completion and producer progress; validate abort, graph/PDL behavior and platform capability fallback. |
| P8 | Optional graph or whole-forward executor decision | Evaluate the remaining submission cost and its speedup ceiling. Do not start a whole-model executor merely to obtain a one-launch label. |

Reuse existing tests: `test-kv-stream-vector-spans`, `test-context-memory`, `test-kv-state-layout`, `test-fusion`, `test-backend-ops`, `test-gdn-replay`, recurrent-provider/rollback suites and the existing server harnesses. Add focused cases there before creating another framework. Use CUDA memcheck, racecheck and synccheck for the new load/barrier/task paths. Do not add CI tests based on noisy timing thresholds.

## 11. Qualification and benchmark matrix

Correctness coverage includes:

- Qwen and Gemma, including their full/sliding-window and recurrent differences.
- Target-only, MTP3, DFlash7 and DFlash7+K4V wherever the model/mode pairing is currently supported.
- Public Q8V8, Q8V4 and Q4V4 modes; preserve all other existing backend KV formats through qualified code or native fallback.
- RAM, full VRAM and compact VRAM rollback where applicable.
- One through four selected requests, configured capacity larger than selected count, sparse IDs and transitions such as 1 -> 3 -> 2 -> 1.
- Text, vision-to-text transitions, partial prefill joins, checkpoint/restore, abort, zero acceptance, accepted-prefix variation, early EOS and slot reuse.
- Native interleaved/permuted rows, partial pages, ring wrap, shared prefixes and tail publication.

Operator tests may use small synthetic models/tensors with real head/state dimensions. When a full-model configuration cannot fit this card, qualify capacity rejection and operator behavior separately, and mark the full profile unqualified rather than silently reducing selected count and claiming a full-parallel pass.

The initial performance set is deliberately bounded:

| Purpose | Selected histories |
| --- | --- |
| Single-slot neutrality | 8K, 64K, 128K; selected one in configured-one and configured-many servers |
| Two-slot short/long | 2 x 8K, 2 x 64K, 32K + 96K, 1K + 128K |
| Three-slot previous positive sample | 3 x 32K |
| Mandatory regression sentinel | 32K + 32K + 64K |
| Equal-total control | 43691 + 43691 + 43690 tokens |
| Four-slot and capacity | 4 x 32K, mixed long/short, and the existing valid near-limit cohorts |

Keep the same frozen binaries, models, prompt banks, seed, output limit, context budget and arena for each before/after pair. Use 512 outputs per request and report each completed pair. Do not add blanket warmups or reverse-order runs. Repeat only to investigate an observed failure or unresolved timing variation, with a recorded reason.

Report both the fixed-parallelism common decode interval and completion-tail behavior. Record draft counts/acceptance so a workload change is not presented as a kernel gain. Profile runs and uninstrumented throughput runs remain separate.

Performance acceptance is end-to-end: aim for material multi-slot improvement (a 10% target in the problem cases is an objective, not a prediction), no confirmed single-slot regression, and no confirmed regression on the asymmetric sentinel. A faster attention kernel that loses more resident KV and slows the server fails the gate. Use the measured noise floor, not a convenient tolerance, to decide whether a difference is reproducible.

Run a separate maximum-arena fit after fixed-budget comparisons. Exercise actual selected counts, verification widths, long histories and vision so lazy resource allocation cannot escape fitting. Keep explicit results for accelerated, native-fallback, capacity-rejected and unqualified profiles.

## 12. Build discipline and first implementation choice

Keep a bounded SM120 kernel variant set. Slot count and history lengths are runtime descriptors, not template axes. Avoid a Cartesian product of slot count, speculation mode, KV type and tile shape. Reuse native decoding/conversion primitives and exclude ineligible specializations at compile time.

Linux GPU qualification and Windows SM120 compilation are separate gates. Other architectures retain native dispatch; SM100/SM121 acceleration is not implied by the Blackwell name. Use a fresh or correctly dependency-keyed final build with recorded source/header/object identities before claiming production qualification.

The recommended first implementation is P0/P1 followed by a page-addressed full-range attention prototype and a narrowly scoped multi-column gate/up fusion prototype. Measure each independently. Retain the one that improves the real fixed-arena workload without weakening numerical continuity. The true whole-forward single-kernel executor remains a later decision backed by the remaining critical path.

## 13. Future implementation handoff

This handoff was written before implementation. Research now runs from V3 commit `08be8d03b`; the [progress record](blackwell-grouped-decode-progress.md) distinguishes completed narrow fixtures from the remaining product matrix. The parked masked-tile experiment stays separate. After a rebase or runtime change, refresh P0 against the then-current native implementation rather than resetting or overwriting intervening work.

### Starting state

- Inspect the repository instructions, current branch, working tree and target CUDA toolchain before making changes.
- Start from the retained native branch, using an isolated development build. Do not apply stash `71b75f49cc6d105e5d7254dcbbb5e192de9fa936` as a dependency. It is a comparison experiment with a known regression.
- Preserve the existing production image. GPU qualification uses the established idle/drain, isolated-run and original-image restore procedure; document each pause.
- Freeze baseline and candidate executable/library/model/workload identities together. Never mix a new caller library with an old private backend ABI or a stale experimental object manifest.
- Keep an evidence directory per stage with the patch/base identity, commands, resource quotes, failing/passing receipts and a short `CONTINUE.json` describing the next gate.

### Work checklist and required receipts

- [ ] **P0 - establish the opportunity.** Produce a baseline manifest, a per-operator/launch profile, fixed-input native oracle cases, and a critical-path report. Include 3 x 32K, 32K + 32K + 64K and the equal-total balanced control. Record the first prototype choice and its expected savings/costs in a decision record. Choose from measured bottlenecks, not the kernel-count label.
- [ ] **P1 - freeze the interface.** Write the row/page descriptor and lifetime contract, the checked capacity formula, and the capability/fallback table. Capture RED/GREEN CPU tests for invalid metadata and one-byte-short grants. Include pending GPU tail rows and sparse/shared sequence membership from the beginning.
- [ ] **P2 - prove the resident kernel.** Add native-equivalent fixed-input cases for fragmented layouts that actually require old staging/waves. Record output and partial-state equality, compute/finalizer launch counts, gather traffic and CUDA resource attributes. Start with one narrow configuration, then extend coverage; do not infer the whole matrix from that first pass.
- [ ] **P3 - prove streaming ownership.** Record deterministic delayed-copy, tail-patch, wrap, cancellation and retirement tests, plus the actual ring/staging/metadata grants. Compare one/two-layer buffering separately. Demonstrate a valid fallback without reducing the requested selected count.
- [ ] **P4 - qualify dense fusion independently.** Produce separate receipts for multi-column vector fusion, grouped MMQ and QKV activation reuse. Include incompatible formats, fan-out, native reduction identities and simultaneous scratch requirements. Do not bundle a failing attention change into these measurements.
- [ ] **P5 - tune only proven kernels.** Save register/shared/stack reports and per-case end-to-end timings for each retained tile/loading/scheduling variant. Reject variants that merely move cost into spills, larger KV streaming, CPU metadata construction or a longer finishing block.
- [ ] **P6 - close the product gate.** Produce a row-by-row accelerated/native-fallback/capacity-rejected/unqualified matrix, allocation traces, numerical receipts, server continuation results, a maximum-arena fit and an explicit enable/fallback decision. Recheck the asymmetric sentinel and single-selected-slot controls after the last change.
- [ ] **P7/P8 - make a separate research decision.** Attempt in-kernel finalization, persistent streaming, broader graph capture or a whole-forward executor only when the remaining measured critical path justifies it. Preserve a usable P6 result without requiring those optional stages.

Use stage boundaries for future implementation commits when committing is authorized. Each retained stage should be reproducible from its source/build manifest, and should stand on its own numerical and memory receipts.

### Stop and recovery rules

- A native-bit/state mismatch stops performance qualification until explained and fixed; do not loosen the oracle to keep a speed result.
- An unquoted allocation, stale lease, early read or unsafe retirement stops dispatch of the new path. Recover at a legal boundary using a valid native quote and preserved state.
- A throughput regression stays in the result set and becomes a profiling case. Do not hide it through averaging, a changed workload, or an unexplained context/asymmetry cutoff.
- A capacity limitation is recorded as such. Never label a serialized or smaller cohort as the requested parallel run.
- A missed benefit does not justify a whole-model executor automatically. Keep the native implementation when the new execution unit cannot earn its memory and synchronization costs.

### Completion record

Before enabling a retained path by default, record its exact source/runtime identity, supported feature envelope, fallback conditions, fixed-arena results, fitted launch command and remaining qualification limits. Restore production to the agreed image after isolated tests. Keep the parked experiment and raw benchmark records available for future comparisons.
