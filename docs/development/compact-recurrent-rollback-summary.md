# Compact recurrent rollback branch: retained work

Scope: committed work through `00d8afcba` on `feature/compact-recurrent-rollback`. This is a current-behavior summary; the [qualification ledger](compact-recurrent-rollback.md) also contains historical intermediate flags, defaults and experiments.

## Compact representation and execution

Replaced speculative per-depth full recurrent snapshots with a committed checkpoint, a working state and bounded FP32 update records. Shared convolution history reconstructs accepted windows without retaining every overlapping history copy. Prefix replay restores the selected accepted state on the GPU without lowering recurrent-state precision. Capture writes directly into owner-issued banks/logs; vectorized replay preserves the native FP32 update order, and full acceptance avoids replay-graph allocation. Long-prefill tail checkpoints reuse measured graph workspace while their lifetime requires it.

Recorded persistent recurrent-bank payload per selected Qwen request:

| Mode | Full VRAM snapshots | Compact VRAM | Reduction |
| --- | ---: | ---: | ---: |
| MTP3 | 598.50 MiB | 318.41 MiB | 46.8% |
| DFlash7 | 1197.00 MiB | 331.95 MiB | 72.3% |

For three selected DFlash7 requests, that is approximately 3591 -> 996 MiB. These are representation payloads, not whole-process VRAM peaks. Compact uses more GPU storage than RAM rollback, but avoids its recurrent snapshot transfers. Replay adds GPU work, so the fastest placement depends on context and available KV capacity.

## Ownership and correctness fixes

- Moved serial recurrent banks into the same phase arena as grouped execution. Admission accounts for the actual selected requests, graph envelopes, publication and minimum KV requirements. Protected current/checkpoint state is not borrowed as temporary scratch.
- Made accepted-prefix publication transactional, with correct anchor/abort behavior, parking, import/export, reselection, sparse IDs and recovery after a partially written restore fails. Fixed hybrid input wrappers that left working-row indices uninitialized.
- Preserved native global KV row positions, cache extents and allocation heads across compatible checkpoints. This fixes drift caused by repacking interleaved histories and changing reduction order. Checkpoint export keeps the active group instead of unnecessarily retiring/rebuilding it.
- Recovered fragmented-layout throughput with larger bounded encoded gather batches, batched byte copies and safe ring-page retention, while keeping native column order.
- Reused admitted prefill frames when every individual region and member row capacity fits. Retained sliding-window metadata pruning at the same boundaries, fixing a Gemma mismatch found by the unequal-length regression.

## Allocation stability, fitting and user controls

- Bound native CUDA scratch and explicit library workspaces to the phase arena. Added real operator quotes and storage-ownership checks, and removed redundant planning/validation work to keep the fix approximately performance-neutral in the measured controls.
- Initialized required CUDA library banks before arena allocation and retained model-role backends/handles across slot transitions. This fixes late `CUBLAS_STATUS_ALLOC_FAILED` errors and the resulting speculative-batch failures during live prefill joins. Opaque initialization costs remain outside the arena and are included by physical fitting.
- Expanded fitting to real long-context, unequal-tail, multi-slot and vision/lifecycle profiles. Distinguish admission lower bounds, physical OOM and unrelated server errors; preserve HTTP error bodies and log paths. On the recorded RTX 5070 Ti, the IQ4_XS + vision + DFlash7 + compact three-slot configuration with a 256K combined context budget fits a 2314 MiB arena with zero automatic reserve.
- Unified storage selection under an explicit `--recurrent-rollback ram|vram|compact` choice for recurrent speculation. RAM prioritizes KV capacity, full VRAM avoids host snapshot transfers and prefix replay, and compact trades some replay for a much smaller GPU bank. Refit after choosing the mode. Target-only and Gemma do not require recurrent speculative rollback storage.

## Evidence and limits

Recorded matched SWE examples include two-slot MTP3 at 64K each improving from 64.78 tok/s with RAM rollback to 77.79 with compact at a 2096 MiB arena, and four-slot DFlash7 at 8K each from 92.49 to 157.30 tok/s at 3072 MiB. These are individual fixed-arena measurements from their documented Qwen cohorts, not universal speedups or current production performance claims.

The prefill-frame reuse sample reduced initial bindings from five to one and prefill time by 7.0%; its 0.8% decode difference is not an established speedup. See [frame reuse](prefill-frame-reuse.md), [numerical restoration](kv-state-numerical-restore.md), and the [qualification/performance ledger](compact-recurrent-rollback.md).

Branch validation includes native-operator bitwise comparisons, forced-prefix/state/logit checks, 708 recorded product comparison pairs for compact integration, and focused regressions for the later workspace/library/checkpoint/prefill fixes. Host sanitizers and CUDA memory/race/synchronization checks pass under their recorded scope. Compact CUDA acceleration is qualified for the recorded Linux Release/NVCC 13.0.88/sm120a environment; other builds retain applicable native storage. Fixed-geometry numerical continuity is not a promise of bitwise equality across different batch geometries or blanket independent stock-server equivalence.

The later masked-tile experiment is stashed. The [Blackwell grouped-decode plan](blackwell-grouped-decode-plan.md) is future work.
