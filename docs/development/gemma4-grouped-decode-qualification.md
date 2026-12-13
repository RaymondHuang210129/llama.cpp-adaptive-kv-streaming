# Gemma4 grouped decode qualification

This ledger describes the retained implementation on `feature/gemma4-grouped-decode`. The [roadmap](gemma4-grouped-decode-plan.md) defines the remaining work; [progress](gemma4-grouped-decode-progress.md) records each completed subphase. A supported native fallback, a byte-exact operator check and a measured model speedup are different qualification levels.

## Implementation and build scope

| Path | Accelerated scope | Other configurations |
| --- | --- | --- |
| Full-attention native spans | Q8V4, 512-element K/V heads, GQA8; typed C1/C4 and the C8 load/compute role block | Original native selection |
| Full-attention pages | Q8V4, native D512/GQA8 C1/C2/C4/C8 geometry; complete missing working set ready in resident/ring storage | Bounded native continuation when incompatible or unready |
| Local attention | Q8V4, D256/GQA2, 32 query/16 KV heads, scale 1, compatible masks/layouts, 3-16 query rows | Native vectors, C32 and other formats/layouts |
| KV formats Q8V8/Q4V4 | No new Gemma acceleration | Native paths retain their allocation and arithmetic |

Physical execution evidence is from Linux, CUDA 13.0.88/GNU 13.3.0, `120a-real`, Release `-O3 -DNDEBUG`, Flash Attention and all compiled KV pairs, on an RTX 5070 Ti (16 GB, 70 SMs). The selected new kernels have independent resource/spill and native-byte receipts; that does not establish spilling or performance on another compiler/GPU.

The [seven-target fallback receipt](../../benchmarks/blackwell-grouped-decode/gemma4-g6-fallback-builds-20261213.json) covers the changed factories on SM60/70/75/80/89/90/120, including official CUDA 12.6.85 compilation for Pascal/Volta and CPU-only unavailable-factory checks. These are targeted translation-unit checks, not complete older-architecture backend builds or physical GPU tests. Fresh [CPU Release/ASAN/UBSAN builds](../../benchmarks/blackwell-grouped-decode/gemma4-g6-cpu-builds-20261213.json) pass 17 suites each; a complete [CUDA build without Flash Attention](../../benchmarks/blackwell-grouped-decode/gemma4-g6-no-fa-build-20261213.json) also passes. Windows and physical older GPUs remain unqualified.

The retained CUDA binary SHA-256 is `c793d0e8f1e5f652230dee5dfc54fb4f95ec46722b7977a64019c5eb07ee756a`. The kernel qualification archive pins the earlier 2,018-file runtime/build snapshot. The subsequent [startup-feedback correction](../../benchmarks/blackwell-grouped-decode/gemma4-g5-startup-feedback-fix-20261209.json) and [immutable borrowed-ring reuse](../../benchmarks/blackwell-grouped-decode/gemma4-g5-readonly-ring-reuse-20261209.json) are separately qualified CPU reader changes; neither adds a CUDA kernel or device allocation.

## Numerical and lifetime evidence

| Coverage | Result | Evidence |
| --- | --- | --- |
| D512 native/page geometry | Independent native output, partial/checkpoint and canonical state-ID bytes; original block/reduction order | [G2 device qualification](../../benchmarks/blackwell-grouped-decode/gemma4-g2-device-qualification-20261209.json) |
| All three KV formats at scale 1 | 180 D512 profiles, 540 independent snapshots; 96 local-attention profiles; 36 committed native-reader profiles | [G6.1b](../../benchmarks/blackwell-grouped-decode/gemma4-g6-format-qualification-20261209.json) |
| Actual-scale Q8V4 pages | 60 mandatory positive whole-page calls across dense/compact masks, plus sanitizer witnesses; bounded views retain valid native fallback | [G6.1b](../../benchmarks/blackwell-grouped-decode/gemma4-g6-format-qualification-20261209.json) |
| Local-window storage reuse | 32 profiles, 192 logical states, 384 exact shared-reader outputs; wrap, older frontiers, invisible-row poisoning and live-value witnesses | [G3.2b](../../benchmarks/blackwell-grouped-decode/gemma4-g3-swa-lifecycle-20261209.json) |
| Ring capacity | Single/two-source C1/C2/C4/C8 exact-fit and one-page-short behavior; native bytes, policy, canaries and retirement | [G4.1a](../../benchmarks/blackwell-grouped-decode/gemma4-g4-capacity-20261209.json), [G4.1b](../../benchmarks/blackwell-grouped-decode/gemma4-g4-single-capacity-20261209.json) |
| More than four sources | Five/nine short synthetic sources, up to 72 query rows; original logical geometry | [G4.3a](../../benchmarks/blackwell-grouped-decode/gemma4-g4-many-sources-20261209.json) |
| Cold aggregate feedback | Twelve functional parent REDs, 660 GREEN assertions, six unfiltered sanitizer runs; steady resizing and revoked storage remain covered | [G5.2d.9](../../benchmarks/blackwell-grouped-decode/gemma4-g5-startup-feedback-fix-20261209.json) |
| Immutable borrowed-ring reuse | Six functional parent REDs, 6,214 GREEN assertions, twelve unfiltered sanitizer runs; source/generation/frontier/layout/epoch/admission invalidation | [G5.2d.11](../../benchmarks/blackwell-grouped-decode/gemma4-g5-readonly-ring-reuse-20261209.json) |
| Safe checkpoint prefix restoration | Native replay boundary/probabilities and all logits exact at the reported three-format slot-0/3 controls; host ASAN/UBSAN, CUDA memory/synchronization and recurrent fallback pass | [G5.2d.12b](../../benchmarks/blackwell-grouped-decode/gemma4-g5-checkpoint-prefix-restore-20261209.json) |
| Live bounded headroom | Native short/512-token retry paths, live rewind and cohort-growth logits; all three pairs, mode regressions and canonical wire compatibility pass | [G5.2d.12d](../../benchmarks/blackwell-grouped-decode/gemma4-g5-live-bounded-headroom-20261209.json) |

Memcheck, racecheck and synccheck pass for the recorded matrices/subsets. The format receipt distinguishes full normal matrices from sanitizer subsets and records positive page execution. Native fallback alone is not counted as an accelerated-path pass. Invalid geometry, revoked identity, stale generations, overlapping/short grants and reader retirement have separate receipts.

These operator checks establish exact bytes under their tested native geometry. Matching model output tokens/draft counts below adds integration evidence; it is not a claim that every full-vocabulary logit has been compared with upstream stock llama.cpp.

## Model and feature matrix

The pinned Gemma model controls use the Q3_K_S target, matching Q8 MTP assistant and Q8 projector. Target weight quantization and KV-cache quantization are separate settings.

| Dimension | Qualified measurements/checks | Remaining limits |
| --- | --- | --- |
| Gemma modes | Target-only and MTP3 matched controls; exact per-request outputs/draft counts | Smaller MTP lengths have operator geometry coverage, not a new complete model matrix; Gemma DFlash/K4V pairings are unsupported |
| KV formats | Target-only/MTP3 sparse/cohort/cached-continuation model checks for Q8V4/Q8V8/Q4V4; 43,008 exact candidate IDs and all integer counters | Q8V8/Q4V4 retain native fallback; no new complete per-format throughput matrix |
| Selected slots | Actual one/two/three/four-slot Gemma controls | Five/nine-source units do not qualify large full-model selections on this card |
| Single-active parity | MTP3: all 192 configured-2/3/4 A/B comparisons through near256K pass exact IDs/counts and the 97% floor | Target-only retains a 120K/configured-two 94.22% speed RED; its full matrix and final sparse/feature sentinels remain open |
| Cache reuse | Nonzero-slot continuation plus final-host sparse paired 8K-to-16K replay across all three KV formats and both modes | Complete cache/rewind/cancellation matrix and final throughput remain separate |
| Late admission/cancellation | Sixteen final-host target/MTP reference/candidate runs; 9,216 completed IDs, 64 cancelled-prefix IDs and four exact 16-token retries | Short sparse-slot histories; cancellation work differences remain explicit and unscored |
| Vision | Final-host native-attention/retained comparison for both modes, cohorts 1/3/2/1; 7,168 exact candidate IDs/settings/integer counts and six returned encoder grants | One image geometry: 128px input, 768px encoder, 256 image tokens; maximum budgets/aspect ratios are not covered |
| Qwen regression | Eight matched IQ4_XS/Q8V4/compact controls across target, MTP3, DFlash7 and DFlash7+K4V; 8,704 exact tokens/build; all 97% floors pass | Additional cached/vision/rollback-mode/full-context combinations remain separately unqualified |
| Rollback | Gemma has no recurrent rollback state here; its assistant borrows target-owned KV | Current Qwen model measurements use compact rollback; do not infer a new full RAM/full-VRAM matrix |

Current model receipts: [Q8V4](../../benchmarks/blackwell-grouped-decode/gemma4-g6-q8v4-cohorts-20261213.json), [Q8V8](../../benchmarks/blackwell-grouped-decode/gemma4-g6-q8v8-cohorts-20261213.json), [Q4V4](../../benchmarks/blackwell-grouped-decode/gemma4-g6-q4v4-cohorts-20261213.json) and [real vision](../../benchmarks/blackwell-grouped-decode/gemma4-g6-final-vision-20261213.json). These compare frozen original native-attention CUDA with retained CUDA under the same f685 host engine, not an unmodified upstream scheduler. All are unscored correctness checks. [Final-host lifecycle checks](../../benchmarks/blackwell-grouped-decode/gemma4-g4-final-lifecycle-20261213.json) also pass. [Final-host Qwen controls](../../benchmarks/blackwell-grouped-decode/gemma4-g5-final-qwen-20261213.json) pass all eight sampled points with 8,704 exact candidate IDs/counts and minimum retention 98.55%, using temperature 1 and compact rollback. Complete Qwen context/feature/rollback matrices remain separate.

## Performance protocol and closure

The [two-slot attribution](../../benchmarks/blackwell-grouped-decode/gemma4-g5-attribution-20261209.json), [resident local-attention controls](../../benchmarks/blackwell-grouped-decode/gemma4-g3-resident-swa-20261209.json) and [asymmetric comparisons](../../benchmarks/blackwell-grouped-decode/gemma4-g5-asymmetric-20261209.json) use matched fresh-prefix workloads, temperature 1, 512 outputs/request, the common 32-480 window and a 2,464 MiB arena. Kernel-only, committed-transport and retained columns stay separate. Before/after pairs are not serial-cohort scaling curves.

The full [public SWE protocol](../../benchmarks/SWE-CONTEXT-SWEEP.md) uses greedy sampling, ascending natural prefixes, cached prefill, 512 outputs and actual aggregate context. Each path is fitted once at the 256K budget with the 16 MiB graph reserve applied once. `--cohort-references` measures each matching serial cohort at H and N*H; `--target-serial-reference ab` shares the measured A/B mean for target-only while preserving matching speculative cohorts. Acceptance panels use whole-response accepted/proposed counters. `--configured-slots` supports a separate common-arena configuration-parity grid.

Final full-sweep figures, pointwise parallel/serial and configuration-parity gates, remaining feature/platform checks and release closure are still open. Short-history cancellation/admission correctness is qualified separately from any timing or full-context claim. A failed point requires investigation; a native fallback or an overall average does not close a failing performance gate. Production rollout is a separate explicit action.

The earlier [Q8V4 SWE sweep measurements](../../benchmarks/blackwell-grouped-decode/gemma4-g6-swe-q8v4-20261209.json) cover both modes and all four selected counts. They precede the prefix-restoration corrections and remain historical scaling evidence, not final-release curves. Current configured-capacity parity is described below; final curves and release closure remain open.

The [full parity triage](../../benchmarks/blackwell-grouped-decode/gemma4-g5-parity-triage-20261209.json) preserves all 512 configured-capacity executions and their failures. The reduced 8K/16K target-only controls reproduce the cached output difference in the original implementation and match original-versus-retained outputs exactly at each tested capacity. This separates a pre-existing replay-policy difference from new kernel math in that reproducer; it neither waives full parity nor explains every MTP or long-context speed miss.

[Fresh worst-point controls](../../benchmarks/blackwell-grouped-decode/gemma4-g5-fresh-peak-controls-20261209.json) preserve all output IDs/draft counts across configured-one/two but retain only 85.95% target-only and 89.12% MTP throughput. They identified a separate execution-speed gap after removing the cached-output difference. Subsequent scoped fixes below close those fresh-point controls; the complete cached matrix remains a separate gate.

The [unmodified-upstream prefix control](../../benchmarks/blackwell-grouped-decode/gemma4-g5-upstream-prefix-control-20261209.json) reproduces the 8K-to-16K cached/fresh difference in native execution. Oceanus matches upstream tokens and every reported top-eight probability at the corresponding tested replay policy. This qualifies the reduced upstream comparison; broader cached determinism and fresh execution-speed parity remain separate open gates.

The [startup-feedback correction](../../benchmarks/blackwell-grouped-decode/gemma4-g5-startup-feedback-fix-20261209.json) resolves the reported fresh 136K target-only speed miss: 13.44 tok/s grouped versus 13.40 native, with exact output IDs/counts and no instrumentation. Its eight Qwen regression controls also pass exactness and every 97% floor.

The subsequent [immutable borrowed-ring reuse](../../benchmarks/blackwell-grouped-decode/gemma4-g5-readonly-ring-reuse-20261209.json) resolves the reported fresh 128K MTP3 speed miss: 22.01 -> 24.25 tok/s, 98.19% of native 24.70, with all 512 IDs and 579/317 draft counts exact. Target-only 8K/136K remains unchanged; all eight Qwen regressions pass with 8,704 exact IDs/counts and minimum retention 99.67%. These measurements close the stated fresh-point failures, not the complete context/cached-parity or release matrix.

The [safe prefix restore](../../benchmarks/blackwell-grouped-decode/gemma4-g5-checkpoint-prefix-restore-20261209.json) then corrects the reduced cached replay boundary: grouped execution retains 8,187 tokens rather than 7,936 and matches native IDs and pre-sampling probabilities. Three KV-pair replay fixtures preserve every native logit for slots 0/3 at matched selected-sequence SWA capacity. Cached Gemma MTP and Qwen mode checks also pass, including unchanged recurrent fallback. This qualifies the reduced restoration path; the complete 8K-step configured-capacity performance/numerical matrix must be rechecked after these fixes.

The [live-headroom correction](../../benchmarks/blackwell-grouped-decode/gemma4-g5-live-bounded-headroom-20261209.json) also matches native short identical-prompt retries by preserving already allocated local rows across single-selected parking. Nineteen replay/safety profiles, all cached mode controls and canonical checkpoint round trips pass. Q8V4 uses about 81.25 MiB more parked RAM, adds zero VRAM and shows about 81 ms additional combined park/activation time in one fresh-8K control. That phase cost is reported separately; fixed-plan speed parity remains a required independent gate.

The current [MTP3 single-active matrix](../../benchmarks/blackwell-grouped-decode/gemma4-g5-mtp-single-parity-20261213.json) passes all 192 comparisons, with 98,304 exact candidate IDs/counts and worst retention 98.23%. Target-only still has a preserved [120K speed RED](../../benchmarks/blackwell-grouped-decode/gemma4-g5-target120k-red-20261213.json): 16.42 versus 17.43 tokens/s, or 94.22%, with exact output/work identity. Its [matched diagnostic replay](../../benchmarks/blackwell-grouped-decode/gemma4-g5-target120k-attribution-20261213.json) did not reproduce the slowdown. The subsequent [span-tuning experiment](../../benchmarks/blackwell-grouped-decode/gemma4-g5-target-span-rejection-20261213.json) regressed four points and was reverted. None of those results waive the remaining target-only gate.

[Clean tracked-source checks](../../benchmarks/blackwell-grouped-decode/gemma4-g6-source-checks-20261213.json) pass full CI-dependency typing, 89 Python unit tests, editorconfig and all 155 model mappings. These source/build results do not close the remaining GPU performance, lifecycle or Windows limits.

A separate [consumer-only slicing experiment](../../benchmarks/blackwell-grouped-decode/gemma4-g5-consumer-slice-rejection-20261213.json) preserves the existing DMA planning ceilings and passes8,869functional/deviceassertions, but regresses104K/112K/120K despite7,680exactIDs/counters. It was archived and reverted. Minimal policy/placement attribution remains diagnostic work; no explanation or speed acceptance is inferred from its correctness passes.

The [next-append prefetch experiment](../../benchmarks/blackwell-grouped-decode/gemma4-g5-next-append-rejection-20261213.json) passes 15,284 functional/device assertions and preserves all 7,680 pilot IDs and counts, but misses 120K at 96.963% of native. All fourteen earlier points pass. The source and tests are archived and reverted; the original retained 120K gate remains open. The narrow improvement over that earlier failure is not rounded into a 97% pass.
