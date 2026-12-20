# Gemma Blackwell C8 format extension

Status: implementation started from `1e57596c9` on `feature/gemma4-grouped-decode`. This is G8, following the [qualified G7 scope](gemma4-portable-page-qualification.md). K8V8/K4V4 mean Q8_0/Q8_0 and Q4_0/Q4_0 KV storage; model weight quantization is independent.

## Target

Extend the existing qualified Blackwell D512/GQA8 C8 producer/consumer span and page kernels from K8V4 to K8V8 and K4V4. Preserve 512 physical threads, 256 logical math threads, the 48/208 register split, paired publication/retirement barriers, native arithmetic/coordinates/reductions and canonical continuation layout. Reuse the current arena, resident/ring storage, metadata and prefetch lifecycle. No new KV bank, allocator, CLI flag or checkpoint format.

Both span and page dispatch must change together: page execution checks its physical geometry against the span-derived launch plan. Native C1/C2/C4 selection and older-architecture fallback remain unchanged. Admission stays gated by the qualified Linux Release/NVCC 13.0.88/120a profile and each actual FA storage pair. C8 is a query tile, not a slot count; the primary opportunity is multi-slot MTP3 verification.

Compile-only feasibility in `/home/raymond/LLM/gemma4-c8-formats-feasibility-20261220/` covers three formats, two layouts and span/page paths. All 12 variants have zero compiler spills, a 16-byte automatic frame and the same compiler-reported 16 KiB static staging. Both existing K8V4 page instruction encodings are unchanged. This is not numerical or performance qualification.

## Stage checklist

### G8.0 - Freeze controls and record intended failures

- [x] Freeze the G7 application/source/library identities, existing feasibility records and accepted measurements without changing protected references.
- [x] Add device-free assertions to the existing factory fixture: every enabled format selects matching C8 span/page kernels with 512 physical threads only on the qualified build. Unsupported pairs, non-resumable operations, other GQA/groups and other targets retain native fallback.
- [x] Capture assertion RED against the actual unchanged G7 backend, not a missing-symbol/build failure.

Evidence: [factory RED](../../benchmarks/blackwell-grouped-decode/gemma4-g8-c8-factory-red-20261220.json). The actual G7 backend fails eight intended new assertions among 519, with zero exceptions/skips and all 349 earlier assertions passing. CUDA devices are hidden; production remains running. This closes the host factory regression stage, not GPU numerical qualification.

### G8.1 - Integrate typed C8 factories and preparation

- [ ] Generalize the actual role span/page bodies over the existing quant loaders, preserving the old K8V4 entry points. Keep independent per-format compile gates.
- [ ] Extend native runtime selection and page preparation together; prepare both C8 layouts before readiness publication. Keep format/dimension isolation, failed-member rollback and retry.
- [ ] Pass host factory gates, disabled-format/no-FA/unsupported-target builds and compiler resource checks. Require zero spills for both new C8 layouts and preserve K8V4 instruction controls.
- [ ] Commit the completed implementation and evidence with a title-only message.

### G8.2 - Qualify exact operator and reader behavior

- [ ] Extend existing fixtures to require real C8 page execution for both new formats, including 8/12/16 queries, long/tail histories, ordinary/compact masks, both conversion policies, shared prefixes and resumed delivery.
- [ ] Compare independent G7 native partial output, ordered fixups, checkpoints/state IDs and final bytes. No tolerance relaxation or forced smaller tiles.
- [ ] Exercise preparation failures and each family member, output-preserving rejection, sparse/asymmetric reader lifecycle, capacity fallback and borrowed MTP views. Keep unavailable tests explicit skips.
- [ ] Pass focused memcheck/racecheck/synccheck with actual page/span dispatch and intentional negative controls; pass adjacent CPU Release/ASAN/UBSAN and Qwen/G7 regressions.
- [ ] Commit the completed qualification and evidence separately.

### G8.3 - Measure weighted correctness and performance

- [ ] Run matched G7/candidate Gemma MTP3 controls for both new KV formats with genuine two/three/four selected slots, symmetric and asymmetric histories and 512 outputs per slot. Use the Q3_K_S/projector-loaded common-arena profile when production Q3_K_M cannot admit the cohort.
- [ ] Protect single-active and target-only behavior, existing K8V4 and all supported Qwen draft modes/formats. Require exact output IDs/settings/integer work and the existing 97% per-point floor.
- [ ] Qualify real image/phase/cohort transitions at the recorded geometry. Refit relevant memory profiles with actual initialization/graphs and the existing once-applied 16 MiB reserve; keep capacity-limited profiles explicit.
- [ ] Preserve failures and accepted scores. No warmups, reverse-order runs, successful timing retries or profiler/compiler co-tenants. Component diagnostics and model throughput remain separate.
- [ ] Restore the exact original production container/image/configuration and CPU affinity after isolated GPU work. Commit completed evidence separately.

### G8.4 - Document the qualified result

- [ ] Update architecture/format coverage, native fallback, measured gains and clean-clone commands. Distinguish compiler feasibility, real numerical execution and weighted throughput.
- [ ] Record exact source/library/compiler identities and public tests. Preserve older-target, Windows, image-capacity and finite-session limits.
- [ ] Check only completed items and commit final documentation with a title-only message. Push, PR updates and deployment are separate actions.

## Acceptance and limits

Retain new fast paths only after exact native comparisons, real-dispatch checks, CUDA tools, resource admission and matched performance pass. Investigate every 97% floor failure. A successful native fallback is correctness evidence, not a new C8 acceleration pass.

K8V8 carries 4352 encoded K+V bytes per D512 token across four KV heads, versus 3328 for K8V4 and 2304 for K4V4. The shared decoded tile does not grow, but transport volume and whole-layer readiness still depend on format. This extension does not resolve the known Q3_K_M/projector/K8V8 MTP3 two-selection capacity limit by itself. Larger hardware and universal throughput claims remain outside local qualification.
