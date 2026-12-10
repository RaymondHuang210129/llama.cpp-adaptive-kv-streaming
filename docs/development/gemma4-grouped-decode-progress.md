# Gemma4 grouped decode implementation progress

The implementation branch is `feature/gemma4-grouped-decode`, starting at V3 `defeec14a`. The [roadmap](gemma4-grouped-decode-plan.md) defines phase completion; the earlier private experiments are retained as evidence rather than production passes.

## Phase status

| Subphase | Status | Evidence |
| --- | --- | --- |
| G0.1 - Preserve references and inputs | In progress | Clean source snapshot, optimized build recipe and exact input/source identities prepared; fresh build and artifact validation pending |
| G0.2 - Independent RED matrix | In progress | Dimension-aware page/span fixtures, compact masks, native fallback, sentinel/metadata guards, preparation-failure and role-resource tests prepared; GPU RED runs pending |
| G0.3 - Layer-role profile | In progress | Archived three-slot capture audited; fresh target/MTP and lifecycle matrix pending |
| G1-G6 | Pending | Runtime implementation has not started |

## G0 preparation

The reference source is a clean archive of the starting commit. Its build uses CUDA 13.0.88, `120a-real`, Release `-O3 -DNDEBUG`, Flash Attention and all compiled KV quantizations. The CUDA compiler path is explicit. Build artifacts use temporary memory-backed storage because the data filesystem has little free space. Existing user data and experiment evidence are retained.

The input manifest pins the Gemma Q3_K_S target, matching Q8 MTP assistant, Q8 projector, SWE dataset revision/shards/row identities and A/B/C/D token-bank checksums. Native attention and reader source comparisons against the historical Git commit are recorded separately from the older application's binary identity. The historical application retains its legacy page opt-in; it is not assumed to be a byte-identical current-V3 build.

Input validation found that Gemma's frozen D token bank contains 259,670 natural tokens. The final four-cohort aggregate-context reference cannot assume a full 256 Ki-token serial prompt is available. The roadmap now requires a common endpoint bounded by natural input availability and decode/verification space, or an explicitly versioned natural trajectory extension. It forbids padding/repeating the prompt to reach the nominal point.

The new D512 fixtures share the existing page test infrastructure. They include native C1/C2/C4/C8 query geometries, MTP3 query groups, compact interval masks, reordered pages, native holes, padded tails and bounded continuation. Frozen-reference comparisons cover complete native workspace bytes after the descriptor area, including the state-ID table, and public output. Candidate output starts from a sentinel so a missing final write cannot pass by leaving the native result in place. Rejected requests must preserve native state, metadata, receipt and output before fallback.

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
