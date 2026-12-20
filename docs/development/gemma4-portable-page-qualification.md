# Gemma direct-page qualification

The implementation covers D512/GQA8 C1/C2/C4 page kernels for Q8V8, Q8V4 and Q4V4. It keeps native query tiling, attention arithmetic, continuation layout and arena ownership. The qualified SM120a C8 span/page specialization covers all three formats. Portable C8 on other architectures remains deferred.

The [G7 checklist](gemma4-grouped-decode-plan.md#g7---portable-c1c2c4-direct-page-decode) distinguishes implementation, compiler checks, target PTX execution on SM120, physical hardware and full-model measurements. Compiler reports show zero spill stores/loads for the 36 dense variants on SM75/80/86/89. General variants can spill, and automatic local frames remain nonzero. This does not promise zero local-memory use or a speedup on an unmeasured GPU.

| Compiled target | Q8V8 / Q8V4 / Q4V4 query tiles | Evidence and limits |
| --- | --- | --- |
| SM75 | Native C1/C2/C4, synchronous loads | Factory/resource checks and 432 exact target-PTX profiles on SM120; page sanitizers. No physical Turing measurements. |
| SM80/86 | Native C1/C2/C4, `cp.async` loads | Factory/resource checks and 432 exact target-PTX profiles per target on SM120; representative SM80 page sanitizers. No physical Ampere measurements. |
| SM89 | Native C1/C2/C4, `cp.async` loads | Factory/resource checks and 432 exact target-PTX profiles on SM120. No physical Ada measurements. |
| SM120 / qualified SM120a | Native C1/C2/C4; qualified SM120a also supports C8 for all three formats | Actual operator/reader and matched model tests on RTX 5070 Ti. All 18 small-page and 12 C8 span/page variants have zero compiler spills and a 16-byte automatic frame. |
| Other compiled targets or missing FA/format family | Native fallback | No new accelerated-path qualification. |

C1/C2/C4 describe query tiles, not configured slot counts. Native C8 selection on Ampere/Ada keeps native execution; the qualified SM120a C8 specialization supports all three formats. Resource/readiness failures preserve bounded native fallback. See the [older-target resource table](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-portable-resources-20261219.csv), [Blackwell table](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-blackwell-resources-20261219.csv) and [matched model guards](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g7-weighted-guards-20261219.json).

## Build the public tests

Use an idle CUDA GPU. The tests generate their own inputs and need no model weights or downloaded dataset. These commands use Linux, NVIDIA CUDA and the traditional linked backend used by the local qualification.

From the repository root, choose a target and a new output directory:

```bash
OCEANUS_SM=120a               # 75, 80, 86, 89 or 120a
OCEANUS_BUILD=build-gemma-pages

cmake -S . -B "$OCEANUS_BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$OCEANUS_SM" \
  -DGGML_CUDA=ON -DGGML_BACKEND_DL=OFF -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=ON \
  -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF

cmake --build "$OCEANUS_BUILD" --parallel 4 --target \
  test-kv-stream-kernel-gates test-kv-stream-copy-init \
  test-kv-stream-vector-spans test-cuda-fattn-decode-chunk

"$OCEANUS_BUILD/bin/test-kv-stream-kernel-gates"
ctest --test-dir "$OCEANUS_BUILD" --output-on-failure \
  -R '^(test-cuda-fattn-output-retirement(-racecheck)?|test-cuda-kv-gemma-portable-.*)$'
```

The factory test needs no CUDA device. GPU tests return the registered skip code when the device or compiled target is unavailable; a skip is not a numerical pass. The retirement racecheck test is registered only when Compute Sanitizer is found. C8 role-specific assertions require the qualified Linux NVCC 13.0.88 Release/120a profile with standard release flags.

The portable operator matrix executes 60 profiles on the qualified SM120a configuration and 90 on a Turing-only build. Turing keeps C4 tiles for larger query batches. On Ampere/Ada, larger native tiles retain fallback. Every eligible profile requires an actual page launch and exact output/checkpoint bytes. The reader matrix adds 45 asymmetric two-/three-/four-source profiles with real page receipts and no gather for eligible reads.

The reader's intentional adoption-negative control is:

```bash
"$OCEANUS_BUILD/bin/test-kv-stream-vector-spans" \
  --cuda-gemma-portable-reader --without-page-extension
```

It must exit nonzero at the page-grid assertion even though native execution can still produce correct output. This prevents native fallback from being counted as accelerated-path coverage.

## Compare with an independent native build

Commit `1e57596c9` is the completed G7 control before the C8 format extension. The native-capture modes use its span execution, including the existing K8V4 specialization, while withholding page execution. Build it separately, using the same compiler, target and release flags. Keep the current fixture executable; select the older libraries only for native reference capture. No inference source overlay is needed.

```bash
OCEANUS_BASELINE=../gemma-pages-native-reference
git worktree add --detach "$OCEANUS_BASELINE" 1e57596c9

cmake -S "$OCEANUS_BASELINE" -B "$OCEANUS_BASELINE/build-ref" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$OCEANUS_SM" \
  -DGGML_CUDA=ON -DGGML_BACKEND_DL=OFF -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=ON \
  -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$OCEANUS_BASELINE/build-ref" --parallel 4

OCEANUS_REFERENCE=gemma-page-native-bytes
mkdir -p "$OCEANUS_REFERENCE/ordinary" "$OCEANUS_REFERENCE/compact"
OCEANUS_NATIVE_LIBS="$(realpath "$OCEANUS_BASELINE/build-ref/bin")"

env -u GGML_BACKEND_PATH -u LD_PRELOAD \
  LD_LIBRARY_PATH="$OCEANUS_NATIVE_LIBS:/usr/local/cuda/lib64" \
  "$OCEANUS_BUILD/bin/test-kv-stream-vector-spans" \
  --cuda-gemma-portable-pages-native "$OCEANUS_REFERENCE/ordinary"
env -u GGML_BACKEND_PATH -u LD_PRELOAD \
  LD_LIBRARY_PATH="$OCEANUS_NATIVE_LIBS:/usr/local/cuda/lib64" \
  "$OCEANUS_BUILD/bin/test-kv-stream-vector-spans" \
  --cuda-gemma-portable-pages-native-compact "$OCEANUS_REFERENCE/compact"

env -u GGML_BACKEND_PATH -u LD_PRELOAD \
  LD_LIBRARY_PATH="$(realpath "$OCEANUS_BUILD/bin"):/usr/local/cuda/lib64" \
  "$OCEANUS_BUILD/bin/test-kv-stream-vector-spans" \
  --cuda-gemma-portable-pages "$OCEANUS_REFERENCE/ordinary"
env -u GGML_BACKEND_PATH -u LD_PRELOAD \
  LD_LIBRARY_PATH="$(realpath "$OCEANUS_BUILD/bin"):/usr/local/cuda/lib64" \
  "$OCEANUS_BUILD/bin/test-kv-stream-vector-spans" \
  --cuda-gemma-portable-pages-compact "$OCEANUS_REFERENCE/compact"
```

Use a new reference directory for each compiler/target. Existing reference files are not overwritten. The current fixture and the reference libraries have the same streamed-attention ABI; the comparison covers fresh native fragments as well as page output. Clear an inherited `GGML_BACKEND_PATH`: these linked libraries are not backend plugins.

`CUDA_FORCE_PTX_JIT=1` can exercise an embedded older-target PTX image on a compatible newer GPU. Record that execution separately from physical older-GPU qualification. Startup JIT time is not decode throughput.

## Qualified Blackwell C8 checks

On the qualified Linux Release/NVCC 13.0.88/120a profile with all three KV pairs enabled, also run:

```bash
ctest --test-dir "$OCEANUS_BUILD" --output-on-failure \
  -R '^test-cuda-kv-gemma-(c8-.*|role-admission|portable-preparation)$'
```

The C8 operator modes cover all three formats, both conversion policies, ordinary/compact masks, shared prefixes, continuation waves, uneven verification tails and 256-query batches. There are 102 ordinary-mask profiles, 102 compact-mask profiles and six shared-prefix profiles per mask. Both 45-profile reader modes require actual C8 pages without gathers. Large operator batches also qualify the native spans used by streamed prefill; the reader's page-admission policy remains decode-only.

For independent C8 comparisons, use the G7 reference build above and a fresh directory:

```bash
OCEANUS_C8_REFERENCE=gemma-c8-native-bytes
mkdir -p "$OCEANUS_C8_REFERENCE/ordinary" "$OCEANUS_C8_REFERENCE/compact"

env -u GGML_BACKEND_PATH -u LD_PRELOAD \
  LD_LIBRARY_PATH="$OCEANUS_NATIVE_LIBS:/usr/local/cuda/lib64" \
  "$OCEANUS_BUILD/bin/test-kv-stream-vector-spans" \
  --cuda-gemma-c8-pages-native "$OCEANUS_C8_REFERENCE/ordinary"
env -u GGML_BACKEND_PATH -u LD_PRELOAD \
  LD_LIBRARY_PATH="$OCEANUS_NATIVE_LIBS:/usr/local/cuda/lib64" \
  "$OCEANUS_BUILD/bin/test-kv-stream-vector-spans" \
  --cuda-gemma-c8-pages-native-compact "$OCEANUS_C8_REFERENCE/compact"

env -u GGML_BACKEND_PATH -u LD_PRELOAD \
  LD_LIBRARY_PATH="$(realpath "$OCEANUS_BUILD/bin"):/usr/local/cuda/lib64" \
  "$OCEANUS_BUILD/bin/test-kv-stream-vector-spans" \
  --cuda-gemma-c8-pages "$OCEANUS_C8_REFERENCE/ordinary"
env -u GGML_BACKEND_PATH -u LD_PRELOAD \
  LD_LIBRARY_PATH="$(realpath "$OCEANUS_BUILD/bin"):/usr/local/cuda/lib64" \
  "$OCEANUS_BUILD/bin/test-kv-stream-vector-spans" \
  --cuda-gemma-c8-pages-compact "$OCEANUS_C8_REFERENCE/compact"
```

Capture shared-prefix controls in separate fresh directories using `--cuda-gemma-c8-pages-native-shared` / `--cuda-gemma-c8-pages-native-shared-compact`, then compare with the corresponding modes without `native`. Existing native files are never overwritten.

The intentional adoption-negative control must fail:

```bash
"$OCEANUS_BUILD/bin/test-kv-stream-vector-spans" \
  --cuda-gemma-c8-reader --without-page-extension
```

A successful native fallback is not counted as C8 page acceleration. See the [G8 checklist and evidence](gemma4-blackwell-c8-formats-plan.md) for compiler resources, exact native comparisons, tool scopes, model controls and fitted memory limits.

## Matched Blackwell C8 model observations

The G8 controls compare completed G7 (`1e57596c9`) with inference implementation `6ac7c884b` on the RTX 5070 Ti. Both use Gemma4-31B Q3_K_S, the matching Q8 MTP3 assistant and projector, four configured slots, a 256K combined budget, a common 2464 MiB arena and `--ctx-checkpoints 8`. Each request produces 512 tokens at temperature 1, seed 1234, top-k 64, top-p 0.95 and min-p 0. Rates use the shared steady decode window from token 32 through 480; initialization, prefill and phase transitions are excluded. These fixed observations use no warmups, reverse-order runs or successful timing retries.

| Selected histories | Q8V8 aggregate tokens/s, G7 → G8 | Q4V4 aggregate tokens/s, G7 → G8 |
| --- | --- | --- |
| One 8K request | 66.74 → 66.43 (−0.47%) | 66.62 → 66.85 (+0.34%) |
| Two 32K requests | 29.56 → 98.53 (3.33×) | 33.62 → 97.62 (2.90×) |
| Three 21845-token requests | 35.51 → 97.03 (2.73×) | 34.50 → 112.94 (3.27×) |
| Four 16K requests | 45.45 → 110.57 (2.43×) | 40.53 → 125.44 (3.09×) |
| 32K + 32K + 64K | 21.47 → 47.60 (2.22×) | 18.82 → 65.93 (3.50×) |

The [Q8V8](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-q8v8-mtp-performance-20261220.json) and [Q4V4](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-q4v4-mtp-performance-20261220.json) receipts preserve exact rates, prompts and application identities. All 28 weighted pairs match 32768 candidate output IDs, settings and integer work counters and pass the 97% per-point throughput floor. The separate target-only, existing Q8V4 and twelve Qwen mode/format guards retain their recorded finite scopes; this is not a new full-context sweep or a universal speedup claim.

Four additional [real-image comparisons](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g8-vision-formats-20261220.json) match 14336 output IDs across Q8V8/Q4V4 and target-only/MTP3, with selected cohorts 1→3→2→1. These greedy checks exercise actual vision encoding and subsequent slot reuse; their single encoder geometry is not image throughput or maximum capacity qualification. Bounded four-selection text fits find 2480 MiB maxima and validate 2464 MiB launch arenas after the established once-applied 16 MiB reserve. The distinct Q3_K_M/projector/Q8V8 MTP3 two-selection capacity limit remains unqualified. Physical GPUs other than the RTX 5070 Ti and Windows have no new execution qualification.

## Run model benchmarks

Use the public [SWE sweep](../../benchmarks/run-swe-context-sweep.py) to download and deterministically select A/B/C/D, fit each requested configuration once at the combined context budget, reuse growing prefixes and emit plots. Build `llama-server` with tools/server enabled first. For example, after selecting model files and KV types:

```bash
python benchmarks/run-swe-context-sweep.py \
  --server build-server/bin/llama-server \
  --model /path/to/gemma-4-31B-it.gguf \
  --mtp-model-draft /path/to/mtp-gemma-4-31B-it.gguf \
  --modes target mtp --mtp-length 3 \
  --cache-type-k q8_0 --cache-type-v q4_0 \
  --slots 1 2 3 4 --configured-slots 4 \
  --context-size 262144 --context-step 8192 \
  --decode-tokens 512 --ctx-checkpoints 8 \
  --recurrent-rollback compact --reuse-prefill --cohort-admission atomic \
  --output gemma-page-sweep
```

Add a matching `--mmproj` to load vision, or leave it disabled for a text-only profile. Replace the two cache types for Q8V8/Q4V4. Omitting `--arena-mib` runs fitting; an explicit value is used as supplied. The existing 16 MiB graph reserve is applied once to fitted maxima. Confirm the requested joint selection fits before interpreting a multi-slot result.

The public sweep uses greedy decoding. The focused G7/G8 matched controls use temperature 1, seed 1234, 512 outputs, checkpoint limit 8 and matched before/after settings. Those are distinct workloads. Keep each raw result, its context/cache lineage and application hashes; do not substitute a successful native fallback or a compiler check for measured page adoption or a physical-GPU speedup.
