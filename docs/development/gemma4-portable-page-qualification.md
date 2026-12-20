# Gemma portable direct-page qualification

The implementation covers D512/GQA8 C1/C2/C4 page kernels for Q8V8, Q8V4 and Q4V4. It keeps native query tiling, attention arithmetic, continuation layout and arena ownership. The existing qualified SM120a Q8V4 C8 specialization remains separate; portable C8 is deferred.

The [G7 checklist](gemma4-grouped-decode-plan.md#g7---portable-c1c2c4-direct-page-decode) distinguishes implementation, compiler checks, target PTX execution on SM120, physical hardware and full-model measurements. Compiler reports show zero spill stores/loads for the 36 dense variants on SM75/80/86/89. General variants can spill, and automatic local frames remain nonzero. This does not promise zero local-memory use or a speedup on an unmeasured GPU.

| Compiled target | Q8V8 / Q8V4 / Q4V4 small tiles | Evidence and limits |
| --- | --- | --- |
| SM75 | Native C1/C2/C4, synchronous loads | Factory/resource checks and 432 exact target-PTX profiles on SM120; page sanitizers. No physical Turing measurements. |
| SM80/86 | Native C1/C2/C4, `cp.async` loads | Factory/resource checks and 432 exact target-PTX profiles per target on SM120; representative SM80 page sanitizers. No physical Ampere measurements. |
| SM89 | Native C1/C2/C4, `cp.async` loads | Factory/resource checks and 432 exact target-PTX profiles on SM120. No physical Ada measurements. |
| SM120 / qualified SM120a | Native C1/C2/C4, `cp.async` loads | Actual operator/reader and matched model tests on RTX 5070 Ti. All 18 qualified SM120a small-tile variants have zero compiler spills and a 16-byte automatic frame. |
| Other compiled targets or missing FA/format family | Native fallback | No new accelerated-path qualification. |

C1/C2/C4 describe query tiles, not configured slot counts. Native C8 selection on Ampere/Ada keeps native execution; the existing qualified SM120a Q8V4 C8 specialization remains available. Resource/readiness failures preserve bounded native fallback. See the [older-target resource table](../../benchmarks/blackwell-grouped-decode/gemma4-g7-portable-resources-20261219.csv), [Blackwell table](../../benchmarks/blackwell-grouped-decode/gemma4-g7-blackwell-resources-20261219.csv) and [matched model guards](../../benchmarks/blackwell-grouped-decode/gemma4-g7-weighted-guards-20261219.json).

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

Commit `27e64743c` contains the shared-output retirement correction and predates the portable factories. Build it separately, using the same compiler, target and release flags. Keep the current fixture executable; select the older libraries only for native reference capture. No inference source overlay is needed.

```bash
OCEANUS_BASELINE=../gemma-pages-native-reference
git worktree add --detach "$OCEANUS_BASELINE" 27e64743c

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

The public sweep uses greedy decoding. The focused G7 production-configuration controls use temperature 1, seed 1234, 512 outputs, checkpoint limit 8 and matched before/after settings. Those are distinct workloads. Keep each raw result, its context/cache lineage and application hashes; do not substitute a successful native fallback or a compiler check for measured page adoption or a physical-GPU speedup.
