# Reproduce the SWE context/slot benchmark

`run-swe-context-sweep.py` downloads the two pinned Open-SWE-Traces shards, selects four fixed SWE histories, renders/tokenizes them with your model, fits each execution path's arena, and produces aggregate decode-throughput charts. It runs on the caller's machine using a local Oceanus `llama-server`; it does not need systemd, Podman, or the original experiment directory.

Stop active profiler sessions before timing; `nsys sessions list` shows Nsight collections when Nsight is installed.

Use Python 3.10 or newer. Install the optional benchmark dependencies from the repository root:

```bash
python -m pip install -r benchmarks/requirements-swe-sweep.txt
```

Supply your model GGUFs and a server built for your CUDA GPU. The experiment uses full GPU weight offload. Choose weights that fit the card and free the GPU before fitting; the script manages its own server processes and leaves other services alone. On Windows, configure the server executable's NVIDIA profile to **Prefer No Sysmem Fallback** before fitting. Disabling CUDA unified memory alone does not disable that driver fallback.

## Run the persistent-prefix protocol

This mode keeps one server process per model/mode/slot-count configuration and grows each history in ascending 8K steps. Each step appends more SWE tokens, restores the cached prompt before the preceding generated output, and samples a fresh 512 output tokens. Only the appended chunk and a small checkpoint tail need prefill. Every case records the actual cached and evaluated token counts; unexpectedly losing the reusable prefix stops the sweep.

From a fresh clone, install the dependencies above, build the server, and supply your own model paths:

```bash
python benchmarks/run-swe-context-sweep.py \
  --server ./build/bin/llama-server \
  --model /models/Qwen3.8-27B-UD-IQ4_XS.gguf \
  --model-draft /models/Qwen3.8-27B-DFlash2-Q2_K_S-MIX.gguf \
  --modes target mtp dflash dflash-k4v \
  --recurrent-rollback compact --reuse-prefill \
  --context-size 262144 --context-step 8192 --slots 1 2 3 4 \
  --output ./swe-prefix
```

Windows uses the same arguments, with `--server .\build\bin\llama-server.exe` and Windows model paths; the example can be entered on one line in PowerShell.

The GPU context budget stays at 256K for fitting and all measured points. The arena is fitted once per mode/slot-count configuration; after prefix qualification, the script subtracts 16 MiB for CUDA graph instantiation outside the arena. A single-slot server measures A's entire ascending grid, erases its cached state, then measures B's grid; each plotted single-slot rate averages A and B. Parallel servers keep A/B, A/B/C, or A/B/C/D pinned to their own slots. Each prompt contains a growing native-token prefix plus the model's native turn-ending and assistant-generation boundary. No model-specific token IDs are assumed. Charts plot the actual combined input history, including that boundary and excluding generated outputs.

Fitting needs no prior experiment. To reuse completed fits on the same hardware, binary, model, context budget, KV types, and execution settings, optionally append `--arena-fits-from ./previous-sweep`. Incompatible fits are rejected; missing configurations are fitted once. This directory is optional, so a fresh checkout can reproduce the experiment independently.

Before trusting a ceiling for prefix reuse, the script also qualifies native SWE prefixes in a fresh persistent session, with the requested decode length (up to 512 outputs). Normal profiles cover 8K and 16K; mixed K4V covers 8K, 16K, 24K, and 32K because its changing proposal lengths can instantiate additional CUDA graphs later. Smaller requested context ranges shorten these profiles. Matching completed prefix measurements can supply this proof without additional requests. If a candidate reports physical OOM, sizing searches for a lower measured ceiling and records the adjacent rejected size; it does not subtract a fixed VRAM margin. These resource probes are separate from the measured sweep and are retained under each fit's `prefix-probes` directory.

Restarting the same command reuses completed samples. A partially completed cohort first reconstructs its accepted cached trajectory without scoring it, then resumes incremental reuse; reconstruction must match the original outputs and work counters. Session logs, case log slices, raw streams, fit provenance, and native prompt-boundary hashes are retained in the output directory.

### Build the qualified Gemma path

The measured acceleration uses Linux, NVCC 13.0.88, Release defaults and `120a-real` on an RTX 5070 Ti. With that toolkit selected, build from the repository root:

```bash
cmake -S . -B build-gemma \
  -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120a-real \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_QUANTS=all \
  -DGGML_NATIVE=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build-gemma --parallel 4 --target llama-server
```

Use `./build-gemma/bin/llama-server` in the commands below. The build selects the qualified kernels automatically; it needs no experiment loader or runtime opt-in. Other compiler/target configurations retain their native paths. Fit your own arena with your selected model, projector, mode, slot count, KV format and checkpoint limit; the published arena values are measurements on the original card.

To redraw the historical figures without loading a model, download the archived measurement CSV once or use a saved local copy:

```bash
curl -fL 'https://raw.githubusercontent.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-release-scaling-20261215.csv' \
  -o ./gemma4-recorded-scaling.csv
python benchmarks/plot_gemma_grouped_decode.py \
  --data ./gemma4-recorded-scaling.csv --output ./gemma-plots
```

This writes target-only/MTP3 aggregate-context and per-request-context views as PNG/SVG, using the archived 132-row CSV. It preserves the recorded count-32 identities and separate pinned/atomic episodes. The [reproduction check](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-release-plot-reproduction-20261215.json) verifies all four PNGs against the published files. Use the sweep commands to measure a new hardware/configuration profile; redrawing old data is separate from benchmarking.

### Set the checkpoint count for Gemma multi-slot runs

For the qualified Gemma multi-slot configuration, append `--ctx-checkpoints 8`. The same count reaches arena probes, persistent servers and emitted launch commands. It is part of sample identity and prefix-fit fingerprints; fits from a different count are rejected. Use a new output directory when changing it. Omitting the option keeps the server default and earlier identities.

The [qualified count-8 resource profiles](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/8a93ad68ba1cf0efaa0d903b1e97848ddfd58eda/benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-count8-qualified-20261215.json) with Q3_K_S/Q8V4 complete 40 four-slot requests for both target-only and MTP3 and settle at seven retained records per slot. Final process RSS is 13.42/13.84 GiB. These are short-append resource observations; the published atomic16 throughput curves retain their original count of 32. Context snapshots consume host RAM separately from the prompt cache controlled by `--cache-ram`. Lowering the count can increase prefill after an older-prefix edit. This setting preserves per-slot count semantics; total process memory remains dependent on the workload and model.

Example for the same Gemma target/assistant family, using your own paths:

```bash
python benchmarks/run-swe-context-sweep.py \
  --server ./build/bin/llama-server \
  --model /models/gemma-4-31B-it-Q3_K_S.gguf \
  --mtp-model-draft /models/mtp-gemma-4-31B-it-Q8_0.gguf \
  --modes target mtp --slots 4 --context-size 262144 \
  --recurrent-rollback compact --ctx-checkpoints 8 \
  --reuse-prefill --cohort-admission atomic \
  --cohort-references --target-serial-reference ab \
  --output ./gemma-checkpoints8
```

This fresh run measures its own serial references. Previous experiment directories supply only their original recorded measurements.

### Admit a complete parallel cohort together

Append `--cohort-admission atomic` with `--reuse-prefill` to submit each parallel point as one vector-prompt request. Response indices keep A/B/C/D in dataset order; the server assigns the physical slots. The script records those IDs and requires the mapping to remain unchanged throughout that persistent cohort. It rejects late prefill admission, partial cohorts and a changed mapping, preserving failed raw evidence.

This is the distinct `oceanus-swe-prefix-atomic-v3` protocol. Use a new output directory; its samples and fit proofs cannot replace the earlier asynchronous pinned-request results. Omitting the option retains the original `pinned` admission and compatible identities. Atomic submission controls cohort admission; it does not promise bit-identical outputs across arbitrary native batching geometries or restarted trajectories. Exact reconstruction checks still apply after interruption.

### Compare matching serial cohorts

Append `--cohort-references` to measure serial A/B/C/D references for the selected parallel cohorts. For N parallel histories of H tokens each, the script measures that cohort's individual serial requests at both H and N*H tokens and reports their arithmetic means. This distinguishes matching per-request history from matching aggregate history. The original single-slot chart remains the A/B mean.

This option adds the required C/D and endpoint reference runs, even when `--slots` omits one. After native tokenization, it caps the common aggregate endpoint by the shortest required natural history and the output budget; it never pads or repeats data. The nominal 8K grid is retained below that endpoint, and `plan.json` records actual histories and every reference ID. `--plan-only` shows the preliminary grid because native token lengths are not available until preparation.

`cohort-comparisons.json` and `.csv` record both serial means, parallel throughput, relative gains and the exact case IDs. A comparison is published only when all of its required measurements have finished. Use a new output directory for this expanded protocol. Omitting the option retains the earlier experiment's case selection and identity.

Each mode also writes `MODE-cohort-aggregate-context.png/.svg` and `MODE-cohort-per-request-context.png/.svg`. Solid curves show selected-slot throughput; lighter dashed curves show the same cohort's serial mean at the matching context. The lower panel aligns draft acceptance to the same X values and uses total accepted/proposed counts. Target-only runs are labeled as having no draft proposals. JSON/CSV retain these acceptance values and all reference IDs; incomplete comparisons are omitted and incomplete figures are labeled.

To reduce redundant target-only serial measurements, also append `--target-serial-reference ab`. Every target-only parallel cohort then uses the measured A/B serial mean at H and N*H, while its parallel requests still use AB, ABC or ABCD. MTP and DFlash retain their matching cohort references because draft acceptance depends on the workload. Figures label the shared target reference explicitly; comparison records identify its actual measured case IDs. This is a throughput baseline, not a numerical-correctness comparison between different datasets.

Reference selection is recorded in `plan.json` and does not change individual sample identities. It can be changed when resuming the same expanded sweep: completed compatible samples are retained, newly unnecessary C/D serial runs are omitted, and progress counts only cases in the current plan. The default remains cohort-matched references for every mode.

### Check one active request in a larger server

`--slots` selects the number of simultaneous benchmark requests. Optional `--configured-slots` fixes the server's capacity independently. For example, `--slots 1 --configured-slots 4` runs one request at a time in a four-slot server; `--parallel 4` and unified KV remain enabled. The plan and curves still represent one selected request, and the figure footer records the configured capacity. Omitting the option preserves the earlier protocol.

For a configuration-parity comparison, run the same single-request grid with `--configured-slots 1` and `--configured-slots 4` in separate output directories. Supply the same explicit `--arena-mib` within both fitted limits, and keep model, modes, KV types, inputs and other settings identical. Compare each raw A/B case at the same context before averaging. Automatic fitting, when used, probes the selected count inside the configured server; it does not claim that the untested larger selection fits. Fitted and prefix-proof identities distinguish the configurations, and incompatible actual decode selections are rejected.

## Run the earlier cold-suffix protocol

Omit `--reuse-prefill` to reproduce the earlier method: each context point uses the last N tokens of its SWE history and starts a fresh server. Its workload slices and server lifetime differ from the persistent-prefix protocol, so the two protocols have distinct run identities and should be labeled separately.

For Qwen with its DFlash model, on Linux:

```bash
python benchmarks/run-swe-context-sweep.py --server ./build/bin/llama-server --model /models/Qwen3.8-27B-UD-IQ4_XS.gguf --model-draft /models/Qwen3.8-27B-DFlash2-Q2_K_S-MIX.gguf --modes dflash-k4v --recurrent-rollback compact --output ./swe-dflash7-k4v
```

On Windows, use the Windows executable and paths; the remaining arguments are the same:

```powershell
python benchmarks/run-swe-context-sweep.py --server .\build\bin\llama-server.exe --model 'D:\models\Qwen3.8-27B-UD-IQ4_XS.gguf' --model-draft 'D:\models\Qwen3.8-27B-DFlash2-Q2_K_S-MIX.gguf' --modes dflash-k4v --recurrent-rollback compact --output .\swe-dflash7-k4v
```

The defaults use the published workload and token window with a 16 MiB CUDA graph reserve. To reproduce the V3.2 prefix charts measured with zero reserve, append `--arena-reserve-mib 0`. Each fit's `result.json` retains its raw ceiling; `selected-arena.json` records the ceiling, reserve, and arena used for measurement. An explicit `--arena-mib` is used as supplied.

| Setting | Default |
| --- | --- |
| Dataset | `nvidia/Open-SWE-Traces`, revision `4fa4c2ae9afc6b397bc50391d43450c79993c138` |
| Slots | 1, 2, 3, 4 |
| Combined context budget | 262144 tokens |
| History step | 8192 tokens **per slot** |
| Maximum histories | 256K for one slot; 128K each for two; 80K each for three; 64K each for four |
| Endpoint reserve | 512 outputs + 16 speculative headroom positions per slot |
| Outputs | 512 per request, greedy, seed 1234, EOS ignored |
| Decode window | After every member reaches 32 outputs until the first reaches 480 |
| Single-slot curve | Arithmetic mean of independent A/B runs |
| Parallel curves | Actual combined output rate for A+B, A+B+C, A+B+C+D |
| KV cache | `q8_0` K / `q4_0` V |
| DFlash | Maximum seven proposals |
| K4V | Lookup length 12, maximum seven proposals, minimum one hit |
| Arena | Each mode/slot path's fitted maximum minus 16 MiB |
| Batch / microbatch | 256 / 256 |
| CPU threads | 4 |
| Sampling protocol | One trial per case; startup warmup disabled; no extra warmup, reverse sweep, or automatic retry |

There are 98 executions (158 requests) and 66 chart points per mode. Prefix reuse runs each cohort in ascending context order; the cold-suffix protocol runs the largest points first. The aggregate X spacing is 8K, 16K, 24K, and 32K for the four curves. X uses the actual input history, so boundary points are slightly below the nominal context limit. Rates count delivered output tokens; proposed or rejected drafts do not count as output. This is a text benchmark without a vision projector.

The original Linux measurement also pinned the four threads to CPUs `0,2,4,6`. Add `--cpu-affinity 0,2,4,6` to reproduce that setting when those CPUs exist. Omit it on Windows or choose the appropriate Linux CPU list for your machine.

## Select a different hardware/model configuration

The script fits the arena with your model, KV types, speculative mode, slot capacity, and available VRAM. Build the server for your GPU architecture and provide compatible GGUFs. Native template rendering uses the supplied target model; another model never receives cached Qwen token IDs.

Use these options to adjust the experiment:

| Option | Purpose |
| --- | --- |
| `--modes target mtp dflash dflash-k4v` | Choose one or more execution modes. |
| `--mtp-length 3`, `--dflash-length 7` | Set supported proposal limits; MTP supports 1-3, DFlash 1-7. |
| `--model-draft FILE` | Supply the DFlash model; this file is used only by DFlash modes. |
| `--mtp-model-draft FILE` | Supply an external MTP assistant when required, such as Gemma's assistant. Omit for Qwen's embedded MTP. |
| `--recurrent-rollback ram\|vram\|compact` | Explicit storage choice for speculative runs. Target-only needs no speculative rollback. |
| `--cache-type-k TYPE`, `--cache-type-v TYPE` | Choose KV quantization supported by the compiled server. |
| `--context-size TOKENS` | Combined active context budget; supported finder range: 512-262144. |
| `--context-step TOKENS`, `--max-history TOKENS` | Change per-slot history steps or limit the measured range. |
| `--slots 1 2` | Restrict execution to selected slot counts, up to the four available histories. |
| `--gpu SELECTOR` | Set `CUDA_VISIBLE_DEVICES` for launched servers. |
| `--threads N` | Adjust CPU threads for the caller's hardware. |
| `--arena-mib N` | Use an explicit fixed arena instead of fitting every path. |
| `--arena-reserve-mib N` | Reserve after fitting and prefix qualification; default: 16 MiB. Use 0 for the published V3.2 prefix charts. |
| `--ctx-checkpoints N` | Set the server's per-slot recovery-checkpoint count in fitting and measured runs; omit for the server default. The qualified Gemma multi-slot profile selects 8. |
| `--reuse-prefill` | Keep one server per configuration and grow native SWE prefixes in ascending order with verified cache reuse. |
| `--cohort-admission pinned\|atomic` | Keep concurrent pinned requests (default), or admit one vector-prompt cohort with a separate protocol identity. Requires prefix reuse for `atomic`. |
| `--arena-fits-from DIR` | Optionally reuse compatible, completed fits from another sweep output; missing paths are fitted. |
| `--decode-tokens N`, `--window-start N`, `--window-end N` | Change output length and the common token window. Default end is output length minus 32. |
| `--dataset-cache DIR` | Share the verified download cache across configurations. |
| `--label TEXT` | Set the model label printed on exported charts. |

For the three other modes using Qwen's embedded MTP:

```bash
python benchmarks/run-swe-context-sweep.py --server ./build/bin/llama-server --model /models/target.gguf --model-draft /models/dflash.gguf --modes target mtp dflash --recurrent-rollback compact --output ./swe-other-modes
```

For a different model's MTP assistant and smaller context/card configuration:

```bash
python benchmarks/run-swe-context-sweep.py --server ./build/bin/llama-server --model /models/target.gguf --mtp-model-draft /models/assistant.gguf --modes mtp --recurrent-rollback ram --cache-type-k q8_0 --cache-type-v q8_0 --context-size 131072 --slots 1 2 --output ./swe-mtp
```

The selected modes and quantization must be supported by the model and server. A parallel point requires all requested slots to remain selected until the first completion. Unqualified profiles stop the run and retain their logs; choose a supported combination or fewer slots. If a model's tokenizer produces a naturally shorter history, reduce the context/range. Histories are never padded or repeated.

## Exact dataset selection

The script downloads approximately 640 MB in two checksum-pinned Parquet shards from [Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces/tree/4fa4c2ae9afc6b397bc50391d43450c79993c138), licensed CC-BY-4.0. It verifies the task, repository, trajectory UUID, prefix hash, and assistant-turn boundary before native rendering.

For the published Qwen IQ4_XS model, the generated token banks must also match the published native-token fingerprints exactly. Other models get freshly rendered, model-specific token banks.

| History | Task | Shard | Row / assistant index |
| --- | --- | --- | --- |
| A | `rust-lang__rust-analyzer-13854` | mini-SWE-agent `train-00004-of-00022` | 351 / 439 |
| B | `kozea__weasyprint-843` | mini-SWE-agent `train-00004-of-00022` | 1289 / 458 |
| C | `kubernetes__kops-16605` | OpenHands `train-00001-of-00006` | 628 / 397 |
| D | `elastic__synthetics-488` | OpenHands `train-00001-of-00006` | 876 / 340 |

Only messages before the selected assistant reply are included. Historical tool calls and results are retained as data; the script never executes them. Prefix reuse takes a growing prefix of those native tokens and appends the model's native generation boundary. The cold-suffix protocol takes the last requested number of tokens, retaining the original continuation point.

Append `--plan-only` to inspect the case grid without downloads or model loading. Append `--prepare-only` to download, verify, render, and tokenize the four histories without arena fitting or measured inference requests. Rendering uses a temporary CPU server and the target model's native `/apply-template` and `/tokenize` endpoints.

## Results and resumption

Outputs include a PNG/SVG per mode, `plot-data.csv`, `plot-data.json`, `identity.json`, `arenas.json`, `status.json`, native input manifests, and per-case commands, server logs, streams, and timings. In-progress plots are marked accordingly.

Repeat the same command to resume. Completed samples are reused only with matching model, runtime-library, hardware, input, arena, and measurement identities and verified stream hashes. Completed raw responses saved before a publication failure are rescored without another inference request. Failed attempts remain available for inspection. A different configuration needs a different output directory.

For a partially completed cached-prefix group, the new server first reconstructs completed requests in their original order. These requests are unscored and saved under `reconstructions/`; the original timings, samples and checksums remain unchanged. Reconstruction must match prompt hashes, output tokens, sampler settings, slot IDs and integer work counters before any missing point is measured. A mismatch stops the sweep. A wholly completed group starts no server. Fresh runs still make one measured request per point.

Follow the active server log across executions from another terminal:

```bash
python benchmarks/run-swe-context-sweep.py --output ./swe-dflash7-k4v --follow-logs
```

This follows rendering, fitting, and measured-server logs, switching automatically to each new file. Ctrl+C stops only the follower. `--log-lines` changes the initial tail length.

Different slot counts use different history lengths and cohorts, and draft acceptance can change with context. These curves describe the selected workloads; they do not isolate hardware parallelism alone.

## Check the portable workflow

The regression tests export only tracked benchmark and GGUF files to a temporary checkout, run the four-mode prefix plan from an unrelated directory, import the arena finder, and generate all four PNG/SVG charts using fixture scores. They require neither model files nor a GPU:

```bash
python -m unittest discover -s benchmarks/tests -p 'test_swe*.py'
```

Actual measurements use the public script above. Dataset downloads, arena fitting, server lifecycle, cache checks, resumption, and plotting all run inside that script; local monitoring and README publication helpers are not required.
