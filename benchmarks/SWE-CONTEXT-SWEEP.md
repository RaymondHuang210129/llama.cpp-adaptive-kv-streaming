# Reproduce the SWE context/slot benchmark

`run-swe-context-sweep.py` downloads the two pinned Open-SWE-Traces shards, selects the same four historical assistant prefixes, renders/tokenizes them with your model, fits each execution path's arena, and produces aggregate decode-throughput charts. It runs on the caller's machine using a local Oceanus `llama-server`; it does not need systemd, Podman, or the original experiment directory.

Install the optional benchmark dependencies from the repository root:

```bash
python -m pip install -r benchmarks/requirements-swe-sweep.txt
```

Supply your model GGUFs and a server built for your CUDA GPU. The experiment uses full GPU weight offload. Choose weights that fit the card and free the GPU before fitting; the script manages its own server processes and leaves other services alone. On Windows, configure the server executable's NVIDIA profile to **Prefer No Sysmem Fallback** before fitting. Disabling CUDA unified memory alone does not disable that driver fallback.

## Run the published protocol

For Qwen with its DFlash model, on Linux:

```bash
python benchmarks/run-swe-context-sweep.py --server ./build/bin/llama-server --model /models/Qwen3.8-27B-UD-IQ4_XS.gguf --model-draft /models/Qwen3.8-27B-DFlash2-Q2_K_S-MIX.gguf --modes dflash-k4v --recurrent-rollback compact --output ./swe-dflash7-k4v
```

On Windows, use the Windows executable and paths; the remaining arguments are the same:

```powershell
python benchmarks/run-swe-context-sweep.py --server .\build\bin\llama-server.exe --model 'D:\models\Qwen3.8-27B-UD-IQ4_XS.gguf' --model-draft 'D:\models\Qwen3.8-27B-DFlash2-Q2_K_S-MIX.gguf' --modes dflash-k4v --recurrent-rollback compact --output .\swe-dflash7-k4v
```

The defaults use the published workload and token window with zero VRAM margin. The earlier published chart used a 16 MiB reserve; append `--arena-reserve-mib 16` only to reproduce that historical arena policy.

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
| Arena | Each mode/slot path's fitted maximum, with no additional reserve |
| Batch / microbatch | 256 / 256 |
| CPU threads | 4 |
| Sampling protocol | One trial per case; startup warmup disabled; no extra warmup, reverse sweep, or automatic retry |

There are 98 executions (158 requests) and 66 chart points per mode. Largest points run first and remain included measurements. The aggregate X spacing is 8K, 16K, 24K, and 32K for the four curves. X uses the actual input history, so boundary points are slightly below the nominal context limit. Rates count delivered output tokens; proposed or rejected drafts do not count as output. This is a text benchmark without a vision projector.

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
| `--arena-reserve-mib N` | Optional historical-comparison reserve; default: 0, earlier published setting: 16. |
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

Only messages before the selected assistant reply are included. Historical tool calls and results are retained as data; the script never executes them. Each case takes the last requested number of native tokens, preserving the same assistant generation boundary at every context point.

Append `--plan-only` to inspect the case grid without downloads or model loading. Append `--prepare-only` to download, verify, render, and tokenize the four histories without arena fitting or measured inference requests. Rendering uses a temporary CPU server and the target model's native `/apply-template` and `/tokenize` endpoints.

## Results and resumption

Outputs include a PNG/SVG per mode, `plot-data.csv`, `plot-data.json`, `identity.json`, `arenas.json`, `status.json`, native input manifests, and per-case commands, server logs, streams, and timings. In-progress plots are marked accordingly.

Repeat the same command to resume. Completed samples are reused only with matching model, runtime-library, hardware, input, arena, and measurement identities and verified stream hashes. Completed raw responses saved before a publication failure are rescored without another inference request. Failed attempts remain available for inspection. A different configuration needs a different output directory.

Follow the active server log across executions from another terminal:

```bash
python benchmarks/run-swe-context-sweep.py --output ./swe-dflash7-k4v --follow-logs
```

This follows rendering, fitting, and measured-server logs, switching automatically to each new file. Ctrl+C stops only the follower. `--log-lines` changes the initial tail length.

Different slot counts use different history lengths and cohorts, and draft acceptance can change with context. These curves describe the selected workloads; they do not isolate hardware parallelism alone.
