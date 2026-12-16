# Adaptive KV Cache Streaming V3.2 ("Oceanus")

**Oceanus keeps long histories flowing through limited VRAM.**

Named after the Greek Titan of the world-encircling river.

Oceanus, a fork of llama.cpp, streams KV data through a reusable ring buffer. Full histories live in system RAM, while VRAM holds the portions needed for attention. One shared adaptive memory infrastructure supports target inference, speculative drafting, and multiple independent requests.

![Oceanus banner](media/oceanus-banner.png)

**Contents**

1. [What's new in V3](#whats-new-in-v3), including [V3.2](#v32-direct-page-decode) and [Gemma 4 on Blackwell](#gemma-4-decode-on-blackwell)
2. [Development history](#development-history)
3. [Supported Features](#supported-features)
4. [Quick Starts](#quick-starts)
5. [How it works](#how-it-works)

## What's new in V3

V3 serves multiple independent requests on one GPU through **batched prefill and parallel decode**. For decode, the memory policy manages the selected slots' combined per-layer KV working set using shared resident storage and a prefetch ring. Each request retains independent attention and state, and the scheduler keeps active selections within the context and memory budgets.

### V3.2: direct page decode

V3.2's direct page attention processes the selected slots' queries together and reads KV in place from resident storage and the ring. When the required pages can be held ready, one larger attention compute launch handles the layer's batched queries, followed by the usual result-combination step. This avoids copying fragmented KV into temporary storage and issuing many small partial-attention launches. Each query still attends only to its own request's history.

Selection is automatic for compatible **Q8V8, Q8V4, and Q4V4, 256-element-head attention on Turing and newer**. This also helps cached single-slot continuations with fragmented KV layouts after parallel execution. The path reuses existing arena space and preserves attention arithmetic. Turing uses synchronous loads; Ampere and newer use asynchronous global-to-shared copies (`cp.async`) when supported by the compiled native loader. Other configurations retain the native path.

<details>
<summary>V3.2 matched performance examples and qualification</summary>

The following aggregate decode rates were recorded on an RTX 5070 Ti (16 GB), with Qwen3.8-27B IQ4_XS, DFlash2 with seven proposals, compact rollback, and 512 output tokens per request. Each row compares the previous gather/partial-attention path against direct page attention at the same KV precision, with identical output tokens and draft counts.

| KV format | Selected prompt histories | Previous path (tokens/s) | Direct page attention (tokens/s) | Change |
| --- | --- | ---: | ---: | ---: |
| Q8V4 | 64K + 64K | 30.48 | 74.27 | +144% |
| Q8V4 | 3 x 32K | 62.05 | 136.00 | +119% |
| Q8V4 | 32K + 32K + 64K | 78.53 | 141.51 | +80% |
| Q8V8 | 3 x 32K | 92.16 | 163.61 | +77.5% |
| Q8V8 | 3 x 64K | 39.93 | 77.54 | +94.2% |
| Q8V8 | 32K + 32K + 64K | 80.06 | 131.99 | +64.9% |
| Q4V4 | 3 x 32K | 105.79 | 207.81 | +96.4% |
| Q4V4 | 3 x 64K | 42.67 | 122.93 | +188.1% |
| Q4V4 | 32K + 32K + 64K | 86.55 | 190.87 | +120.5% |

The earlier Q8V4 pairs use a 2314 MiB arena with the vision projector loaded. The Q8V8/Q4V4 extension's initial four-workload sequences use text-only runs and common before/after arenas of 2326/2328 MiB respectively. The additional asymmetric pairs start with fresh servers after the kernel-initialization fixes, with refitted common arenas of 2328/2328 MiB respectively. All fits use zero extra reserve. These are separate workload profiles; compare before and after within each row rather than treating the table as a precision-only comparison. All 15360 output tokens and per-request draft counts match their references. The initial extension's already-enabled Q8V4 control stays within 0.4% across four workloads. [KV-format results and settings](benchmarks/blackwell-grouped-decode/kv-formats-20261201.json).

A separate Q8V4 cached single-slot continuation after parallel prefill improved from 43.39 to 94.08 tokens/s. These are individual matched measurements, not universal speedups or measurements of other GPUs. Native-bit comparisons, CUDA sanitizer checks, architecture compilation, and model-output comparisons are recorded in the [qualification results](docs/development/blackwell-grouped-decode-progress.md).

</details>

### Gemma 4 decode on Blackwell

Gemma 4's full-attention layers can read resident/ring pages directly with their native 512-element-head attention geometry. Its bounded local-attention layers read encoded KV directly from the existing device buffer, avoiding temporary FP16 K/V copies. For the large full-attention tile, one CUDA block separates loading from computation and gives the compute group more registers, keeping its attention state on chip without register spills.

The accelerated path is qualified for **Q8V4 on Linux, CUDA 13.0.88 and SM120a**, measured on an **RTX 5070 Ti (16 GB)**. Gemma Q8V8/Q4V4 retain native execution, with independent operator/reader byte checks and sanitizer coverage. Unsupported query tiles, builds and devices retain native execution. These are operator-specific choices; KV-cache precision and target-model weight precision remain separate settings.

These matched **temperature-1** measurements use Gemma 4 31B Q3_K_S, Q8V4 KV and 512 outputs per request:

| Mode | Selected histories | Native baseline (tokens/s) | Retained implementation (tokens/s) |
| --- | --- | ---: | ---: |
| Target only | 32K + 32K | 14.32 | 51.61 |
| MTP3 | 32K + 32K | 16.96 | 74.72 |
| MTP3 | 3 x 21,845 tokens | 26.56 | 106.11 |
| MTP3 | 4 x 16K | 40.59 | 151.53 |

Each row uses the same inputs, sampler and 2,464 MiB arena before and after, with exact output tokens and draft counts. The native baseline is this fork's V3 implementation with the common allocator fix. The retained rates include page attention, committed-read transport and direct local-KV loads; they do not isolate register redistribution alone. [Kernel attribution](benchmarks/blackwell-grouped-decode/gemma4-g5-attribution-20261209.json), [asymmetric histories](benchmarks/blackwell-grouped-decode/gemma4-g5-asymmetric-20261209.json) and the [Gemma qualification ledger](docs/development/gemma4-grouped-decode-qualification.md) record the settings and remaining limits. Full-context sweeps are separate from these matched controls.

#### One to four selected slots

These **greedy-decode** SWE curves show combined throughput at the same **aggregate context**, with draft acceptance aligned below. Solid curves represent one to four selected slots; lighter dashed curves show each parallel workload's matching serial mean. Target-only shares the measured A/B serial mean; MTP3 uses the corresponding A/B, A/B/C or A/B/C/D mean.

![Gemma target-only: one to four selected slots at matching aggregate context.](media/gemma4-grouped-target-aggregate-context.png)

![Gemma MTP3: one to four selected slots at matching aggregate context, with aligned draft acceptance.](media/gemma4-grouped-mtp-aggregate-context.png)

The [per-request target](media/gemma4-grouped-target-per-request-context.png) and [per-request MTP3](media/gemma4-grouped-mtp-per-request-context.png) views use each request's history instead. The [plot data](benchmarks/blackwell-grouped-decode/gemma4-g6-release-scaling-20261215.csv) and [pointwise audit](benchmarks/blackwell-grouped-decode/gemma4-g6-release-performance-audit-20261215.json) preserve the original measurements: one to three slots use the historical pinned-request episode, and four slots use the separate atomic-admission episode described below. These throughput samples used 32 checkpoints per slot; the count-8 resource qualification is separate. The historical profiler-isolation caveat below applies.

#### Four-slot context sweep

This separate **greedy-decode** SWE sweep measures four growing A/B/C/D histories in 8K steps per slot, with 512 outputs per request and Q8V4 KV. The final point uses 64,917 tokens per slot. Solid curves show combined four-slot throughput; dashed curves show the historical single-slot mean at the **same aggregate context**. Target-only uses the shared A/B serial mean; MTP3 uses A/B/C/D. The serial samples retain their original fitted arenas and runtime identities.

![Gemma target: four-slot aggregate decode throughput versus the historical serial mean at matching aggregate context.](media/gemma4-atomic-target-four-slot-aggregate-context.png)

![Gemma MTP3: four-slot aggregate decode throughput and aligned draft acceptance versus the historical serial cohort mean.](media/gemma4-atomic-mtp-four-slot-aggregate-context.png)

All 16 points exceed their aggregate-context serial references: 2.39-3.48x for target-only and 2.14-3.01x for MTP3. The fitted launch arenas are 2,964/2,482 MiB respectively, each after one 16 MiB graph reserve. The four-slot 56K and near-64K endpoints complete after the checkpoint-memory fix. [Full results and provenance](benchmarks/blackwell-grouped-decode/gemma4-g6-atomic-four-slot-sweep-20261215.json), [CSV](benchmarks/blackwell-grouped-decode/gemma4-g6-atomic-four-slot-sweep-20261215.csv) and [reproduction instructions](benchmarks/SWE-CONTEXT-SWEEP.md) distinguish this atomic-admission protocol from the earlier asynchronous measurements. Draft acceptance uses whole-response accepted/proposed counts. These throughput comparisons complement the independent numerical controls; their serial and parallel requests have different per-request histories.

A final [isolation audit](benchmarks/blackwell-grouped-decode/gemma4-g6-profiler-isolation-audit-20261215.json) found an orphaned Nsight collector predating these runs. Its preserved report contains no CUDA/GPU-metric/NVTX event tables, and no live instrumented target was found. Its effect on earlier timings is unquantified; the saved observations are retained with that limitation. The collector was shut down before the final performance controls.

#### Shared prefill checkpoint memory

Prefill saves recovery points so later prompt extensions or edits can reuse cached state. Grouped requests now retain up to two near-end snapshots per request, plus required user-message checkpoints. Small scheduling markers preserve the prefill batch boundaries when redundant snapshot payloads are omitted. This shared server change applies to Gemma's sliding-window state and Qwen's recurrent state.

| Matched profile | Metric | Before | After |
| --- | --- | ---: | ---: |
| Gemma target, four histories grown through 8K/16K/24K | Process RSS after 24K | 25.81 GiB | 13.85 GiB |
| Gemma MTP3, four histories grown through 8K/16K/24K | Process RSS after 24K | 26.25 GiB | 14.31 GiB |
| Qwen DFlash7+K4V, four fresh 16K histories | Reported checkpoint payload | 3,337.22 MiB | 1,334.89 MiB |

These profiles use Q8V4 and 512 outputs per request. [Gemma memory controls](benchmarks/blackwell-grouped-decode/gemma4-g6-tail-memory-models-20261214.json) and [Qwen controls](benchmarks/blackwell-grouped-decode/gemma4-g6-tail-qwen-performance-20261214.json) retain their actual input/runtime identities and exact output/work comparisons. RSS and checkpoint payload are different measurements. Separate [final-server controls](benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-batching-models-20261214.json) preserve all 8,192 output IDs and work counts across six Gemma/Qwen cases, with every measured decode rate above the 97% retention floor.

The subsequent [rewind-guard controls](benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-final-guard-models-20261215.json) match another 7,296 output IDs/settings/work counts. Its two new speculative performance controls retain 100.48%/101.43% of the historical Qwen/Gemma reference speeds and run after the stale collector is shut down.

Context snapshots use system RAM. `--ctx-checkpoints` sets their per-slot count; `--cache-ram` controls the separate prompt cache and `--recurrent-rollback` controls speculative rollback storage. Keeping fewer recovery points can require more prefill after an edit: both [recorded edited-tail controls](benchmarks/blackwell-grouped-decode/gemma4-g6-tail-edited-replay-20261214.json) preserve the 64 output IDs while evaluating 128 additional input tokens. The count limit still applies to long sessions; this change introduces no host-memory byte budget.

Both charts below were measured on one **RTX 5070 Ti (16 GB)** with **Qwen3.8-27B UD-IQ4_XS and Q8V4 KV**. Their horizontal axes show combined context across active slots; their vertical axes show aggregate decode throughput.

### Real workload: production traffic

In this run, the server served an LLM agent coordinating three subagents to research flights, Hyatt hotels, and Broadway shows, while the coordinating agent compared rental cars. The task completed in 48 minutes, with 141,016 decoded tokens across the agents. The request and returned report are reproduced below.

After the research task, additional conversations were run on the same server execution to extend the single-slot measurements to longer contexts, reaching approximately **196K tokens** (1K = 1024). Both production chart variants include the research task and these follow-up conversations; the 48-minute duration and 141,016-token count above describe the original research task.

The server used sampling at `temperature=1`, DFlash2 with seven proposals, compact recurrent rollback in VRAM, a loaded vision projector, and up to four active slots. K4V was disabled.

**The chart below excludes decode activation and rebinding time.** [View the same intervals with activation and rebinding time included](media/oceanus-v3-production-distribution.png).

![Production active-binding decode throughput: aggregate tokens per second versus combined context, with separate colors and smoothed mean curves for one, two, three, and four active slots. Activation and rebinding time are excluded.](media/oceanus-v3-production-bound-intervals.png)

Each point represents a completed decode binding with an unchanged selected slot/task set, colored by parallelism. Its context is the selected slots' combined history at entry; throughput is their total emitted decode tokens divided by the interval after that binding becomes active. Activation and rebinding time are excluded. A new binding starts a new point. Curves show a smoothed average within each color's observed context range.

<details>
<summary>Agent request and returned report (December 4, 2026)</summary>

**Request**

```text
Can you spawn three subagents to investigate: 1. the cheapest available flight from ORD to new york, departure at 2026/12/10
and return at 2026/12/14 2. the cheapest hyatt brand hotel during the stay in new york manhattan. 3. The brodway show options
during my trip that has ticket price less than 250 dollors but with best sight. and as for you, please investigate what's the
best price of rental car from 12/10 10AM to 12/14 6PM, rent/return at LGA and JFK.
```

**Recorded agent response**

```text
All three subagent reports are in and verified against their saved files. Complete picture of the trip:

1. Flights ORD → NYC, 12/10 → 12/14 (cheapest, economy, 1 adult)

Google flags prices "currently high" (typical $340–630).

- $415 — Frontier, 1 stop via Orlando. Technically cheapest but a trap: 5:24 PM out, 20h51m layover in MCO, lands LGA Dec 11 at 8:58 PM — you lose your first night.
- $435 — the real pick: nonstop American ORD↔LGA. Outbound AA 3019 6:00 AM → 9:16 AM; return 11:28 AM → 1:27 PM. $20 more than Frontier, arrives same day, no layover. (Delta/AA combos also at $435, e.g. DL 2767 out 6:00 AM.) $445 United Express if you want evening outbound.

My recommendation: the $435 American nonstop — a $20 premium for not losing a travel day. Re-verify on booking day; Google says quotes are high and drifting.

2. Cheapest Hyatt in Manhattan, 12/10–12/14 (4 nights)

- Hotel Seville NoMad (Unbound Collection by Hyatt) — $371/night, NoMad near Grand Central/Madison Park, 4.1/5, "GREAT PRICE" badge. Est. bookable total ~$1,707 incl. NYC taxes (371 × 4 × 1.15 estimate).
- Comparison: Grayson Hotel (Unbound, Gramercy) $457, Hyatt Centric Wall Street $538, Hyatt Place Chelsea $539, Hyatt Regency Times Square $612. Seville wins on price; if you want Times Square/West Side, that's a $170–240/night premium.

3. Best Broadway under $250, nights 12/10–12/13 (Scorecard critic scores, run 2026-11-30)

1. The Book of Mormon — 89/100 — in-window face $114–139, $15 lottery. Thu/Fri 7pm, Sat/Sun 2+7pm. Best value/quality combo.
2. Chicago — 86/100 — every in-window show $81–123, $39 rush. The most reliably sub-$250 option.
3. Maybe Happy Ending — 85/100 — every show $61–65, $20 lottery (Sun is matinee-only).
4. The Lion King — 86/100 — $179–193, $60 lottery (Sat 2pm matinee $359, over).
5. Oh, Mary! — 88/100 — only Sat 8:30pm ($146) and Sun ($133–144) fit budget; Thu/Fri $309–351 over.

Hamilton (91, top of the board) is out — $345–544 all window, lottery already drawn. Harry Potter & the Cursed Child (84) is the runner-up: $147–208, $40 lottery. My pick: Book of Mormon Thu or Fri 7pm (~$114–139, or $15 via lottery), Chicago the following night.

4. Rental car (me, direct)

LGA 10:00 AM 12/10 → JFK 6:00 PM 12/14: $274.33 total — Mitsubishi Mirage or similar (Economy, auto, 5 seats, unlimited mileage, free cancellation, instant confirmation, free LGA shuttle, ACE Rent a car). Compact Nissan Versa $277.95; Toyota Corolla $283.37; SUVs from $299.65. Big-5 suppliers cost $367–568. One-way fee is already included in these totals.

All files: /opt/data/trip-dec10/flights.json, hyatt.json, broadway.json, car_offers.json, car_rental.md

Caveats: all prices as of today (12/4) and will drift — flights flagged "high" by Google, hotels/shows get pricier as dates approach. The car quote's $274 cluster all looks like one small-car class; the $3–9 step-up to a real compact is worth it if you'll drive it.
```

</details>

<details>
<summary>Production measurement notes</summary>

The log snapshot spans December 3, 2026 at 23:19 through December 4 at 08:41 CST, on revision `78ad74bc5`, with a 256K combined context budget and a 2292 MiB arena. The charts contain 209 completed decode intervals: 135 single-slot, 43 two-slot, 24 three-slot, and seven four-slot, covering **201,370 decoded tokens** from the research task and subsequent conversations. The original 153 research-task intervals are unchanged. Three cancellation estimates and one prefill-only cancellation are excluded; no decode intervals are open. Independent interval reconstruction matches all 212 closed intervals before exclusions, and output accounting reconciles with request totals and provider counters. The four-slot curve has only seven samples.

Context is the combined logical history at period entry, excluding unused arena headroom. These rates exclude decode activation/rebinding and prefill. They include scheduling, sampling, and pipeline gaps while the binding is active; they are not GPU-kernel-only timings. The SWE chart uses a different middle-output window. Curves use a Gaussian weighted mean with a 12K-token bandwidth, restricted to each color's observed context range. Different requests, output lengths, and draft acceptance rates make this a workload distribution rather than a controlled comparison of slot counts. Internal adaptive resident/ring repartitions are not separately logged. [Measurements](media/oceanus-v3-production-bound-intervals.csv) / [capture and methodology](media/oceanus-v3-production-bound-intervals.json).

</details>

### SWE benchmark: one to four slots

![V3.2 SWE benchmark: aggregate decode tokens per second versus combined input context for one to four slots, using Qwen DFlash2 with seven proposals and K4V.](media/oceanus-v3-swe-dflash2-k4v-slots.png)

Different SWE histories run concurrently, using greedy decoding (`temperature=0`) with 512 output tokens per request. The single-slot curve averages separate runs of histories A and B; the parallel curves measure the combined output of two, three, or four requests. Each history grows in 8K steps using cached prefill on a persistent server. The chart above uses DFlash2 with seven proposals plus K4V. Other modes: [target-only](media/oceanus-v3-swe-target-only-slots.png), [MTP with three proposals](media/oceanus-v3-swe-mtp3-slots.png), and [DFlash2 with seven proposals](media/oceanus-v3-swe-dflash2-slots.png).

<details>
<summary>SWE measurement notes</summary>

The V3.2 prefix sweeps use compact recurrent rollback and text-only inference. Each mode contributes 66 points from 98 executions using the fixed SWE histories A/B, A+B, A+B+C, and A+B+C+D. One server per mode/slot-count configuration measures ascending prefixes; generated output is removed through prompt checkpoints before the next extension. Context increases in 8K-token steps per slot within a fixed 256K combined budget, so aggregate context spacing is 8K, 16K, 24K, and 32K respectively. Native assistant-generation boundaries are included in the recorded input length. Endpoint prompts leave room for outputs. K4V uses a 12-token lookup, up to seven proposals, and a minimum of one hit.

Throughput is measured over a common middle output window, after every request reaches 32 output tokens and until the first reaches 480. Runs use greedy sampling, one trial per case, no warmup requests, and each execution path's fitted maximum arena with zero extra reserve. Compatible completed arena fits are reused; missing configurations are fitted once at the 256K context budget. Cached and evaluated prompt-token counts are retained for every request. Different histories and draft acceptance rates make these workload comparisons rather than a test that changes only the slot count. These growing-prefix measurements use a different workload protocol from the earlier fixed-ending suffix sweeps.

[Reproduce this sweep with your own GPU, model, draft mode, KV quantization, or context budget](benchmarks/SWE-CONTEXT-SWEEP.md).

</details>

## Development history

| Version | Released | What changed |
| --- | --- | --- |
| [V1](https://www.reddit.com/r/LocalLLM/comments/1w0impd/breaking_vram_barrier_qwen_38_27b_at_262k_context/) | 2026-08-28 | Introduced adaptive KV streaming: keep full KV histories in system RAM and dynamically divide a bounded VRAM pool between resident KV and a shared prefetch ring. |
| [V2](https://www.reddit.com/r/LocalLLM/comments/1wt03zh/adaptive_kvcache_streaming_v2_full_context_mtp/) | 2026-09-29 | Integrated speculative drafting into the existing streaming infrastructure, sharing KV storage and reusing the same VRAM arena across prefill, drafting, and verification. |
| V3 ("Oceanus") | 2026-11-21 | Enabled parallel slots by packing their independent per-layer KV histories into a consecutive aggregate working set, mapped onto the shared resident KV pool and ring buffer. |
| V3.1 | 2026-11-27 | Reduced recurrent-state VRAM with shared histories and compact FP32 checkpoint/log storage; select RAM, full VRAM, or compact VRAM using `--recurrent-rollback`. Bound CUDA workspaces to the arena, preserved KV layout across checkpoints, and reused admitted prefill frames to reduce transition overhead. |
| V3.2 | 2026-11-29 | Added automatic direct resident/ring page attention for Q8V8, Q8V4, and Q4V4 to reduce KV gathers and fragmented attention launches, including cached single-slot continuations. Uses synchronous loads on Turing and `cp.async` on Ampere and newer, with native fallback, preserved attention arithmetic, and the existing arena allocation. |

## Supported Features

Oceanus runs on one CUDA GPU. Model weights and KV-cache quantization are separate choices; select weights that leave room for the execution arena.

| Feature | Available configurations |
| --- | --- |
| Models | Qwen3.8-27B and Gemma 4 31B, with matching model-specific assistants and projectors where used. |
| KV cache | Q8V8 (`q8_0` / `q8_0`), Q8V4 (`q8_0` / `q4_0`), and Q4V4 (`q4_0` / `q4_0`), subject to compiled kernels and memory fit. |
| Image input | Optional matching `mmproj` for still images and interleaved image/text prompts. Text-only execution explicitly disables the projector. |
| Drafting | Target-only; MTP with 1-3 proposals on both models; DFlash2 with 1-7 proposals on Qwen; Qwen DFlash2 + CPU K4V with independently selected neural/copy lengths of 1-7. |
| Qwen recurrent rollback | Explicitly select `--recurrent-rollback ram`, `vram` (full state), or `compact` (qualified FP32 checkpoint/log storage in VRAM). No default; refit the arena after selecting a mode. |
| Parallel requests | Configurable logical slots, one shared GPU arena, independent histories, and jointly executed selections that fit the context and memory budgets. |
| Direct page attention | Automatic for compatible Q8V8, Q8V4, and Q4V4, 256-element-head CUDA attention on Turing and newer. Reads resident/ring KV directly, including fragmented single-slot continuations. Other layouts keep the native path. |
| Gemma decode kernels | Qualified Linux/CUDA13.0.88 SM120a Q8V4 path: native-geometry page attention for 512-element heads and direct encoded local-attention loads. Q8V8/Q4V4 keep native execution; see the [operator/format checks](benchmarks/blackwell-grouped-decode/gemma4-g6-format-qualification-20261209.json) and [release qualification](docs/development/gemma4-grouped-decode-qualification.md). |

All three KV formats have full-model reference checks for the measured Qwen DFlash2 configurations. Q4V4's broader model/drafter/image qualification remains narrower; availability is not evidence that every combination has been qualified. GPU execution evidence covers selected one- to four-slot profiles. Larger configured counts and other GPUs need their own qualification; see the [qualification ledger](MULTI_SLOT_PHASE_ARENA_ROADMAP.md).

[CI build profiles and architecture-specific binary releases](.github/CI.md).

Direct page attention uses synchronous loads on Turing and asynchronous global-to-shared loads on Ampere and newer. It shares the existing arena allocation and is selected automatically when the native geometry and resources support it. Hardware measurements currently cover the RTX 5070 Ti; other CUDA generations have separate compile and device-code checks, not measured hardware speedup claims. See the [attention qualification results](docs/development/blackwell-grouped-decode-progress.md).

## Quick Starts

Build the command as you make each choice. Keep `CMD`, the server command, and `FIT`, the arena-finder command, side by side so the fitting workload matches the intended launch. Each step appends arguments to both where needed; the last step adds the measured memory limits and runs `CMD`.

The examples use argument arrays: `CMD+=(...)` in Bash and `$CMD += @(...)` in PowerShell. Arrays preserve paths containing spaces and execute directly. Choose once at each step; start again from initialization if you change an earlier choice. Begin in a clean terminal without inherited `LLAMA_ARG_*`, UVM, or graph/rollback debug overrides, and keep that terminal open through the steps below.

Use a [CUDA server build](docs/build.md#cuda) and matching libraries from this fork, Python 3.10 or newer, and local model files. Run these commands from the repository root. Prepare the Python environment once; the local GGUF package supplies the finder's reader dependencies.

Linux:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install ./gguf-py
```

Windows:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .\gguf-py
```

Initialize the two commands for your shell. Replace the server path with your actual executable. Both commands use the same batch sizes, localhost port, and logging level.

Bash:

```bash
CMD=('./build/bin/llama-server'
     --n-gpu-layers 999 --flash-attn on --fit off
     --batch-size 256 --ubatch-size 256
     --host 127.0.0.1 --port 1249 --offline --no-context-shift
     --cache-ram 0 -lv 4)
FIT=('./.venv/bin/python' benchmarks/find-max-arena.py
     --server "${CMD[0]}" --batch-size 256 --ubatch-size 256
     --port 1249 --verbosity 4 --decode-tokens 256
     --probe-mode preflight --validate-selected)
```

PowerShell:

```powershell
$CMD = @('C:\Oceanus\llama-server.exe',
    '--n-gpu-layers', '999', '--flash-attn', 'on', '--fit', 'off',
    '--batch-size', '256', '--ubatch-size', '256',
    '--host', '127.0.0.1', '--port', '1249', '--offline', '--no-context-shift',
    '--cache-ram', '0', '-lv', '4')
$FIT = @('.\.venv\Scripts\python.exe', 'benchmarks/find-max-arena.py',
    '--server', $CMD[0], '--batch-size', '256', '--ubatch-size', '256',
    '--port', '1249', '--verbosity', '4', '--decode-tokens', '256',
    '--probe-mode', 'preflight', '--validate-selected')
```

### 1. Choose the target model

| Target | Files to prepare |
| --- | --- |
| Qwen3.8-27B | Target GGUF; choose one containing the embedded MTP tensors if you want MTP. DFlash2 needs its matching separate sidecar. |
| Gemma 4 31B | Target GGUF; MTP needs its matching external assistant. Leave `--swa-full` off. |

Append your target path. The Qwen path below is an example; substitute your Gemma target when selecting Gemma. Reference file identities are recorded in the [Qwen DFlash2](benchmarks/data/dflash2-qwen27b-artifacts.json) and [Gemma](benchmarks/data/gemma4-31b-artifacts.json) manifests.

Bash:

```bash
OCEANUS_MODEL='/path/to/Qwen3.8-27B-with-MTP.gguf'
CMD+=(--model "$OCEANUS_MODEL")
FIT+=(--model "$OCEANUS_MODEL")
```

PowerShell:

```powershell
$OceanusModel = 'C:\Models\Qwen3.8-27B-with-MTP.gguf'
$CMD += @('--model', $OceanusModel)
$FIT += @('--model', $OceanusModel)
```

### 2. Choose the KV-cache precision

| Choice | K type | V type | Memory tradeoff |
| --- | --- | --- | --- |
| Q8V8 | `q8_0` | `q8_0` | Largest cache footprint of these choices. |
| Q8V4 | `q8_0` | `q4_0` | Smaller values; the main benchmark reference. |
| Q4V4 | `q4_0` | `q4_0` | Smallest footprint; validate quality for your workload. |

Set the two types, then append them. Adaptive drafting inherits this pair; separate draft-cache type overrides are rejected.

Bash:

```bash
OCEANUS_K=q8_0
OCEANUS_V=q4_0
CMD+=(--cache-type-k "$OCEANUS_K" --cache-type-v "$OCEANUS_V")
FIT+=(--cache-type-k "$OCEANUS_K" --cache-type-v "$OCEANUS_V")
```

PowerShell:

```powershell
$OceanusK = 'q8_0'
$OceanusV = 'q4_0'
$CMD += @('--cache-type-k', $OceanusK, '--cache-type-v', $OceanusV)
$FIT += @('--cache-type-k', $OceanusK, '--cache-type-v', $OceanusV)
```

### 3. Choose whether to enable image input

Leave the projector path empty for text only, or set it to the matching projector to enable images. Use Qwen's matching F16 projector. The qualified Gemma image profile uses a Q3_K_S target and matching Q8_0 projector, separate from its Q3_K_M text profile. Audio and video are outside this scope.

Bash:

```bash
OCEANUS_MMPROJ=''  # Or '/path/to/matching-projector.gguf'.
if [[ -n "$OCEANUS_MMPROJ" ]]; then
    CMD+=(--mmproj "$OCEANUS_MMPROJ")
    FIT+=(--mmproj "$OCEANUS_MMPROJ")
else
    CMD+=(--no-mmproj)
fi
```

PowerShell:

```powershell
$OceanusMMProj = ''  # Or 'C:\Models\matching-projector.gguf'.
if ($OceanusMMProj) {
    $CMD += @('--mmproj', $OceanusMMProj)
    $FIT += @('--mmproj', $OceanusMMProj)
} else {
    $CMD += '--no-mmproj'
}
```

The finder will check image shapes and supply fitted image limits in step 7. Multiple images or different workloads can require another fit. Full validation is required for long histories: if a preflight candidate runs out of physical memory during validation, the finder searches the full workload again, then subtracts the CUDA graph reserve from its measured maximum.

To keep a required image budget, add `--fixed-image-budget` to the finder. For example, these settings fit the arena while retaining 4,096 image tokens for every reported aspect ratio:

```bash
FIT+=(--image-max-tokens 4096 --fixed-image-budget)
```

```powershell
$FIT += @('--image-max-tokens', '4096', '--fixed-image-budget')
```


### 4. Choose the drafting mode

| Choice | Target | Supported proposal length | Extra file |
| --- | --- | --- | --- |
| Target only | Both | None | None. |
| MTP | Qwen | 1-3 | Embedded MTP tensors in the target. |
| MTP | Gemma | 1-3 | Matching external assistant. |
| DFlash2 | Qwen only | 1-7 | Matching DFlash2 sidecar. |
| DFlash2 + K4V | Qwen only | Neural and copied lengths independently 1-7 | The same sidecar, retained for fallback. |

Open and apply **one** mode below. Gemma + DFlash2, Gemma + DFlash2/K4V, and simultaneous MTP + DFlash2 are unsupported. A longer draft is not necessarily faster.

<details>
<summary>Target only</summary>

Bash:

```bash
CMD+=(--spec-type none)
FIT+=(--spec-mode none --draft-length 0)
```

PowerShell:

```powershell
$CMD += @('--spec-type', 'none')
$FIT += @('--spec-mode', 'none', '--draft-length', '0')
```

</details>

<details>
<summary>MTP: Qwen or Gemma, 1-3 proposals</summary>

Bash:

```bash
OCEANUS_LENGTH=3
CMD+=(--spec-type draft-mtp --spec-draft-n-max "$OCEANUS_LENGTH"
      --spec-draft-n-min 0 --spec-draft-p-min 0)
FIT+=(--spec-mode mtp --draft-length "$OCEANUS_LENGTH")
```

PowerShell:

```powershell
$OceanusLength = 3
$CMD += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', $OceanusLength,
    '--spec-draft-n-min', '0', '--spec-draft-p-min', '0')
$FIT += @('--spec-mode', 'mtp', '--draft-length', $OceanusLength)
```

For Gemma, also append the external assistant using the extra-file step below. Qwen's embedded MTP needs no separate draft file.

</details>

<details>
<summary>DFlash2: Qwen only, 1-7 proposals</summary>

Bash:

```bash
OCEANUS_LENGTH=7
CMD+=(--spec-type draft-dflash --spec-draft-n-max "$OCEANUS_LENGTH"
      --spec-draft-n-min 0 --spec-draft-p-min 0)
FIT+=(--spec-mode dflash --draft-length "$OCEANUS_LENGTH")
```

PowerShell:

```powershell
$OceanusLength = 7
$CMD += @('--spec-type', 'draft-dflash', '--spec-draft-n-max', $OceanusLength,
    '--spec-draft-n-min', '0', '--spec-draft-p-min', '0')
$FIT += @('--spec-mode', 'dflash', '--draft-length', $OceanusLength)
```

Also append the matching Qwen sidecar using the extra-file step below.

</details>

<details>
<summary>DFlash2 + K4V: Qwen only, neural/copied lengths 1-7</summary>

Bash:

```bash
OCEANUS_LENGTH=7
OCEANUS_COPY_LENGTH=7
CMD+=(--spec-type ngram-map-k4v,draft-dflash
      --spec-draft-n-max "$OCEANUS_LENGTH" --spec-draft-n-min 0 --spec-draft-p-min 0
      --spec-ngram-map-k4v-size-n 12 --spec-ngram-map-k4v-size-m "$OCEANUS_COPY_LENGTH"
      --spec-ngram-map-k4v-min-hits 2)
FIT+=(--spec-mode dflash-k4v --draft-length "$OCEANUS_LENGTH"
      --ngram-n 12 --ngram-m "$OCEANUS_COPY_LENGTH" --ngram-min-hits 2)
```

PowerShell:

```powershell
$OceanusLength = 7
$OceanusCopyLength = 7
$CMD += @('--spec-type', 'ngram-map-k4v,draft-dflash',
    '--spec-draft-n-max', $OceanusLength, '--spec-draft-n-min', '0', '--spec-draft-p-min', '0',
    '--spec-ngram-map-k4v-size-n', '12', '--spec-ngram-map-k4v-size-m', $OceanusCopyLength,
    '--spec-ngram-map-k4v-min-hits', '2')
$FIT += @('--spec-mode', 'dflash-k4v', '--draft-length', $OceanusLength,
    '--ngram-n', '12', '--ngram-m', $OceanusCopyLength, '--ngram-min-hits', '2')
```

Also append the matching Qwen sidecar below. N12/M7/H2 is a starting configuration: lookup-key length 12, copied maximum 7, and minimum hits 2. K4V is a CPU token-history lookup, not Q4 KV precision. With images, it looks up only text after the latest image. The target verifies every proposal.

</details>

**Extra file: required for Gemma MTP and both Qwen DFlash2 modes.** Skip this block for target-only and Qwen embedded MTP.

Bash:

```bash
OCEANUS_DRAFT_MODEL='/path/to/matching-assistant-or-DFlash2.gguf'
CMD+=(--model-draft "$OCEANUS_DRAFT_MODEL" --spec-draft-ngl 999)
FIT+=(--model-draft "$OCEANUS_DRAFT_MODEL")
```

PowerShell:

```powershell
$OceanusDraftModel = 'C:\Models\matching-assistant-or-DFlash2.gguf'
$CMD += @('--model-draft', $OceanusDraftModel, '--spec-draft-ngl', '999')
$FIT += @('--model-draft', $OceanusDraftModel)
```

**Choose recurrent rollback storage: `--recurrent-rollback <option>`.** Recurrent speculative rollback requires an explicit choice; there is no default. Select a mode before fitting the arena, and pass the same selection to the server and finder:

| Option | Storage | When to choose it |
| --- | --- | --- |
| `--recurrent-rollback ram` | Full rollback snapshots in system RAM. | VRAM is scarce and you need more space for KV. Host/device transfers add decode cost. |
| `--recurrent-rollback vram` | Full rollback state in VRAM. | VRAM is sufficient and you prioritize rollback speed without host transfers or prefix replay. |
| `--recurrent-rollback compact` | Compact FP32 checkpoints/logs in VRAM. | VRAM is limited, but you want to keep rollback on the GPU. Replay typically has a milder performance cost than RAM transfers. |

Linux/macOS shell (choose `ram`, `vram`, or `compact`):

```bash
read -r -p "Rollback mode (ram/vram/compact): " ROLLBACK_MODE
CMD+=(--recurrent-rollback "$ROLLBACK_MODE")
FIT+=(--recurrent-rollback "$ROLLBACK_MODE")
```

Windows PowerShell:

```powershell
$ROLLBACK_MODE = Read-Host 'Rollback mode (ram/vram/compact)'
$CMD += @('--recurrent-rollback', $ROLLBACK_MODE)
$FIT += @('--recurrent-rollback', $ROLLBACK_MODE)
```

This selects rollback storage; live recurrent state and attention KV keep their normal placement. The recurrent-state footprint grows with draft depth and selected slot count, so refit the arena after choosing a mode. Recorded full-versus-compact recurrent-storage footprints per selected Qwen request are 598.50 versus 318.41 MiB with MTP3, and 1,197.00 versus 331.95 MiB with DFlash7. The fastest choice depends on context, transfers, replay cost, and available KV capacity.

Compact CUDA execution is currently gated to the qualified Linux Release build using NVCC 13.0.88 and `sm120a`; other builds retain native storage. Target-only and Gemma do not use recurrent speculative rollback, so they do not require this selection. Check the observed representation in the finder log. The [rollback qualification ledger](docs/development/compact-recurrent-rollback.md) records the arithmetic contract and hardware limits.

### 5. Choose slots and the context budget

Use one slot for one request, or start with two to four for concurrent clients. The build accepts 1-256 logical slots; actual joint execution depends on batching, model state, context, and arena capacity.

In adaptive multi-slot mode, the context limit caps both one request and the combined histories of a selected group. A 131,072-position budget can hold two roughly 60K histories plus output headroom, but not two 100K histories together. Requests can remain in RAM and execute in smaller groups. Images, generated tokens, and speculative headroom count too.

Bash:

```bash
OCEANUS_SLOTS=2
OCEANUS_CONTEXT=131072
CMD+=(--parallel "$OCEANUS_SLOTS" --ctx-size "$OCEANUS_CONTEXT")
FIT+=(--parallel "$OCEANUS_SLOTS" --context-size "$OCEANUS_CONTEXT")
if (( OCEANUS_SLOTS > 1 )); then
    CMD+=(--kv-unified)
fi
```

PowerShell:

```powershell
$OceanusSlots = 2
$OceanusContext = 131072
$CMD += @('--parallel', $OceanusSlots, '--ctx-size', $OceanusContext)
$FIT += @('--parallel', $OceanusSlots, '--context-size', $OceanusContext)
if ($OceanusSlots -gt 1) {
    $CMD += '--kv-unified'
}
```

The actual server option is **`--kv-unified`**. It is required for multiple adaptive slots; the finder also enables it for its probes automatically.

For the qualified **Gemma multi-slot** configuration, also set **`--ctx-checkpoints 8`** before fitting. This limits recovery snapshots per slot. The four-slot Q3_K_S/Q8V4 text probes start at 8K history and append 64 input tokens per request, with 64 greedy outputs per slot:

| Mode | Completed requests per slot | Final process RSS | Sampled peak RSS |
| --- | ---: | ---: | ---: |
| Target only | 40 | 13.42 GiB | 14.82 GiB |
| MTP3, matching Q8 assistant | 40 | 13.84 GiB | 15.23 GiB |

Both settle at seven retained checkpoints per slot. The [configuration qualification](benchmarks/blackwell-grouped-decode/gemma4-g6-checkpoint-count8-qualified-20261215.json) records the exact ranges and settings; the [count-limit comparison](benchmarks/blackwell-grouped-decode/gemma4-g6-long-session-retention-20261215.json) retains the early diagnostic stop with limit 32. These measurements cover the stated resource workloads. Total host memory also includes canonical KV, model data and temporary work. Keeping fewer older snapshots can require more prefill after an edit.

Bash, for Gemma with multiple slots:

```bash
OCEANUS_CHECKPOINTS=8
CMD+=(--ctx-checkpoints "$OCEANUS_CHECKPOINTS")
FIT+=(--ctx-checkpoints "$OCEANUS_CHECKPOINTS")
```

PowerShell, for Gemma with multiple slots:

```powershell
$OceanusCheckpoints = 8
$CMD += @('--ctx-checkpoints', $OceanusCheckpoints)
$FIT += @('--ctx-checkpoints', $OceanusCheckpoints)
```

The finder and SWE reproduction script accept the same option and record it in their configuration. Omitting it retains the server default. The published four-slot throughput sweeps above retain their original limit of 32; the sustained-retention profile uses 8.

### 6. Fit the selected configuration

All feature choices are now represented in `CMD` and `FIT`. Free the GPU from competing workloads before fitting. The finder clears inherited overrides for its probes; keep them disabled for the final launch too.

**Windows prerequisite:** in NVIDIA Control Panel, open **Manage 3D settings > Program Settings**, add the exact `llama-server.exe` in `$CMD[0]`, and set **CUDA - Sysmem Fallback Policy** to **Prefer No Sysmem Fallback**. Apply this before probe processes start. Configure the server executable, not Python. This lets oversized device allocations fail during fitting instead of silently spilling into system memory; Oceanus's intentional host KV remains available. The finder cannot verify this setting. [NVIDIA instructions](https://nvidia.custhelp.com/app/answers/detail/a_id/5490).

Choose a new output directory, then run `FIT`:

Bash:

```bash
OCEANUS_OUTPUT='./arena-fit'
FIT+=(--output "$OCEANUS_OUTPUT")
"${FIT[@]}"
```

PowerShell:

```powershell
$OceanusOutput = '.\arena-fit'
$FIT += @('--output', $OceanusOutput)
$OceanusFitArgs = @($FIT | Select-Object -Skip 1)
& ($FIT[0]) @OceanusFitArgs
if ($LASTEXITCODE -ne 0) { throw 'Arena fitting did not complete successfully.' }
```

The search finds the maximum arena, subtracts **16 MiB** for CUDA graph instantiation outside the arena, and validates the selected size. `maximum_arena_mib` records the measured ceiling; `arena_mib` and the emitted command use the reduced size. The SWE sweep also applies this reserve once, after prefix qualification. Use `--arena-reserve-mib 0` only when reproducing earlier measurements with zero reserve; an explicit SWE `--arena-mib` is used as supplied. Oversized trial allocations can fail as part of the search. Continue after a successful result; check `max_observed_text_decode_selection` in `result.json` for the intended joint slot count. Long-context validation can take several minutes.

### 7. Append the fitted limits and run CMD

After successful validation, the finder ends with a selected command. For example, this excerpt shows an arena size of **2048 MiB**:

```text
Selected command (posix):
/path/to/llama-server ... --shared-device-memory-mib 2048 ...
```

On Windows the heading is `Selected command (powershell):`. **Copy the number immediately after `--shared-device-memory-mib`.** The same number is saved as `arena_mib` in `result.json`.

Append it to the command you have been building. **Replace 2048 below with the value from your own run**; these example numbers are not recommended arena sizes.

Bash:

```bash
CMD+=(--shared-device-memory-mib 2048)
```

PowerShell:

```powershell
$CMD += @('--shared-device-memory-mib', '2048')
```

**If images are enabled**, also copy the exact `--image-min-tokens` and `--image-max-tokens` values from the selected command. For example:

```text
... --mmproj /path/to/projector.gguf --image-min-tokens 64 --image-max-tokens 256
```

Using the values from your own run, append both limits. Skip this addition for text-only execution.

Bash:

```bash
CMD+=(--image-min-tokens 64 --image-max-tokens 256)
```

PowerShell:

```powershell
$CMD += @('--image-min-tokens', '64', '--image-max-tokens', '256')
```

Your command is now complete. Run it:

Bash:

```bash
"${CMD[@]}"
```

PowerShell:

```powershell
$OceanusServerArgs = @($CMD | Select-Object -Skip 1)
& ($CMD[0]) @OceanusServerArgs
```

The server now starts with your assembled arguments and fitted memory limits. Both examples use localhost port 1249; change it in both initial commands before fitting if needed. Rebuild and refit after changing weights, cache precision, image budgets, drafting, slots, context, or batching.

## How it works

On a midrange graphics card with 10-16 GB of VRAM, fitting a quantized 25-30B dense model is only the first step. Its weights leave limited room for computation and the KV cache, which stores attention history and grows with the conversation. A model can fit at short context yet exhaust VRAM as an agent accumulates messages, code, and tool results.

Oceanus keeps full-attention histories in system RAM and explicitly stages their data into VRAM, while attention computation stays on the GPU. This makes long context practical without requiring the entire KV cache to be GPU-resident. The model weights, minimum workspace, and other device state still need to fit the card; weight quantization and available system RAM matter. The [original project story](https://medium.com/@raymond860909/running-qwen-27b-on-16g-vram-with-full-context-length-building-adaptive-kv-cache-streaming-for-bf1e819116e9) describes the progression from CUDA Unified Memory experiments to explicit streaming.

### 1. Adaptive KV streaming

Full attention reads a layer's growing KV history whenever that layer runs. These accesses are predictable: while the GPU computes one layer, the copy queue can prepare data for a later layer. Oceanus uses that ordering to overlap transfers with useful computation, rather than relying on page faults to discover which data is missing.

The two supported models use the same streaming infrastructure, with different cache topologies:

| Target | Histories handled by full-attention streaming | Other attention state |
| --- | --- | --- |
| Qwen3.8-27B | 16 full-attention layers | 48 recurrent/linear-attention blocks with their own state |
| Gemma 4 31B | 10 full-attention layers | 50 bounded sliding-window attention (SWA) caches, kept resident |

Only the full-attention histories grow with the complete context. Gemma's SWA caches retain their native local windows; they do not acquire a second full-length host history.

#### Where KV lives

The complete encoded full-attention K/V history is authoritative in **pinned system RAM**. It uses the selected KV precision, such as Q8V4. Host address ranges are reserved for the configured histories, while physical backing and registration grow with demand. Device storage is divided into **resident KV**, which stays available across layer visits, and a **shared ring**, which temporarily holds streamed portions. A page contains 256 token positions; its byte size depends on the K/V formats and model geometry.

For four illustrative layers, let `Ri` be layer `i`'s resident prefix and `Si` its streamed suffix:

```text
System RAM: complete histories
  Layer 1  [ R1 | S1 ]
  Layer 2  [ R2 | S2 ]
  Layer 3  [ R3 | S3 ]
  Layer 4  [ R4 | S4 ]

VRAM: KV portion of the arena
  Resident [ R1 | R2 | R3 | R4 ]
  Ring     [ reusable pages for streamed suffixes ]
```

The ring is shared across layers. It does not reserve one full suffix buffer for every layer. New KV rows are published back to the host history; unchanged historical pages do not need a device-to-host copy on every generated token. The diagram below shows how KV data moves between system RAM and VRAM:

```mermaid
flowchart TB
    kv_W["GPU KV producer"] -->|D2H changed rows| kv_H["Pinned host RAM: complete KV history"]
    kv_H -->|H2D| kv_P["Resident pages"]
    kv_H -->|H2D into free pages| kv_R["Shared ring"]
    kv_P --> kv_A["Attention over ordered spans"]
    kv_R --> kv_A
```

H2D means host-to-device and D2H means device-to-host. Attention reads the resident and streamed spans in logical token order, including ring wrap-around. Physical placement does not change which history a query can attend to.

#### Following the ring through three time points

These snapshots illustrate a ring large enough to hold two suffixes. `A` and `B` name reusable regions for this example; they are not permanent per-layer allocations or a fixed double-buffer requirement. Resident prefixes remain in place throughout. Each snapshot shows work that may overlap, not equal-duration time steps.

**Time 1: layer 1 runs after its data is ready.** The initial uploads have supplied S1 and S2. Layer 1 reads R1 plus S1; S2 is available for the next layer.

```text
GPU compute  [ Layer 1 attention: R1 + S1 ]
Ring A       [ S1: being read             ]
Ring B       [ S2: ready                  ]
```

**Time 2: layer 1's last reader finishes.** Its region can now be overwritten. Layer 2 reads R2 plus S2 while the copy queue uploads S3 into region A.

```text
GPU compute  [ Layer 2 attention: R2 + S2 ]
Ring A       [ S3: uploading from RAM     ]
Ring B       [ S2: being read             ]
```

**Time 3: S3 is ready and layer 2 has released its region.** Layer 3 reads R3 plus S3 while region B receives S4. Layer 4 can then use R4 plus S4.

```text
GPU compute  [ Layer 3 attention: R3 + S3 ]
Ring A       [ S3: being read             ]
Ring B       [ S4: uploading from RAM     ]
```

A **ready fence** prevents attention from reading unfinished uploads. A **last-reader fence** prevents a copy from overwriting data still in use. If a transfer has not caught up, attention waits for the required spans; larger histories cannot always hide all PCIe traffic behind computation.

#### How the split adapts

When the history fits in resident storage, streaming is unnecessary. As it grows, the controller can stream selected layers and trade resident pages for a larger ring when prefetch misses its deadlines. More ring space allows earlier uploads, but leaves less history resident and increases transfer volume. The policy balances those costs within the same bounded allocation.

The animation follows resident KV, ring reuse, and repartition as context grows. Its simplified model uses six layers and one token per drawn block; actual streaming pages contain 256 token positions.

<img src="media/adaptive-kv-streaming-animation.gif" alt="Animated KV allocation: resident histories grow, a shared prefetch ring is created, and freed pages load later layers while attention advances." width="540">

Animation from the [project article](https://medium.com/@raymond860909/running-qwen-27b-on-16g-vram-with-full-context-length-building-adaptive-kv-cache-streaming-for-bf1e819116e9).

Decode does not unconditionally reserve two complete streamed tails. The current tail can overlap with a partial next layer, and feedback can enlarge the ring further when needed. The same sizing policy sees the combined per-layer demand of selected slots, described below. Prefetch follows the next actual consumer, including a drafter handoff, rather than always assuming another target layer comes next.

Prefill has a related pipeline. For eligible wide, quantized attention, a bounded 2,048-token FP16 preparation stage reuses KV conversion across query tiles. Two alternating waves of the existing encoded ring let uploads overlap consumption; conversion and attention stay ordered on the compute queue. This preparation storage belongs to prefill scratch and is reclaimed for decode. Attention still covers the required history with the model's masks and ordered reduction path. The [qualification ledger](MULTI_SLOT_PHASE_ARENA_ROADMAP.md) records the scope of numerical and lifecycle checks.

#### Streaming versus stock Unified Memory

![Historical Qwen3.8-27B Q3 XL comparison: prefill and decode throughput with adaptive KV streaming and a phase arena versus stock llama.cpp with Unified Memory.](media/phase-arena-q3-vs-stock-uvm.png)

This target-only comparison from the project article uses an RTX 5070 Ti (16 GB), Qwen3.8-27B `UD-Q3_K_XL`, Q8_0 K / Q4_0 V, and 256 generated tokens per point. Streaming keeps decode throughput steadier once the cache exceeds available VRAM. The plotted adaptive implementation also includes phase-arena reuse, explained next. Stock measurements end at 192 Ki; the adaptive curve continues through 256 Ki.

The [original V1 streaming-only comparison](media/adaptive-kv-stream-v1-comparison.png) and its [measurements](media/adaptive-kv-stream-v1-comparison.csv) are also available. These historical Q3 results are separate from the IQ4 draft measurements in section 3. In these plots, `1 Ki = 1,024` token positions.

### 2. One arena, different phase layouts

Prefill processes many prompt tokens together and needs more graph tensor workspace than a small decode step. Drafting and image encoding also need workspace, but those peaks do not all execute at once. Oceanus lends regions of **one fixed device allocation**, the phase arena, to the active work. Image-bearing groups progress through **vision, prefill, then decode**; text-only groups skip vision.

**During vision**, the matching `--mmproj` projector and encoder workspace borrow arena space:

```text
Same arena, vision layout (schematic)
[ projector weights | encoder workspace | protected persistent state ]
```

Full-attention histories remain in system RAM, and protected regions such as Gemma's SWA caches remain intact. The encoder produces image embeddings in prompt order. Once encoding finishes, the projector weights and encoder workspace release their grants; the embeddings are retained for text prefill.

**During prefill**, the text layout is restored and prompt tokens, including the image embeddings, are processed with a larger compute workspace:

```text
Same arena, prefill layout (schematic)
[ larger prefill workspace | resident KV | ring | persistent state ]
```

**After the prefill-to-decode handoff**, unneeded workspace becomes available to the KV working set:

```text
Same arena, decode layout (schematic)
[ workspace | larger resident KV grant | ring | persistent state ]
```

The bars are not to scale. The KV grant includes both resident storage and the ring, whose split remains adaptive. Persistent regions, such as Gemma's SWA caches, are protected across handoffs. Complete full-attention histories remain in RAM, so a new device layout can refill them without recomputing the prompt.

| Allocation | Placement and reuse |
| --- | --- |
| Target weights and separate assistant/sidecar weights | Outside the arena; loaded models reduce how large an arena fits |
| Target prefill, target verification, and draft tensor workspace | Successive grants from the shared arena |
| Resident full-attention KV and shared ring | Use the active phase's admitted KV grant |
| Gemma SWA and bounded model-specific state | Protected or explicitly preserved across layout changes |
| Vision projector weights and controlled encoder workspace | Borrow arena regions for image encoding, then release them |
| Complete full-attention histories and K4V token lookup | System RAM |
| Driver/library bookkeeping and other native allocations | Accounted separately; the arena is not the total process footprint |

A handoff waits for affected readers and copies, preserves pending state, retires old device bindings, and installs the new layout before execution resumes. Reusing a device address does not make an old tensor view valid.

Image dimensions and batching affect the projector and encoder grants, so enabling vision requires fitting that configuration even though its temporary allocations are reused by later phases. See the [vision capacity guide](docs/multimodal/vision-capacity.md).

### 3. Drafting on the same streaming infrastructure

Speculative decoding proposes several tokens, then asks the target to verify a block. Accepted proposals reduce the number of expensive target passes per output token. The target remains responsible for verification; speed depends on proposal acceptance, draft cost, and the memory left for target KV.

The three draft paths have different history requirements:

| Drafter | KV source | How it shares memory |
| --- | --- | --- |
| Qwen embedded MTP | Its own full-length auxiliary KV history | Host-backed history, resident pages, and the same shared ring as the target |
| Gemma MTP assistant | Read-only views of the target's local and full-attention KV | No independent assistant KV history or KV catch-up |
| Qwen DFlash2 | A bounded 2,048-position draft window plus execution headroom, using target features | Bounded draft KV and workspace participate in arena ownership |

#### Qwen MTP: retain draft KV across predictions

Qwen's embedded MTP attention block has the same KV geometry and encoding as the target's full-attention layers. The common placement policy accounts for it as a **17th KV layer**, with its own host history. When the existing resident quota permits, the implementation prioritizes keeping this repeatedly read prediction cache resident. Otherwise, its nonresident suffix uses the ring.

The following snapshots show a round where an MTP suffix must be streamed. They describe successive uses of the same storage; they do not add another arena.

**Time 1: prepare the drafter.** After the last target readers release the required storage, MTP borrows workspace, obtains its resident prefix and streamed suffix, and catches up on verified target inputs.

```text
Resident KV  [ target prefixes | MTP prefix                 ]
Shared ring  [ MTP suffix: uploaded and ready               ]
Workspace    [ MTP catch-up on verified target inputs       ]
```

**Time 2: propose several tokens.** Sequential MTP predictions reuse the same valid KV spans. Newly written tail rows update the draft history; the unchanged suffix is not uploaded again for each candidate.

```text
Resident KV  [ target prefixes | MTP prefix                 ]
Shared ring  [ retained MTP suffix, with updated tail rows   ]
Workspace    [ MTP prediction 1, then 2, then 3              ]
```

**Time 3: hand storage back to the target.** After MTP's final reader, the ring can carry target suffixes again and the target verifies the candidate block. Prefetch may begin earlier wherever the ownership and readiness dependencies allow it.

```text
Resident KV  [ target prefixes | MTP prefix                 ]
Shared ring  [ target suffixes, refilled as layers advance   ]
Workspace    [ target verification of anchor and candidates ]
```

The accepted prefix is committed. A rejection also restores the matching recurrent state and truncates or replays the provisional suffix; changing KV length alone would be insufficient. Choose rollback storage explicitly with `--recurrent-rollback ram`, `vram`, or `compact`. With `--recurrent-rollback ram`, host-backed candidates and bounded device staging reduce their VRAM footprint at the cost of transfers. Workspace, draft weights, active state, and transfers still cost memory and time. See [MTP design and qualification](MTP_ADAPTIVE_KV_ROADMAP.md).

#### Gemma MTP: borrow the target's KV

Gemma's matching four-block assistant reads the target's final local and full-attention sources. The target is the KV writer; the assistant does not append a separate history. The assistant reads these target-owned sources:

```mermaid
flowchart LR
    gemma_T["Gemma target"] --> gemma_S["Persistent native SWA in arena"]
    gemma_T --> gemma_H["Authoritative full KV in host RAM"]
    gemma_H --> gemma_R["Resident pages and shared ring"]
    gemma_S --> gemma_D["Read-only MTP assistant"]
    gemma_R --> gemma_D
```

Full-attention source data can arrive in bounded waves when it cannot fit at once. Loaded spans are reused across predictions only while their source, generation, and logical coverage remain valid. The assistant and target verification take turns using workspace; the separate assistant weights remain loaded outside the arena.

#### DFlash2 and optional CPU K4V

DFlash2 consumes target features and maintains a bounded draft window, rather than another full-context cache. Its sidecar weights remain outside the arena. With K4V enabled, a token-history lookup in RAM can provide a continuation before neural prediction is attempted:

```mermaid
flowchart LR
    dflash_H["Committed token history"] --> dflash_K{"Usable K4V continuation?"}
    dflash_K -->|Hit| dflash_B["Candidate tokens"]
    dflash_K -->|Miss or empty| dflash_D["DFlash2 prediction"]
    dflash_F["Retained target features"] --> dflash_D
    dflash_D --> dflash_B
    dflash_B --> dflash_V["Target verification"]
```

Commit and recovery follow target verification. A K4V hit skips neural prediction, but the target still verifies the proposal, required DFlash feature history is maintained for fallback, and the sidecar stays loaded. Rejected candidates are discarded and state is restored to the accepted prefix. K4V adds a host token lookup, not another GPU KV history, and is unrelated to Q4 KV precision. See the [DFlash2 + K4V guide](docs/development/dflash2-k4v.md).

#### Single-slot drafting performance

These recorded single-slot sweeps show how drafting changes prefill and decode throughput on an RTX 5070 Ti (16 GB), using Q8_0 K / Q4_0 V and 256 generated tokens per request. Each configuration uses its own fitted maximum arena. The horizontal axes show configured context capacity, including room for generation.

**Qwen3.8-27B, IQ4_XS weights:** target-only, MTP with three proposals, and DFlash2 with three or seven proposals.

![Qwen3.8-27B IQ4_XS: single-slot prefill and decode throughput for target-only, MTP3, DFlash2 with three proposals, and DFlash2 with seven proposals; stock UVM is shown through 128 Ki.](media/adaptive-kv-four-mode-throughput.png)

At 128 Ki, this sweep measured 26.1 tokens/s target-only, 59.7 with MTP3, and 47.0 with DFlash2 at seven proposals. All four adaptive curves continue through 256 Ki. The gray stock-UVM curve is a separate target-only control ending at 128 Ki. [Adaptive measurements](media/adaptive-kv-four-mode-comparison.csv) / [stock-UVM measurements](media/stock-uvm-iq4-throughput.csv).

**Gemma 4 31B, Q3_K_M weights and matching Q8_0 MTP assistant:** target-only and MTP with one, two, or three proposals.

![Gemma 4 31B: single-slot prefill and decode throughput, with target-only and MTP1/2 through 120 Ki and a separate MTP3 sweep through 256 Ki.](media/gemma4-256ki-throughput.png)

Target-only and MTP1/2 retain their measured 120 Ki endpoints. MTP3 comes from a separate revision with the D512 attention pipeline improvement and extends through 256 Ki, where it measured 7.8 tokens/s. The different revisions mean this is not a controlled measurement of draft length alone. [Measurements](media/gemma4-256ki-throughput.csv) / [measurement profiles](media/gemma4-256ki-throughput.json).

These are workload-specific reference measurements, rather than reruns of the current multi-slot implementation. Draft acceptance, weight encoding, and the KV budget available after loading the drafter all affect speed. See the [performance report](docs/development/adaptive-kv-performance.md) for methods and additional configurations.

### 4. Multi-slot aggregation

V3 extends the memory policy from one request's per-layer KV demand to the **combined demand of selected independent requests**. Model weights and the arena are shared. Each slot retains its own authoritative host histories, token positions, attention masks, speculative state, and output stream.

#### What is aggregated

For each attention layer, the mapping packs the selected slots' page-padded live KV ranges into an aggregate storage view. The resident/ring controller sizes that working set without treating every slot as another copy of the model's layers. Source-aware views retain ownership, so a query from slot A reads A's history and a query from slot B reads B's history.

For example, take three histories of 8K, 16K, and 24K tokens. Suppose this layer receives a 24K resident quota. A proportional page allocation gives resident prefixes of 4K, 8K, and 12K. RAM still contains each complete history:

```text
System RAM, independent histories for one attention layer
  Slot A  [ resident prefix:  4K | streamed suffix:  4K ]
  Slot B  [ resident prefix:  8K | streamed suffix:  8K ]
  Slot C  [ resident prefix: 12K | streamed suffix: 12K ]
```

If the ring can hold the full 24K combined suffix, the corresponding device working set can be represented as:

```text
VRAM, aggregate view for this layer
  Resident [ A: 4K | B: 8K | C: 12K ]  = 24K
  Ring     [ A: 4K | B: 8K | C: 12K ]  = 24K
```

Here `1K = 1,024` token positions. These are schematic token ranges; actual K/V planes, page padding, alignment, and ring wrap determine byte addresses. A smaller ring serves bounded waves. After the final readers release a range, its ring pages can carry another layer's data.

The controller uses the sum of page-padded live extents, rather than reserving a ring for every request. A slot's logical generation headroom is a scheduler allowance; it does not require an equally sized empty gap between live histories in VRAM. Packing does not create a concatenated host history or allow attention across requests.

#### How prefill and decode execute

Compatible prefill chunks from different slots are packed into the same native batch. The GPU processes their token rows through batched operations, with sequence-specific positions and masks. With a 256-token microbatch budget, two eligible slots can contribute 128 tokens each. Their total prompt lengths can differ; completed chunks are preserved as later chunks are scheduled.

During decode, the target processes query rows from the selected slots together. The shared transport prepares their combined per-layer KV working set, while attention views keep each request's readable ranges separate. Proposal lengths can differ by slot, so aggregate throughput depends on both useful batching and the amount of KV that must move. It is not the single-slot rate multiplied by the slot count.

#### Direct page attention in V3.2

During batched decode, an attention layer processes query tokens from the selected slots together. Direct page attention builds a small lookup map from the original history positions to their resident or ring pages. Once the required uploads have completed and those pages are protected from reuse, the attention kernel follows this map and loads/dequantizes KV directly where it lives. One larger attention compute launch covers the operation's selected query rows and history, followed by the native result-combination step. Avoiding gather copies and repeated small launches gives the GPU more work at once.

```text
Direct page attention, inside one layer:
  Make required resident/ring pages ready and hold them
    -> map history positions to those pages
    -> one attention compute launch for the selected slots
    -> combine results, then release ring pages for reuse
```

The native streaming fallback works through smaller ready KV chunks. Fragments that do not match the kernel's contiguous input layout are gathered into temporary storage, and partial attention resumes across successive chunks. Its launch count depends on the KV layout and available chunks.

```text
Native streaming fallback, for the same attention operation:
  Ready KV chunk -> gather fragments if needed -> partial attention
  Next KV chunk  -> gather fragments if needed -> resume attention
  ...            -> combine results
```

The original positions, per-request masks, attention arithmetic and reduction order stay intact. A query from slot A still reads only A's history. Historical KV still streams from RAM when needed; this optimization removes intermediate GPU copies and launch fragmentation.

The path supports Q8V8, Q8V4, and Q4V4 with compatible 256-element-head CUDA attention. Each format's kernels are prepared before arena sizing, and the lookup map reuses existing arena staging space. If the required pages cannot all be held ready or the kernel is incompatible, the reader uses bounded native execution. A cached single-slot continuation can also benefit when earlier parallel work left its attention layout fragmented; a contiguous single-slot history keeps its normal path.

#### Gemma full and local attention

The qualified Gemma Q8V4 path follows each layer's native geometry. Full-attention layers use 512-element K/V heads with eight query heads per KV head. Their page kernel handles the original query tiles and block partitions, including small-query MMA tiles. A large tile uses 512 physical threads: one 256-thread group loads data, while another computes attention with a larger register budget. The original accumulation order and logical continuation state remain intact.

Local-attention layers use 256-element heads and bounded device storage. Compatible three- to sixteen-query operations load encoded KV directly from that allocation and keep the native mask and MMA geometry. This removes the intermediate FP16 projections without constructing a page map for an already bounded buffer. Small vector queries, wider C32 tiles and incompatible formats keep their native path.

Gemma's MTP assistant reads committed target-owned KV. The transport prepares that declared layer as a frozen read, preserving source generations, producer fences and reader retirement. It uses the existing resident/ring arena and does not add an assistant history or a second KV bank. [Native byte, lifetime, model and sanitizer evidence](docs/development/gemma4-grouped-decode-progress.md) distinguishes qualified acceleration from native fallback and unmeasured configurations.

#### Context budgets and reselection

The selected slots' combined histories and reserved generation headroom must fit `--ctx-size`; their execution must also fit the arena and native batch limits. Each request retains its own context limit. Unused context capacity is divided into logical growth allowances for the current selection.

When a slot exhausts its reserved growth allowance, or a selected request finishes or is cancelled, the scheduler re-evaluates the selection. It chooses a fitting subset of the current group with room to progress; growth can reduce how many slots fit. Unfinished slots left out are **parked**, with their histories and state preserved in RAM, and can resume at a later reselection. Parking neither discards history nor finishes a response.

#### Phase scheduling and new arrivals

The scheduler forms a **request group** and serves its work through ordered phases: **image encoding, prefill, then decode**. Arena space is reused at the phase boundaries; image encoding is skipped for text-only groups. A phase finishes its current work before the next begins, rather than switching on a timer.

| Phase | Execution and admission |
| --- | --- |
| Image encoding | Prepare the current group's images before text prefill, using the shared arena. |
| Prefill | Batch tokens from compatible slots within the microbatch budget. A compatible text request in a spare slot can join at a completed microbatch boundary if resources admit it, preserving work already completed. New requests requiring image encoding wait for the next group. |
| Decode | Batch the selected, prepared slots using the aggregate KV layout. New requests wait for the next group; they do not join when a slot becomes free. Already-prepared members parked by selection can resume at a decode reselection boundary. |

For example, if B arrives while A is prefilling, the scheduler can admit B at the next safe boundary and batch subsequent prefill chunks from both. Decode begins after the group's prefill work finishes. If B arrives after decode has started, it waits for the next request group.

Decode reselection changes the active subset within the current group without returning to prefill. Once all group members finish or are cancelled, the scheduler admits the next waiting group. Configuring more slots therefore increases the available concurrency, while context, workspace, and transfer costs determine how many actually execute together.
