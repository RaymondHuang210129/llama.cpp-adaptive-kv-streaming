#!/usr/bin/env python3
"""Redraw the archived Gemma grouped-decode views from their committed CSV."""

import argparse
import csv
import logging
import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.layout_engine import ConstrainedLayoutEngine

matplotlib.use("Agg")
logging.basicConfig(level=logging.INFO, format="%(message)s")

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, default=ROOT / "benchmarks/blackwell-grouped-decode/gemma4-g6-release-scaling-20261215.csv")
parser.add_argument("--output", type=Path, default=Path("gemma-plots"))
args = parser.parse_args()
with args.data.open(newline="") as source:
    rows = list(csv.DictReader(source))
seen = set()
for row in rows:
    mode, slots, history = row["mode"], int(row["slots"]), int(row["history_tokens_each"])
    identity = (mode, slots, history)
    if mode not in ("target", "mtp") or slots not in (1, 2, 3, 4) or history <= 0 or identity in seen:
        raise ValueError("invalid or repeated mode/slot/history sample")
    seen.add(identity)
    if int(row["aggregate_context_tokens"]) != slots * history or int(row["ctx_checkpoints"]) != 32:
        raise ValueError("archived context or checkpoint identity mismatch")
    for key in ("aggregate_decode_tps", "serial_per_request_tps", "serial_aggregate_tps"):
        value = float(row[key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError("invalid throughput: " + key)
    for key in ("draft_acceptance", "serial_per_request_draft_acceptance", "serial_aggregate_draft_acceptance"):
        if mode == "mtp" and not 0 <= float(row[key]) <= 1:
            raise ValueError("invalid draft acceptance: " + key)
if {(row["mode"], int(row["slots"])) for row in rows} != {(mode, slots) for mode in ("target", "mtp") for slots in (1, 2, 3, 4)}:
    raise ValueError("missing archived mode/slot curve")
args.output.mkdir(parents=True, exist_ok=True)
colors = ["#1f77b4", "#d87916", "#2d9646", "#9455b6"]
figures = []
for mode, title in (("target", "Target only"), ("mtp", "MTP3")):
    for view in ("aggregate", "per-request"):
        fig, (ax, accept) = plt.subplots(2, 1, figsize=(11, 7.3), sharex=True,
                                         gridspec_kw={"height_ratios": [3, 1]}, layout="constrained")
        for slots, color in zip(range(1, 5), colors):
            group = sorted((row for row in rows if row["mode"] == mode and int(row["slots"]) == slots),
                           key=lambda row: int(row["history_tokens_each"]))
            context_key = "aggregate_context_tokens" if view == "aggregate" else "history_tokens_each"
            x = [int(row[context_key]) / 1024 for row in group]
            y = [float(row["aggregate_decode_tps"]) for row in group]
            base = "serial_aggregate" if view == "aggregate" else "serial_per_request"
            ax.plot(x, y, marker="o", markersize=3.5, color=color,
                    label=f"{slots} selected slot" + ("s" if slots > 1 else ""))
            if slots > 1:
                ax.plot(x, [float(row[base + "_tps"]) for row in group], ls="--", color=color,
                        alpha=.45, lw=1, label=f"{slots}-request serial cohort mean")
            if mode == "mtp":
                accept.plot(x, [float(row["draft_acceptance"]) for row in group], color=color, marker="o", markersize=3)
                if slots > 1:
                    accept.plot(x, [float(row[base + "_draft_acceptance"]) for row in group], color=color, ls="--", alpha=.45)
        ax.set_title(f"Gemma 4 31B Q3_K_S / Q8V4 / {title}: recorded SWE throughput")
        ax.set_ylabel("Combined decode tokens/s")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8, ncol=2)
        accept.set_ylabel("Draft acceptance")
        accept.set_ylim(0, 1)
        accept.grid(alpha=.2)
        if mode == "target":
            accept.text(.5, .5, "Target only: no draft proposals", ha="center", va="center", transform=accept.transAxes)
        accept.set_xlabel(("Aggregate selected history" if view == "aggregate" else "History per request") + " (Ki tokens)")
        engine = fig.get_layout_engine()
        assert isinstance(engine, ConstrainedLayoutEngine)
        engine.set(rect=(0, .075, 1, .925))
        note = ("Greedy, 512 outputs/request; decode window 32-480. Count 32. Historical 1-3-slot + separate atomic 4-slot episode.\n"
                "Runtimes/arenas retained as measured; profiler-isolation caveat applies. Count-8 resource tests are separate.")
        fig.text(.02, .015, note, fontsize=8)
        for extension in ("png", "svg"):
            path = args.output / f"gemma4-grouped-{mode}-{view}-context.{extension}"
            fig.savefig(path, dpi=160)
            if extension == "svg":
                path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
            figures.append(str(path))
        plt.close(fig)
logging.info("Wrote %d archived PNG/SVG views to %s", len(figures), args.output)
