"""Render the E6 strong-scaling figure and per-rank timings from a local report."""

import argparse
import json
import math
from pathlib import Path

import pandas as pd


def tables(report: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep per-rank timings separate from sums of per-round critical paths."""
    if report.get("scope") != "E6" or report.get("status") != "PASS":
        raise ValueError("Expected a completed E6 report")
    cases = report["cases"]
    base = cases["scale-1"]
    rows, ranks = [], []
    for n in (1, 2, 4):
        key = f"scale-{n}"
        case = cases[key]
        if (case["scope"] != "independent_grpo_rounds" or case["world_size"] != n
                or case["measured_rounds"] != base["measured_rounds"] or case["measured_rounds"] < 20
                or case["workload_sha256"] != base["workload_sha256"]
                or case["generated_tokens"] != base["generated_tokens"]
                or sorted(r["rank"] for r in case["ranks"]) != list(range(n))):
            raise ValueError(f"Non-comparable workload or missing workers in {key}")
        tokens = case["generated_tokens"]
        if tokens <= 0 or not 0 < case["generate_s"] <= case["wall_s"] < math.inf:
            raise ValueError(f"Invalid timing or token count in {key}")
        speedup = base["wall_s"] / case["wall_s"]
        metrics = dict(rollout_tokens_per_second=tokens / case["generate_s"],
                       e2e_tokens_per_second=tokens / case["wall_s"],
                       speedup=speedup, parallel_efficiency=speedup / n)
        if not all(math.isclose(case[k], v, rel_tol=1e-8) for k, v in metrics.items()):
            raise ValueError(f"Inconsistent rates in {key}")
        rows.append(dict(gpus=n, **metrics))
        for rank in case["ranks"]:
            if not 0 < rank["peak_mem_allocated"] <= rank["peak_mem_reserved"] <= rank["capacity"]:
                raise ValueError(f"Invalid peak memory in {key}")
            ranks.append(dict(run_id=report["run_id"], gpus=n, rank=rank["rank"], gpu=rank["gpu"],
                              **rank["measured_seconds"], allocated_gib=rank["peak_mem_allocated"] / 2**30,
                              reserved_gib=rank["peak_mem_reserved"] / 2**30))
    detail = pd.DataFrame(ranks)
    peaks = detail.groupby("gpus")[["allocated_gib", "reserved_gib"]].max()
    return pd.DataFrame(rows).join(peaks, on="gpus"), detail


def render(source: Path, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = json.loads(source.read_bytes())
    data, detail = tables(report)
    output.mkdir(parents=True, exist_ok=True)
    detail.to_csv(output / "profile_ranks.csv", index=False)
    data.to_csv(output / "profile_scaling.csv", index=False)
    base = report["cases"]["scale-1"]
    ink, quiet, accent = "#142D41", "#486173", "#007D78"
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    fig.subplots_adjust(left=.095, right=.965, top=.64, bottom=.21, wspace=.32)
    fig.text(.055, .915, "EFFICIENT-R1    /    E6     •     " + report["model"].split("/")[-1],
             color=accent, weight="bold", fontsize=11)
    fig.text(.055, .81, f"GRPO strong scaling on {detail.gpu.iloc[0]}", color=ink,
             fontsize=22, weight="bold")
    fig.text(.055, .748, f"{base['measured_rounds']} timed rounds     /     "
             f"{base['generated_tokens']:,} generated tokens     /     "
             f"{base['steps']} optimizer steps     /     M1 reset each round", color=quiet, fontsize=11)
    panels = [("Global throughput  ·  tokens/s", "rollout_tokens_per_second", "e2e_tokens_per_second",
               "Generation only", "End to end"),
              ("Peak per GPU  ·  GiB", "reserved_gib", "allocated_gib", "Reserved", "Allocated")]
    for ax, (title, first, second, left, right) in zip(axes, panels):
        ax.set_title(title, color=ink, loc="left", size=13, weight="bold", pad=14)
        for j, (field, name, color) in enumerate(((first, left, "#A3C6DA"), (second, right, accent))):
            bars = ax.bar(data.index + (j-.5)*.36, data[field], width=.33, label=name, color=color)
            ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=10, color=ink)
        ax.set_ylim(0, data[first].max() * 1.22)
        ax.set_xticks(data.index, ["1 GPU", "2 GPUs", "4 GPUs"])
        ax.tick_params(length=0, pad=7, colors=quiet)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DEE7EC", linewidth=.8)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -.12), frameon=False, ncol=2, labelcolor=quiet)
    four = data.iloc[-1]
    fig.text(.055, .035, f"4 GPUs vs 1 GPU     /     {four.speedup:.2f}× end-to-end speedup     /     "
             f"{four.parallel_efficiency:.1%} parallel efficiency", color=ink, fontsize=11, weight="bold")
    fig.savefig(output / "profile_scaling.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    render(args.report, args.output_dir)
