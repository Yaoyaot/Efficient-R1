"""Render main-v1 tables and figures offline on the analysis machine."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from scripts.plot_profile import render as profile

PROFILE_SHA = "9755a17cd7b9d18e9983860bb9f8e1911604b6fa3def40c9d6441a103ff60ec8"
COLORS = {"s0": "#365677", "s1": "#995098", "s2": "#bb681d", "s3": "#007b71"}


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def style(key):
    method, seed = key.split("-s")
    return dict(color=COLORS[method], ls="-" if seed == "123" else "--", label=key.upper())


def training_figures(arms: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for title, fields in [
        ("01_budget", [("accuracy", "Fixed validation subset · greedy accuracy"), ("reward", "Train reward")]),
        ("04_optimization", [("entropy", "Entropy"), ("kl_ref_k3", "Reference KL · k3"),
                             ("kl_old_new", "Old / new log-ratio"), ("clip_fraction", "Clip fraction"),
                             ("length", "Tokens / completion"), ("truncation", "Truncation rate")]),
    ]:
        fig, axes = plt.subplots(len(fields)//2, 2, figsize=(12, 3.4 * (len(fields)//2)), layout="constrained")
        for ax, (field, label) in zip(axes.flat, fields):
            for key, data in arms.items():
                if field == "accuracy":
                    xs, ys = zip(*data["subset_greedy_curve"])
                else:
                    xs, ys = zip(*[(x["tokens"], x[field]) for x in data["curve"]])
                ax.plot([x / 1000 for x in xs], ys, marker=".", **style(key))
            ax.set(title=label, xlabel="Generated training tokens (thousands)")
        axes.flat[0].legend(fontsize=8, ncol=2)
        save(fig, out / f"{title}.png")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for ax, (name, title) in zip(axes, [("mixed_per_million", "Mixed groups / 1M tokens"),
                                         ("zero_variance_rate", "Zero reward variance · fraction"),
                                         ("discarded_tokens", "Discarded tokens")]):
        ax.barh(list(arms), [a[name] for a in arms.values()], color=[style(k)["color"] for k in arms])
        ax.set_title(title)
    save(fig, out / "02_sampling.png")
    fig, (ax, cal) = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    coverage = pd.DataFrame({key: {k: x["coverage"] for k, x in data["bins"].items()}
                             for key, data in arms.items()}).sort_index()
    img = ax.imshow(coverage, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(coverage.columns)), coverage.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(coverage.index)), coverage.index)
    ax.set_title("Unique training prompts / bin size")
    fig.colorbar(img, ax=ax, shrink=.6)
    cal.plot([0, 1], [0, 1], ":", color="gray")
    for key, arm in arms.items():
        cells = arm["calibration"]
        if cells:
            cal.plot([x["predicted"] for x in cells], [x["observed"] for x in cells], marker="o", **style(key))
    cal.set(title="Calibration on selected groups", xlabel="Mean predicted success",
            ylabel="Observed success", xlim=(0, 1), ylim=(0, 1))
    cal.legend()
    save(fig, out / "03_coverage.png")


def render(report: dict, e6: Path, output: Path) -> None:
    if (report["scope"] != "final-main-v1" or report["status"] != "PASS" or report["question_runs"] != 15676
            or sha256(e6.read_bytes()).hexdigest() != PROFILE_SHA):
        raise ValueError("Expected complete main-v1 and frozen E6 profile")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.axisbelow": True, "grid.alpha": .18})
    for task, arms in report["training"].items():
        training_figures(arms, output / task)
    profile(e6, output / "05_scaling")
    pairs, rows, cases, summaries = [], [], [], []
    results = report["results"]
    fig, axes = plt.subplots(len(results), 2, figsize=(12, 3.7 * len(results)), layout="constrained")
    for (split, data), (acc, delta) in zip(results.items(), axes):
        cases.extend(dict(split=split, **case) for case in data["review"]["cases"])
        for method, metrics in data["by_method"].items():
            summaries.extend(dict(split=split, method=method, metric=k, **v) for k, v in metrics.items())
        for key, arm in data["methods"].items():
            g, s = arm["greedy"], arm["sampled"]
            lo, hi = g["question_ci95"]
            rows.append(dict(split=split, arm=key, n=arm["questions"], accuracy=g["accuracy"], lo=lo, hi=hi,
                             pass_at_1=s["pass_at_1"], pass_at_4=s["pass_at_4"], greedy_format=g["format_rate"],
                             sampled_format=s["format_rate"], greedy_truncated=g["length_limit_rate"],
                             sampled_truncated=s["length_limit_rate"]))
            acc.plot([lo, hi], [key, key], color=style(key)["color"])
            acc.scatter(g["accuracy"], key, color=style(key)["color"])
        for seed, pair in data["paired_greedy"].items():
            lo, hi = pair["question_ci95"]
            pairs.append(dict(split=split, seed=seed, delta=pair["s3_minus_s0"], lo=lo, hi=hi,
                              s0_only=pair["s0_only"], s3_only=pair["s3_only"], uncertain=data["uncertain"]))
            delta.plot([100*lo, 100*hi], [seed, seed], color=COLORS["s3"])
            delta.scatter(100 * pair["s3_minus_s0"], seed, color=COLORS["s3"])
        delta.axvline(0, color="gray", ls=":")
        delta.margins(y=.5)
        acc.set_title(f"{split} · greedy accuracy")
        delta.set_title("S3 − S0 · percentage points, paired 95% CI")
    fig.suptitle("Question bootstrap within each training seed · 2,000 draws")
    save(fig, output / "06_final.png")
    for name, records in (("metrics", rows), ("paired", pairs), ("seed_summary", summaries), ("07_review", cases)):
        pd.DataFrame(records).to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    if len(cases) < 20:
        raise ValueError("Fewer than 20 distinct review cases. Report the gap.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    render(json.loads(args.summary.read_bytes()), args.profile, args.output_dir)
