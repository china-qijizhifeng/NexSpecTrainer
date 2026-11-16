"""Plot pooled native AL and HTTP throughput from the audited DeNovo report."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output path without suffix")
    args = parser.parse_args()
    report = json.loads(args.analysis.read_text())
    bins = report["context_bins_8k"]["bins"]
    if not report["all_variants_same_allocation"]:
        raise ValueError("throughput comparison requires a shared allocation")
    populated = [row for row in bins if row["variants"]["target"]["requests"]]
    if any(len({v["requests"] for v in row["variants"].values()}) != 1 for row in populated):
        raise ValueError("variant populations differ")
    labels = [f"{row['lower'] // 1024}\u2013{row['upper'] // 1024}K\nn={row['variants']['target']['requests']}"
              for row in populated]
    x = np.arange(len(populated))
    colors = dict(target="#64748b", dspark="#2563eb", hybrid="#e87524")
    names = dict(target="Target", dspark="DSPARK", hybrid="Hybrid")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "savefig.facecolor": "white"})
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.05]})
    for variant, offset in (("dspark", -0.19), ("hybrid", 0.19)):
        values = [row["variants"][variant]["al"]["value"] for row in populated]
        axes[0].bar(x + offset, [v if v is not None else np.nan for v in values],
                    width=0.36, label=names[variant], color=colors[variant])
    axes[0].set_ylabel("Output tokens / verify cycle (AL)")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=False, ncols=2)
    for variant in ("target", "dspark", "hybrid"):
        values = [row["variants"][variant]["output_tokens_per_http_second"] for row in populated]
        axes[1].plot(x, values, marker="o", markersize=5, linewidth=1.8,
                     color=colors[variant], label=names[variant])
    axes[1].set_ylabel("Output tokens / HTTP second")
    axes[1].set_ylim(bottom=0)
    axes[1].legend(frameon=False, ncols=3)
    axes[1].set_xticks(x, labels)
    axes[1].set_xlabel("Actual context bin (1K = 1024 tokens)", labelpad=12)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
    count = report["variants"]["target"]["requests"]
    fig.suptitle(f"DeNovoSWE validation: {count} frozen prefixes, native V4.1 on 8 H200",
                 x=0.08, ha="left", fontsize=15, fontweight="bold")
    equality = report["comparisons"]["dspark-vs-hybrid"]
    note = (f"T=0, concurrency=1, output budget=512. HTTP timing includes full prefill. "
            f"DSPARK/Hybrid exact outputs: {equality['equal_requests']}/{equality['total_requests']}.\n"
            "Descriptive measurements; early bins contain fewer trajectories. Final bin samples are near 64K.")
    fig.text(0.08, 0.015, note, fontsize=9, color="#475569", va="bottom")
    fig.tight_layout(rect=(0.015, 0.085, 0.995, 0.95))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".svg"):
        fig.savefig(args.output.with_suffix(suffix), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
