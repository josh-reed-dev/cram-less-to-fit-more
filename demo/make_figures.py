"""Draw the README's static figures from the exported training results.

Usage:
    pip install matplotlib
    python demo/make_figures.py                      # reads docs/results.json, writes figures/*.png

One set of three figures is drawn for each (model size, beta) pair in the results, so re-running it
after the `full` grid adds the skewed-data and bigger-model figures automatically:

    figures/cliff_<size>_b<beta>.png     facts answered correctly vs facts in the training set
    figures/alpha_<size>_b<beta>.png     how the selection ratio alpha changes the result, per data size
    figures/curves_<size>_b<beta>.png    learning curves at the largest data size

"Correct" is the paper's expected count (sum of e^-loss over the facts), the same number the README tables use.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
COLORS = {"full": "#444444", "random": "#999999", "lossh": "#1f77b4", "losshf": "#d62728"}
LABELS = {"full": "Full data", "random": "Random prune", "lossh": "LossH", "losshf": "LossHF"}


def load(path):
    runs = json.loads(Path(path).read_text())["runs"]
    groups = defaultdict(list)
    for r in runs:
        groups[(r["size"], r["beta"])].append(r)
    return groups


def best(runs, method, n):
    """The best-alpha run of a method at one data size, or None."""
    cands = [r for r in runs if r["method"] == method and r["n_facts"] == n]
    return max(cands, key=lambda r: r["expected_correct"], default=None)


def fig_cliff(runs, title, out):
    cap = runs[0]["capacity_facts"]
    ns = sorted({r["n_facts"] for r in runs})
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in ["full", "random", "lossh", "losshf"]:
        pts = [(n, b) for n in ns if (b := best(runs, m, n))]
        if not pts:
            continue
        alphas = {r["alpha"] for r in runs if r["method"] == m}
        label = LABELS[m] + (f" (α = {alphas.pop():g})" if len(alphas) == 1 else " (best α)")
        ax.plot([n for n, _ in pts], [b["expected_correct"] for _, b in pts], "o-", color=COLORS[m], label=label)
    ax.axhline(cap, ls="--", color="black", lw=1, label=f"Capacity ≈ {cap:,.0f} facts")
    ax.plot([ns[0], cap], [ns[0], cap], ":", color="gray", lw=1, label="All facts correct (y = x)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns, [f"{n:,}\n({n / cap:.1f}× cap)" for n in ns])
    ax.set_xlabel("Facts in the training set")
    ax.set_ylabel("Facts answered correctly")
    ax.set_title(f"Facts recalled as the data outgrows the model\n{title}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_alpha(runs, title, out):
    cap = runs[0]["capacity_facts"]
    ns = sorted({r["n_facts"] for r in runs})
    fig, axes = plt.subplots(1, len(ns), figsize=(3.2 * len(ns), 3.6), sharey=True)
    axes = axes if len(ns) > 1 else [axes]
    for ax, n in zip(axes, ns):
        for m in ["lossh", "losshf"]:
            rs = sorted((r for r in runs if r["method"] == m and r["n_facts"] == n), key=lambda r: r["alpha"])
            if not rs:
                continue
            ax.plot([r["alpha"] for r in rs], [r["expected_correct"] for r in rs], "o-", color=COLORS[m], label=LABELS[m])
        for m, mark in [("full", "s"), ("random", "^")]:
            for r in (r for r in runs if r["method"] == m and r["n_facts"] == n):
                ax.plot(r["alpha"], r["expected_correct"], mark, color=COLORS[m], label=LABELS[m] + f" (α = {r['alpha']:g})")
        ax.axhline(cap, ls="--", color="black", lw=1)
        ax.set_title(f"{n:,} facts ({n / cap:.1f}× capacity)", fontsize=9)
        ax.set_xlabel("Selection ratio α")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Facts answered correctly")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"The best α shrinks as the data outgrows the model ({title}; dashed = capacity)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_curves(runs, title, out):
    n = max(r["n_facts"] for r in runs)
    cap = runs[0]["capacity_facts"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in ["full", "random", "lossh", "losshf"]:
        b = best(runs, m, n)
        if b is None:
            continue
        label = LABELS[m] + ("" if m == "full" else f" (α = {b['alpha']:g})")
        ax.plot([p["step"] for p in b["curve"]], [p["expected"] for p in b["curve"]], "-", color=COLORS[m], label=label)
    ax.axhline(cap, ls="--", color="black", lw=1, label="Capacity")
    ax.set_xlabel("Training step (same budget for every method)")
    ax.set_ylabel("Facts answered correctly")
    ax.set_title(f"Learning curves with {n:,} facts ({n / cap:.1f}× capacity)\n{title}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", default=ROOT / "docs" / "results.json")
    p.add_argument("--out", default=ROOT / "figures")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    for (size, beta), runs in sorted(load(a.results).items()):
        title = f"model {size}, {runs[0]['n_params']:,} params, β = {beta:g}"
        tag = f"{size}_b{beta:g}"
        fig_cliff(runs, title, out / f"cliff_{tag}.png")
        fig_alpha(runs, title, out / f"alpha_{tag}.png")
        fig_curves(runs, title, out / f"curves_{tag}.png")
        print(f"wrote figures for {tag}")


if __name__ == "__main__":
    main()
