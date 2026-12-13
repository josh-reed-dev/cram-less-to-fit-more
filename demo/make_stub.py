"""Write docs/results.stub.json: FAKE results in the same schema as `run_grid.py export`.

    python demo/make_stub.py

The viewer loads docs/results.json when it exists and falls back to this stub (with a
"placeholder data" banner) when it doesn't, so the page can be built and tested before
the real grid finishes. No torch needed. Nothing here is a training result.
"""

import json
import math
import random
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
BITS_PER_FACT = 8 * math.log2(10)
STEPS, BATCH = 15000, 512
SIZES = {"S": 103_000, "M": 401_000}  # rough parameter counts, for the stub only
MULTS = [0.5, 1, 2, 4]
SEL = [(m, a) for m in ("lossh", "losshf") for a in (0.25, 0.5, 0.75)]


def rank_bins(n, n_bins=24):
    edges = sorted({0, n} | {int(round(math.exp(math.log(n) * i / n_bins))) for i in range(n_bins + 1)})
    return edges


def weights(n, beta):
    w = [(i + 1) ** -beta for i in range(n)]
    s = sum(w)
    return [x / s for x in w]


def fake_run(size, n_params, n, beta, method, alpha, rng):
    cap = 2 * n_params / BITS_PER_FACT
    load = n / cap
    if method == "full":
        frac = 0.92 if load <= 1 else 0.92 * math.exp(-1.6 * (load - 1))
        frac += 0.15 * beta * (load > 1)  # skew softens the collapse
        correct = n * min(frac, 1.0) if load <= 1 else cap * frac
    else:
        kept = alpha * n
        eff = {"random": 0.55, "lossh": 0.7, "losshf": 0.75}[method] - 0.1 * beta
        fill = kept / cap
        correct = cap * eff * (fill if fill <= 1 else math.exp(-1.2 * (fill - 1)))
        correct = min(correct, kept * 0.95)
    correct = max(0.0, correct * (1 + rng.uniform(-0.04, 0.04)))
    p = weights(n, beta)
    keep_frac = 1.0 if method == "full" else alpha
    usage = [STEPS * BATCH * pi / keep_frac if i < keep_frac * n or method == "random" else 0.0
             for i, pi in enumerate(p)]
    hit = min(1.0, correct / n)
    greedy = [min(1.0, hit * (1.6 - 1.2 * i / n)) if usage[i] > 0 else 0.0 for i in range(n)]
    edges = rank_bins(n)
    binned = lambda v: [sum(v[a:b]) / (b - a) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    return {
        "size": size, "n_facts": n, "beta": beta, "method": method, "alpha": alpha,
        "steps": STEPS, "batch_size": BATCH, "seed": 0,
        "n_params": n_params, "bits_per_fact": BITS_PER_FACT, "capacity_facts": cap,
        "expected_correct": correct * 0.9, "greedy_correct": correct,
        "rank_bin_edges": edges, "usage_by_rank": binned(usage), "greedy_by_rank": binned(greedy),
    }


def main():
    rng = random.Random(0)
    runs = []
    for size, n_params in SIZES.items():
        cap = 2 * n_params / BITS_PER_FACT
        betas = [0.0, 1.0] if size == "S" else [0.0]
        methods = [("full", 1.0), ("random", 0.5)] + SEL
        for beta in betas:
            for mult in MULTS:
                for m, a in methods:
                    runs.append(fake_run(size, n_params, int(round(mult * cap)), beta, m, a, rng))
    DOCS.mkdir(exist_ok=True)
    meta = {"stub": True, "bits_per_fact": BITS_PER_FACT, "n_runs": len(runs),
            "note": "FAKE placeholder data from demo/make_stub.py, not training results"}
    (DOCS / "results.stub.json").write_text(json.dumps({"meta": meta, "runs": runs}))
    print(f"wrote {len(runs)} fake runs to {DOCS / 'results.stub.json'}")


if __name__ == "__main__":
    main()
