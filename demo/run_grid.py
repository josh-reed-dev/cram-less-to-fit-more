"""Run the demo's grid of tiny training runs and export results for the web viewer.

    python demo/run_grid.py bench                  # time a few steps on each device
    python demo/run_grid.py run --preset quick     # 32 runs, one model size (~2-3 h on an M2)
    python demo/run_grid.py run --preset full      # 80 runs incl. quick's, two sizes (~6-8 h)
    python demo/run_grid.py export                 # demo/runs/*.jsonl -> docs/results.json

Runs append to demo/runs/results.jsonl as they finish, and finished runs are skipped
on restart, so you can stop with Ctrl-C and resume any time. Export works on a partial grid.
"""

import argparse
import os
import itertools
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

# Let any op Apple-silicon GPUs (MPS) lack fall back to the CPU instead of crashing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cramless.data import BITS_PER_FACT, SEQ_LEN, VOCAB  # noqa: E402
from cramless.model import TinyGPT  # noqa: E402
from cramless.train import SIZES, RunConfig, pick_device, train_one  # noqa: E402

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
DOCS = ROOT.parent / "docs"


def capacity(size: str) -> float:
    d, L, H = SIZES[size]
    return 2.0 * TinyGPT(len(VOCAB), SEQ_LEN - 1, d, L, H).n_params() / BITS_PER_FACT


SEL = [(m, a) for m in ("lossh", "losshf") for a in (0.25, 0.5, 0.75)]
MULTS = [0.5, 1, 2, 4]  # facts in the training set, as multiples of capacity

# A preset is a list of blocks; each block is a grid. All presets write to the same
# results file and skip finished runs, so `quick` results count toward `full`.
PRESETS = {
    # sanity check: a few hundred steps, ~2 minutes on a laptop CPU
    "smoke": [dict(size="XS", steps=300, mults=[0.5, 4], betas=[0.0],
                   methods=[("full", 1.0), ("lossh", 0.5)])],
    # one model size: the cliff, and the alpha sweep (~2-3 h on an M2)
    "quick": [dict(size="S", steps=15000, mults=MULTS, betas=[0.0],
                   methods=[("full", 1.0), ("random", 0.5)] + SEL)],
    # adds skew (beta = 1) and a 4x bigger model, so the best alpha can move (~6-8 h)
    "full": [dict(size="S", steps=15000, mults=MULTS, betas=[0.0, 1.0],
                  methods=[("full", 1.0), ("random", 0.5)] + SEL),
             dict(size="M", steps=30000, mults=MULTS, betas=[0.0],
                  methods=[("full", 1.0)] + [("lossh", a) for a in (0.25, 0.5, 0.75)])],
}


def grid(preset: str):
    for blk in PRESETS[preset]:
        cap = capacity(blk["size"])
        for beta, mult, (method, alpha) in itertools.product(blk["betas"], blk["mults"], blk["methods"]):
            yield RunConfig(size=blk["size"], n_facts=int(round(mult * cap)), beta=beta,
                            method=method, alpha=alpha, steps=blk["steps"])


def key(cfg: RunConfig) -> str:
    return f"{cfg.size}|{cfg.n_facts}|{cfg.beta}|{cfg.method}|{cfg.alpha}|{cfg.steps}|{cfg.seed}"


def cmd_bench(args):
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) \
        + (["cuda"] if torch.cuda.is_available() else [])
    print(f"torch {torch.__version__}; devices: {devices}")
    for size in ("S", "M"):
        for dev in devices:
            cfg = RunConfig(size=size, n_facts=int(4 * capacity(size)), steps=args.steps,
                            n_evals=1)
            r = train_one(cfg, torch.device(dev), log=lambda *_: None)
            ms = 1000 * r["seconds"] / cfg.steps
            print(f"size {size} ({r['n_params']:,} params) on {dev}: {ms:.1f} ms/step (full); "
                  f"selection methods cost ~1.5-3x that")


def cmd_run(args):
    device = pick_device(args.device)
    RUNS.mkdir(exist_ok=True)
    out = RUNS / ("smoke.jsonl" if args.preset == "smoke" else "results.jsonl")
    done = set()
    if out.exists():
        done = {key(RunConfig(**{k: r[k] for k in asdict(RunConfig())})) for r in map(json.loads, out.open())}
    todo = [c for c in grid(args.preset) if key(c) not in done]
    print(f"device {device}; {len(done)} runs done, {len(todo)} to go -> {out}")
    t_start = time.time()
    for i, cfg in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] size={cfg.size} facts={cfg.n_facts} beta={cfg.beta} "
              f"{cfg.method} alpha={cfg.alpha}")
        r = train_one(cfg, device, log=print if args.verbose else (lambda *_: None))
        with out.open("a") as f:
            f.write(json.dumps(r) + "\n")
        elapsed = time.time() - t_start
        print(f"   -> {r['greedy_correct']:.0f} correct (greedy), "
              f"{r['expected_correct']:.0f} expected; capacity ~{r['capacity_facts']:.0f}; "
              f"{r['seconds']:.0f}s. ETA ~{elapsed / i * (len(todo) - i) / 60:.0f} min")


def cmd_export(args):
    rows = []
    for f in sorted(RUNS.glob("*.jsonl")):
        if f.stem == "smoke" and not args.include_smoke:
            continue
        rows += [json.loads(line) for line in f.open()]
    if not rows:
        sys.exit("no results yet: run `python demo/run_grid.py run --preset quick` first")
    for r in rows:
        r.pop("device", None)
    DOCS.mkdir(exist_ok=True)
    meta = {"bits_per_fact": BITS_PER_FACT, "n_runs": len(rows),
            "generated": time.strftime("%Y-%m-%d")}
    (DOCS / "results.json").write_text(json.dumps({"meta": meta, "runs": rows}))
    print(f"wrote {len(rows)} runs to {DOCS / 'results.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench"); b.add_argument("--steps", type=int, default=200)
    r = sub.add_parser("run")
    r.add_argument("--preset", choices=PRESETS, default="quick")
    r.add_argument("--device", default="auto", help="auto | mps | cpu | cuda")
    r.add_argument("--verbose", action="store_true", help="print the learning curve")
    e = sub.add_parser("export"); e.add_argument("--include-smoke", action="store_true")
    args = ap.parse_args()
    {"bench": cmd_bench, "run": cmd_run, "export": cmd_export}[args.cmd](args)


if __name__ == "__main__":
    main()
