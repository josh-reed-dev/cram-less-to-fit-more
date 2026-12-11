"""Train one tiny model on one phonebook with one data-selection method, and evaluate it.

Methods (same number of gradient steps for all of them):
  full    - train on samples from the whole power-law distribution (standard training)
  random  - keep a fixed random alpha-fraction of facts, sample only from those
  lossh   - Algorithm 1, head selection
  losshf  - Algorithm 1, head + flattening
"""

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .data import ANSWER_START, BITS_PER_FACT, SEQ_LEN, VOCAB, make_phonebook, power_law_cdf, sample
from .model import TinyGPT
from .selection import answer_losses, select_batch

SIZES = {  # name: (d_model, n_layers, n_heads)
    "XS": (32, 2, 2),
    "S": (64, 2, 4),
    "M": (128, 2, 4),
}


@dataclass
class RunConfig:
    size: str = "S"
    n_facts: int = 8000
    beta: float = 0.0
    method: str = "full"      # full | random | lossh | losshf
    alpha: float = 1.0        # fraction kept (ignored for full)
    steps: int = 20000
    batch_size: int = 512
    lr: float = 1e-3
    warmup: int = 500
    seed: int = 0
    n_evals: int = 10         # points on the learning curve


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, facts, chunk=8192):
    """Per-fact results over ALL facts in the training set.

    expected: Pr[stochastic decoding returns the exact answer] = exp(-summed answer loss)
              (the paper's Definition 3.4)
    greedy:   1 if greedy decoding returns the exact answer (all argmax tokens correct)
    """
    model.eval()
    exp_acc, greedy = [], []
    for i in range(0, facts.shape[0], chunk):
        seqs = facts[i : i + chunk]
        logits = model(seqs[:, :-1])
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), seqs[:, 1:].reshape(-1), reduction="none"
        ).view(seqs.shape[0], -1)
        exp_acc.append(torch.exp(-loss[:, ANSWER_START:].sum(1)))
        pred = logits[:, ANSWER_START:].argmax(-1)
        greedy.append((pred == seqs[:, ANSWER_START + 1 :]).all(1).float())
    model.train()
    return torch.cat(exp_acc).cpu(), torch.cat(greedy).cpu()


def rank_bins(n_facts: int, n_bins: int = 24) -> np.ndarray:
    """Log-spaced bin edges over frequency rank 1..n_facts (head on the left)."""
    edges = np.unique(np.round(np.geomspace(1, n_facts + 1, n_bins + 1)).astype(int)) - 1
    edges[-1] = n_facts
    return edges


def binned(values: np.ndarray, edges: np.ndarray) -> list[float]:
    return [float(values[a:b].mean()) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def train_one(cfg: RunConfig, device: torch.device, log=print) -> dict:
    torch.manual_seed(cfg.seed)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    d, L, H = SIZES[cfg.size]
    model = TinyGPT(len(VOCAB), SEQ_LEN - 1, d, L, H).to(device)
    n_params = model.n_params()

    facts = make_phonebook(cfg.n_facts, seed=cfg.seed).to(device)
    keep = None
    if cfg.method == "random":  # fixed random subset, same facts every step
        g = torch.Generator().manual_seed(cfg.seed + 1)
        keep = torch.zeros(cfg.n_facts, dtype=torch.bool)
        keep[torch.randperm(cfg.n_facts, generator=g)[: max(1, round(cfg.alpha * cfg.n_facts))]] = True
    cdf = power_law_cdf(cfg.n_facts, cfg.beta, keep).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.98), weight_decay=0.0)

    def lr_at(step):  # linear warmup, cosine decay to 10%
        if step < cfg.warmup:
            return cfg.lr * (step + 1) / cfg.warmup
        p = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
        return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    usage = torch.zeros(cfg.n_facts, device=device)
    ones = torch.ones(cfg.batch_size, device=device)
    eval_every = max(1, cfg.steps // cfg.n_evals)
    curve, scored, t0 = [], 0, time.time()

    for step in range(cfg.steps):
        if cfg.method in ("lossh", "losshf"):
            idx, n = select_batch(model, facts, cdf, cfg.batch_size, cfg.alpha, cfg.method, gen)
            scored += n
        else:
            idx = sample(cdf, cfg.batch_size, gen)
        usage.index_add_(0, idx, ones)  # how often each fact was trained on

        for g_ in opt.param_groups:
            g_["lr"] = lr_at(step)
        loss = answer_losses(model, facts[idx]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if (step + 1) % eval_every == 0 or step + 1 == cfg.steps:
            exp_acc, greedy = evaluate(model, facts)
            curve.append(
                {"step": step + 1, "expected": float(exp_acc.sum()), "greedy": float(greedy.sum())}
            )
            log(
                f"  step {step + 1:>6}/{cfg.steps}  loss {loss.item():.3f}  "
                f"correct {curve[-1]['greedy']:.0f}/{cfg.n_facts}  ({time.time() - t0:.0f}s)"
            )

    exp_acc, greedy = evaluate(model, facts)
    edges = rank_bins(cfg.n_facts)
    usage_np = usage.cpu().numpy()
    return {
        **asdict(cfg),
        "n_params": n_params,
        "bits_per_fact": BITS_PER_FACT,
        "capacity_facts": 2.0 * n_params / BITS_PER_FACT,  # 2 bits/param (Allen-Zhu & Li 2024)
        "expected_correct": float(exp_acc.sum()),
        "greedy_correct": float(greedy.sum()),
        "curve": curve,
        "rank_bin_edges": edges.tolist(),
        "usage_by_rank": binned(usage_np, edges),
        "greedy_by_rank": binned(greedy.numpy(), edges),
        "extra_forward_ratio": scored / (cfg.steps * cfg.batch_size),
        "seconds": time.time() - t0,
        "device": str(device),
    }
