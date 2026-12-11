"""Loss-based data selection (Ye, Feldman & Talwar 2026, Algorithm 1), plus helpers.

The score for a fact is the SUM of per-token cross-entropy over its answer tokens (the
digits and <eos>) under the current model. Low score = the model already knows it, or is
close: it fits. High score = rare or not yet learnable: drop it.
"""

import torch
import torch.nn.functional as F

from .data import ANSWER_START, sample


def answer_losses(model, seqs: torch.Tensor) -> torch.Tensor:
    """Per-fact summed answer loss, shape (B,). Differentiable."""
    logits = model(seqs[:, :-1])                     # predict token t+1 from tokens <= t
    targets = seqs[:, 1:]
    tok_loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none"
    ).view(targets.shape)
    return tok_loss[:, ANSWER_START:].sum(dim=1)     # only the answer: digits + <eos>


def select_batch(model, facts, cdf, batch_size, alpha, variant, generator, max_rounds=64):
    """Return indices of `batch_size` facts chosen by LossH or LossHF.

    Mirrors the README pseudocode:
      1. sample a fresh candidate batch from the training distribution
      2. tau = lower alpha-percentile of the candidates' summed loss (online threshold)
      3. LossH keeps loss <= tau; LossHF keeps those with probability loss / tau
      4. repeat until the batch is full
    Returns (indices, candidates_scored) so the caller can track the extra forward passes.
    """
    chosen, n_scored = [], 0
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for _ in range(max_rounds):
            idx = sample(cdf, batch_size, generator)
            loss = answer_losses(model, facts[idx])
            n_scored += idx.numel()
            srt = loss.sort().values  # (torch.quantile isn't available on MPS)
            tau = srt[min(len(srt) - 1, int(alpha * (len(srt) - 1)))]
            keep = loss <= tau
            if variant == "losshf":
                p = (loss / tau.clamp_min(1e-8)).clamp(0, 1)
                keep &= torch.rand(p.shape, generator=generator, device=p.device) < p
            elif variant != "lossh":
                raise ValueError(variant)
            chosen.append(idx[keep])
            if sum(c.numel() for c in chosen) >= batch_size:
                break
    model.train(was_training)
    out = torch.cat(chosen)
    if out.numel() < batch_size:  # rare: pad with plain samples rather than stall
        out = torch.cat([out, sample(cdf, batch_size - out.numel(), generator)])
    return out[:batch_size], n_scored
