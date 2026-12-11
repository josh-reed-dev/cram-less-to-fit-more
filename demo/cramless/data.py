"""Synthetic power-law phonebook, a scaled-down version of the paper's Section 3.2 setup.

Each fact is ``<bos> name | number <eos>``: a random NAME_LEN-letter name mapped to a
random NUM_LEN-digit number. Names are unique and numbers are independent and uniform,
so every fact carries exactly NUM_LEN * log2(10) bits that cannot be compressed.
"""

import math

import numpy as np
import torch

DIGITS = list("0123456789")
LETTERS = list("abcdefghijklmnopqrstuvwxyz")
SEP, BOS, EOS = "|", "<bos>", "<eos>"
VOCAB = DIGITS + LETTERS + [SEP, BOS, EOS]  # 39 tokens, same as the paper
STOI = {s: i for i, s in enumerate(VOCAB)}

NAME_LEN = 4   # paper: 6
NUM_LEN = 8    # paper: 22
SEQ_LEN = 1 + NAME_LEN + 1 + NUM_LEN + 1  # bos, name, sep, number, eos = 15 tokens

# Positions (in the input sequence) whose NEXT token is part of the answer:
# predicting the NUM_LEN digits and <eos> after seeing "<bos> name |".
ANSWER_START = 1 + NAME_LEN  # index of "|"; the model predicts the first digit from here
BITS_PER_FACT = NUM_LEN * math.log2(10)


def make_phonebook(n_facts: int, seed: int = 0) -> torch.Tensor:
    """Return an (n_facts, SEQ_LEN) LongTensor. Row i is the fact with frequency rank i."""
    rng = np.random.default_rng(seed)
    name_space = len(LETTERS) ** NAME_LEN
    if n_facts > name_space:
        raise ValueError(f"at most {name_space} unique names with NAME_LEN={NAME_LEN}")
    name_ids = rng.choice(name_space, size=n_facts, replace=False)

    names = np.zeros((n_facts, NAME_LEN), dtype=np.int64)
    rem = name_ids.copy()
    for j in range(NAME_LEN - 1, -1, -1):
        names[:, j] = rem % 26 + STOI["a"]
        rem //= 26

    numbers = rng.integers(0, 10, size=(n_facts, NUM_LEN)) + STOI["0"]

    seqs = np.concatenate(
        [
            np.full((n_facts, 1), STOI[BOS]),
            names,
            np.full((n_facts, 1), STOI[SEP]),
            numbers,
            np.full((n_facts, 1), STOI[EOS]),
        ],
        axis=1,
    )
    return torch.from_numpy(seqs)


def power_law_cdf(n_facts: int, beta: float, keep: torch.Tensor | None = None) -> torch.Tensor:
    """CDF for sampling fact i with probability proportional to 1 / (i+1)^beta.

    beta = 0 is uniform; beta = 1 is heavily skewed (a few facts dominate).
    ``keep`` is an optional bool mask; facts outside it get probability 0
    (used by the random-pruning baseline).
    """
    ranks = torch.arange(1, n_facts + 1, dtype=torch.float64)
    w = ranks.pow(-beta)
    if keep is not None:
        w = w * keep.to(torch.float64)
    cdf = torch.cumsum(w / w.sum(), dim=0)
    cdf[-1] = 1.0
    return cdf.to(torch.float32)


def sample(cdf: torch.Tensor, batch_size: int, generator: torch.Generator) -> torch.Tensor:
    """Draw fact indices from a CDF (works on CPU, CUDA and MPS)."""
    u = torch.rand(batch_size, generator=generator, device=cdf.device)
    idx = torch.searchsorted(cdf, u)
    return idx.clamp_(max=cdf.numel() - 1)
