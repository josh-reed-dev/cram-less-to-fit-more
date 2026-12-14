# Cram Less to Fit More: why pruning training data helps a model remember more facts

> A paper presentation for DS 6340, Generative AI Models in Theory and Practice (Vanderbilt, Fall 2026) · Josh Reed (solo project)
> Paper: Ye, Feldman & Talwar, *Cram Less to Fit More: Training Data Pruning Improves Memorization of Facts*, ICML 2026 ([arXiv:2604.08519](https://arxiv.org/abs/2604.08519))
>
> 🎥 Video: _coming soon_ · 🕹️ Interactive demo: [josh-reed-dev.github.io/cram-less-to-fit-more](https://josh-reed-dev.github.io/cram-less-to-fit-more/) (§5)
>
> **Status: work in progress.**

Read this page top to bottom. It is the whole presentation; the video follows the same sections, presented by Josh alone.

---

## 0. The one-sentence version

A model can only store so many bits. If the training set holds more facts than fit, standard training spreads memory across all of them and recalls almost none reliably. **Training on fewer facts, the ones the model is already learning (low loss), lets it recall up to ~1.3× more facts.** On Wikipedia, a 110M model trained this way matches a 1.3B model trained on everything.

---

## 1. Problem and contribution

### The limitation
- LLMs hallucinate facts, especially rare ones. Frontier models scored under 50% on the closed-book SimpleQA benchmark when it came out.
- The usual fix is a bigger model. But fact accuracy grows only log-linearly with size. Kandpal et al. (2022) extrapolated that matching human accuracy on all of Wikipedia would take on the order of 10²⁰ parameters.
- Real data is **long-tailed**. A few facts appear thousands of times and most appear once or twice (a power law).

### What earlier work did
- **Capacity measurements:** LMs store about **2 bits per parameter** of memorized information (Allen-Zhu & Li 2024; Morris et al. 2025). Those works relate memorization to *loss*, not to answering a fact *correctly*.
- **Data selection** (dedup, diversity, Rho-1 / RHO-LOSS) treats "how much data to keep" as a hyperparameter to tune. It never ties that amount to model size.

### What this paper adds
1. **A capacity limit for fact accuracy.** Using Fano's inequality, the authors turn "bits the model can hold" into "the most facts it can answer correctly":

   $$\mathbb{E}[\text{accurate fact count}] \;\le\; \frac{\ln|W| + N\ln 2}{b}$$

   where $\ln|W|$ ∝ bits of precision × parameters, $N$ = number of facts and $b$ = bits per fact. In plain words: **capacity ÷ bits per fact = most facts you can get right.**
2. **Evidence that standard training falls short of the limit** when the data holds more facts than fit, and does even worse when fact frequencies are skewed.
3. **A fix using only the training loss:** keep the facts the model is already doing well on and drop the rest. This gets close to the limit on synthetic data and gives 1.3× on Wikipedia.

> **Connection to class:** we learned the model is weights (fixed after training) plus activations. This paper asks how many facts those weights can hold, and argues that the training data, not the architecture, decides which facts make it in.

---

## 2. How it works

### 2.1 The intuition: a full suitcase

```mermaid
flowchart LR
    subgraph Full["Standard training: every fact"]
        A1["10M facts"] --> B1["Model: ~3M facts of room"]
        B1 --> C1["Every fact stored a little.<br/>Almost none recalled correctly."]
    end
    subgraph Pruned["Loss-based selection: fewer facts"]
        A2["10M facts"] --> S{"Keep the facts with<br/>low current loss"}
        S --> B2["≈ the number that fits"]
        B2 --> C2["Those facts stored fully.<br/>~2M recalled correctly."]
    end
```

If each phone number needs 73 bits and the model has room for 2 bits/param × 110M params, then **at most ~3M phone numbers** can be fully stored. Give it 10M numbers and gradient descent spreads those bits across all 10M. Each fact gets about 22 bits, which is not enough to get *any* of them right. In the paper's uniform 10.24M-fact run, standard training answers **0** correctly.

### 2.2 The experimental setup: a synthetic phonebook
Each training record is `<bos> 6 letters | 22 digits <eos>`, a random name mapped to a random phone number.
- Vocabulary: 39 tokens (a–z, 0–9, `|`, `<bos>`, `<eos>`).
- Each fact carries 22 × log₂10 ≈ **73 bits**, so the information content is known exactly.
- Facts are sampled with a power law, $\Pr[\text{fact}_i] \propto 1/i^\beta$, with β ∈ {0, 0.5, 1}. β = 0 is uniform; β = 1 is very skewed.
- Model: GPT-2-style, 110M params, trained from scratch. Capacity limit: 2 × 110M ÷ 73 ≈ **3.01M facts**.

### 2.3 Why the training loss is a usable signal
In real data you don't know which facts are frequent or how many bits each holds. The paper's key insight is to let **the training loss stand in for frequency**:
- **Low loss** → the model has seen the fact a lot, or it's easy. It *fits*, so keep it.
- **High loss** → the fact is rare or high-entropy. It probably won't fit, so drop it.

Two variants:
- **LossH (Head):** keep only facts whose loss is in the lowest α fraction of the batch.
- **LossHF (Head-Flattened):** also keep each of those with probability ℓ/τ. Very-low-loss facts, which are already memorized, are mostly skipped, so frequent facts stop eating repeat updates.

Three design choices the ablations show are necessary:
1. **Select whole facts, not tokens.** Token-level selection (as in Rho-1) breaks fact boundaries and still gets ~0 facts right.
2. **Online threshold.** Recompute the α-percentile τ on each batch with the *current* model. Loss only tracks frequency well as training goes on.
3. **Sum of token losses, not the mean.** The sum tracks a fact's bits better.

### 2.4 Pseudocode (Algorithm 1, one training step)

```python
def selective_step(model, data_stream, alpha, batch_size, variant="LossHF"):
    """One step of LossH / LossHF selective training (Ye et al., Algorithm 1).

    alpha: fraction of each candidate batch to treat as the 'head' (0 < alpha <= 1).
    Each record is one fact, e.g. "abcdef|0123456789012345678901".
    """
    selected = []
    while len(selected) < batch_size:                 # batch accumulation
        candidates = data_stream.next_batch()
        with torch.no_grad():                         # forward pass only
            # SUM of per-token cross-entropy over the record (not the mean)
            losses = [model.sequence_loss(x, reduction="sum") for x in candidates]
        tau = np.quantile(losses, alpha)              # online threshold: lower alpha-percentile

        for x, loss in zip(candidates, losses):
            if loss > tau:
                continue                              # drop: rare or too costly to fit
            if variant == "LossH":
                selected.append(x)                    # head: keep every low-loss fact
            else:  # LossHF
                if random.random() < loss / tau:      # flatten: often skip already-memorized facts
                    selected.append(x)

    batch = selected[:batch_size]
    loss = model.loss(batch)                          # normal next-token loss on kept facts
    loss.backward(); optimizer.step(); optimizer.zero_grad()
```

**For real text** (Algorithm 2, Wikipedia): an article mixes facts with ordinary prose. The authors keep every non-fact token. They apply the same rule only to annotated fact spans (`<|start_of_fact|>1972<|end_of_fact|>`), zeroing the loss mask on dropped fact tokens. Kept fact tokens are scaled up so facts keep their overall weight relative to prose.

---

## 3. Results, critique, and application

### 3.1 Evidence

**Synthetic phonebook, 110M model, capacity ≈ 3.01M facts** (accurate fact count, from Table 2):

| Facts in training set | β | Full data | Full data, 8× longer | LossHF (ours) |
|---|---|---|---|---|
| 1.60M | 0 (uniform) | 1.53M | 1.53M | 1.60M |
| 5.12M | 0 | **0.01M** | 0.01M | **1.94M** |
| 10.24M | 0 | **0.00M** | 0.00M | **2.11M** |
| 5.12M | 0.5 | 0.93M | 0.93M | 2.16M |
| 10.24M | 1.0 (skewed) | 0.78M | 0.78M | 1.27M |

- With too many facts, standard training **collapses to ~0**, and training 8× longer doesn't help. A 10× larger model on the same data gets every fact right, so the data is learnable; the small model just can't fit it all.
- Loss-based selection recovers ~2M facts, about 65–75% of the theoretical limit and in line with an "oracle" selector that knows the true frequencies.
- Gains shrink when the distribution is very skewed (β = 1, 10M facts). There, loss is a noisier proxy for frequency.

**Real data: pretraining on fact-annotated Wikipedia** (~3B tokens, ~8 epochs; test split has 7,135 facts):

| | Test facts correct | NLU avg (5 tasks) |
|---|---|---|
| 110M, full data | 696 | 0.364 |
| 110M, random 20% of facts | 647 | 0.360 |
| **110M, LossH-Wiki, α = 0.2** | **929 (1.33×)** | 0.360 |
| 1.3B, full data (10× bigger) | ≈ 929 (Fig. 1) | not in Table 1 |

- **Random pruning doesn't help.** *Which* facts you keep matters, not just how many.
- General language understanding (CommonsenseQA, HellaSwag, PIQA, SIQA, ARC-Easy) holds flat except at α = 0.1.
- Knowledge-MMLU improves a little at α = 0.5, but the signal is noisy.
- LoRA fine-tuning of Llama-3.2-1B on 2025 arXiv title→author facts: selection reaches the LoRA adapter's capacity with no *extra* forgetting. Forgetting is still severe in both cases.

### 3.2 Critique and open questions
- **Absolute numbers are small.** 929 of 7,135 test facts is ~13%, up from ~10%. A 1.33× gain is relative, not "the model now knows Wikipedia."
- **It needs fact boundaries.** Algorithm 2 depends on annotated fact spans. Most corpora don't have them, and the authors leave the right "selection unit" open. Their suggestion is to annotate with a small LM.
- **Compute isn't free.** Backward passes stay constant, but you run extra forward passes to fill each batch. α is found by grid search. The comparison assumes training to convergence, not a fixed FLOP budget.
- **"Close to capacity" is generous.** The best synthetic runs reach ~2.1M of a 3.01M limit.
- **It deliberately gives up the tail.** The model learns the common facts well and the rare ones not at all. For tasks where rare facts *are* the point (medicine, law), that tradeoff is the opposite of what you want, and retrieval (RAG) may be the better tool.
- **It's the opposite of Rho-1.** Rho-1 trains on *high* excess-loss tokens and helps on reasoning benchmarks. This paper shows low-loss selection is near-optimal for *memorizing independent facts*. So which data is "good" depends on whether you want memorization or generalization.

### 3.3 Where it's useful
- Small or on-device models that must know a fixed fact set (a product catalog, an internal knowledge base).
- Deciding **how much** data to keep as a function of model size, not as a blind hyperparameter.
- As a complement to dedup: the Wikipedia corpus was already deduplicated, and the gains come on top of that.

---

## 4. A question for you

> **You trained a 110M model with LossH-Wiki and found α = 0.2 works best. Now you train a 1.3B model on the same data. Should α go up, go down, or stay at 0.2? What happens if you leave it at 0.2?**
>
> ⏸️ *Pause here and think it through before scrolling.* Hint: what does α control, and what changed about the model?

<details>
<summary><b>Answer</b></summary>

**α should go up.** α sets how many facts you let in. Capacity scales with parameters (~2 bits/param), so a 10× bigger model can hold roughly 10× more facts. The best "head" is wider.

If you keep α = 0.2, you throw away facts the larger model had room for, and it lands *below* its own capacity limit. That's the paper's central point: **the best data selection depends on model size.** In their runs the best α was 0.2 for 110M and 0.3 for 335M and 1.3B. Taken to the limit, a big enough model wants α = 1, plain training on everything.

Our replication shows both halves (§5). On about the same data (~31k facts), the best α goes **up from 0.25 to 0.5** when the model is 4× bigger, and the bigger model answers about 16,000 facts to the small one's 3,400. On ~15k facts the bigger model doesn't want pruning at all: plain training (α = 1) wins. You can check this in the [interactive demo](https://josh-reed-dev.github.io/cram-less-to-fit-more/) by switching between model S and model M.
</details>

---

## 5. Try it yourself

🕹️ **Interactive demo:** [josh-reed-dev.github.io/cram-less-to-fit-more](https://josh-reed-dev.github.io/cram-less-to-fit-more/). Tiny transformers trained from scratch on a made-up phonebook let you overfill a model past its capacity, sweep the selection ratio α, and see which facts each method remembers. Every number on the page comes from real training runs (results below).

**If the live demo is down**, run the same page from a copy of this repo. It needs only Python 3, with no installs and no internet (the results and the Plotly library are both in `docs/`):

```bash
git clone https://github.com/josh-reed-dev/cram-less-to-fit-more.git   # or unzip the submitted repo
cd cram-less-to-fit-more
python3 -m http.server -d docs 8000
```

Then open http://localhost:8000. Double-clicking `docs/index.html` won't work: browsers block a `file://` page from loading `results.json`, so the charts stay empty. Serve it as above.

*Tested off the author's laptop on 2026-12-13:* the live page, `results.json` and the scripts load without logging in, and every chart and dropdown renders at desktop width (1280 px) and phone width (390 px) in Firefox on a separate Linux machine.

### The experiment behind the demo
This is a scaled-down replication of §2.2. Tiny GPT-style transformers (about 27k–400k parameters) are trained from scratch on a phonebook of 4-letter names → 8-digit numbers (≈ 26.6 bits per fact). Every method gets the same number of gradient steps:
- **full:** standard training on the whole power-law distribution
- **random:** a fixed random α-fraction of the facts
- **lossh / losshf:** Algorithm 1, head selection, with or without flattening ([`selection.py`](demo/cramless/selection.py) is the code version of §2.4)

Fact counts are set at 0.5×, 1×, 2× and 4× each model's theoretical capacity. A sanity check on a laptop CPU with the smallest model (capacity ≈ 2,045 facts) shows the cliff: with **1,022** facts, standard training gets **1,020** right; with **8,178** facts, it gets **0**.

### Our replication: results

**What ran:** the `full` grid, 80 runs on a laptop: two model sizes and two levels of skew. "Correct" is the paper's expected count (sum of e^−loss over the facts); the greedy exact-match count is in brackets. Loss-based rows show the best α at each size.

#### Model S, uniform facts (β = 0)

Model S has 103,488 parameters and a capacity of 2 × 103,488 ÷ 26.6 ≈ **7,788 facts**. Every model S run gets 15,000 steps.

| Facts in training set | Full data | Random, α = 0.5 | Best LossH / LossHF | Best as % of capacity |
|---|---|---|---|---|
| 3,894 (0.5×) | **3,882** [3,890] | 1,947 | 3,073, LossHF α = 0.75 | 39% |
| 7,788 (1×) | 2,586 [3,460] | 3,868 | **5,820** [6,022], LossHF α = 0.75 | 75% |
| 15,576 (2×) | **86** [265] | 2,613 | **4,322** [4,436], LossHF α = 0.25 | 55% |
| 31,153 (4×) | **0** [3] | 94 | **3,433** [4,636], LossH α = 0.25 | 44% |

![Facts answered correctly vs facts in the training set: full training falls to 0 past capacity while LossH and LossHF stay in the thousands](figures/cliff_S_b0.png)

![Facts answered correctly vs selection ratio alpha at 0.5x, 1x, 2x and 4x capacity: the best alpha moves from 0.75 to 0.25](figures/alpha_S_b0.png)

![Learning curves at 4x capacity: full data and random pruning stay near 0, LossH is still rising at the end of the step budget](figures/curves_S_b0.png)

What it shows:
- **The cliff replicates.** Below capacity, standard training gets 99.7% of facts right. At 2× capacity it gets 86, and at 4× it gets none, like the paper's 0.01M and 0.00M rows. Overfilling the model makes it recall *fewer* facts, not more.
- **Loss-based selection rescues it, partly.** At 4× capacity, LossH still answers about 3,400 facts where full training answers 0. But it doesn't hold at the capacity line: about 75% of capacity at 1×, falling to 44% at 4×. The paper's best synthetic runs reached 65–75% of capacity. Our models are tiny (2 layers) and get a fixed step budget, so the gap is wider here.
- **The best α moves down as the data grows:** 0.75 at 1× capacity, 0.25 at 2× and 4×. The right amount to keep depends on how much data there is relative to the model, which is the paper's central point.
- **The best run hadn't finished learning.** At 4× capacity, LossH is still climbing when the 15,000-step budget runs out (third figure), while full training and random pruning are flat near 0. With a longer budget the gap to the capacity line would likely shrink, which matches the paper training to convergence.
- **Below capacity, selection only costs you.** At 0.5× everything fits, so dropping facts just drops them.
- **Honest caveat: random pruning holds its own on uniform data.** At α = 0.5, a fixed random half beats loss-based selection at 2× capacity (2,613 vs 2,105 for LossH and 1,111 for LossHF) and roughly ties at 1×. When every fact is equally common, *any* subset that fits is as good as another, so most of the gain here comes from shrinking the data to the right size (choosing α), not from *which* facts are kept. That fits the paper's theory. The paper's "random pruning doesn't help" result is from skewed real data (Wikipedia), where frequency varies and loss can find the frequent facts. We only ran random at α = 0.5, so we can't say whether random at α = 0.25 would match LossH at 4×. The skewed runs below test the other half.

#### Model S, skewed facts (β = 1)

Same model and step budget, but facts are drawn with $\Pr[\text{fact}_i] \propto 1/i$, so a few facts are very common and most are rare. "Correct" still counts every fact equally.

| Facts in training set | Full data | Random, α = 0.5 | Best LossH | Best LossHF | Best as % of capacity |
|---|---|---|---|---|---|
| 3,894 (0.5×) | **3,871** [3,892] | 1,947 | 1,071, α = 0.75 | 1,060, α = 0.75 | 50% (full) |
| 7,788 (1×) | 2,333 [2,894] | **3,865** [3,894] | 1,671, α = 0.75 | 1,859, α = 0.75 | 50% (random) |
| 15,576 (2×) | 1,824 [2,318] | 2,103 [2,846] | 2,226, α = 0.75 | **3,016** [3,138], α = 0.75 | 39% |
| 31,153 (4×) | 1,407 [1,874] | 1,735 [2,214] | 2,631, α = 0.75 | **3,976** [4,408], α = 0.75 | 51% |

![Facts answered correctly vs facts in the training set on skewed data: full training declines slowly with no cliff, and LossHF rises to about 4,000 at 4x capacity](figures/cliff_S_b1.png)

![Facts answered correctly vs selection ratio alpha on skewed data: the best alpha is 0.75 at every size, and small alpha keeps very few distinct facts](figures/alpha_S_b1.png)

What it shows:
- **No cliff for full training.** The common facts are seen often enough to stick, so full training declines slowly (3,871 → 1,407) instead of falling to 0.
- **Here, *which* facts you keep matters.** At 2× and 4× capacity, LossHF beats a random half by 43% and 129% (3,016 vs 2,103; 3,976 vs 1,735). On uniform data random held its own; once frequency varies, loss finds the facts worth keeping. That fits the paper's finding on skewed real data (Wikipedia) that loss-based selection beats random pruning.
- **Flattening matters on skewed data.** LossHF beats LossH at 2× and 4× (3,016 vs 2,226; 3,976 vs 2,631), where on uniform data neither won consistently. Without flattening, the low-loss part of each batch is mostly repeat copies of the most common facts, which the model already knows.
- **Small α backfires.** α is a percentile of each sampled batch, not a share of distinct facts. On skewed data the lowest-loss quarter of a batch is almost all the few most common facts, so at α = 0.25 the model learns only ~30–220 facts. The best α is 0.75 at every size, the top of our grid, so the true best may be higher.
- **Honest caveats:** at 1× capacity a random half still wins (3,865, about half of capacity), and below capacity full training wins, as on uniform data.

#### Model M, 4× bigger (β = 0)

Model M has 403,584 parameters, so its capacity is ≈ **30,373 facts**. It gets 30,000 steps. Model M ran only full training and LossH (no random pruning, no LossHF).

| Facts in training set | Full data | Best LossH | Best as % of capacity |
|---|---|---|---|
| 15,186 (0.5×) | **15,132** [15,178] | 11,889, α = 0.75 | 50% (full) |
| 30,373 (1×) | 3,240 [4,641] | **16,050** [16,258], α = 0.5 | 53% |
| 60,745 (2×) | **9** [83] | **16,253** [16,714], α = 0.25 | 54% |
| 121,491 (4×) | **0** [0] | 1,361 [2,609], α = 0.25 | 4% |

![Facts answered correctly vs facts in the training set for model M: full training falls from 15,132 to 0 while LossH holds about 16,000 at 1x and 2x capacity](figures/cliff_M_b0.png)

![Facts answered correctly vs selection ratio alpha for model M: the best alpha is 0.5 at 1x capacity and 0.25 at 2x and 4x](figures/alpha_M_b0.png)

![Learning curves for model M at 4x capacity: LossH is still climbing steeply when the 30,000-step budget runs out](figures/curves_M_b0.png)

What it shows:
- **The cliff replicates at the bigger size.** Full training goes from 15,132 facts (all but 54) to 3,240, 9 and 0 as the data grows to 4× capacity.
- **The best α moves up for the bigger model (§4).** Compare the two models on about the same data. With ~31k facts, model S's best α is 0.25 (3,433 correct) and model M's is 0.5 (16,050 correct). With ~15k facts, model S's best α is 0.25 and model M wants no pruning at all: full training (α = 1) wins. A bigger model has room for more facts, so the best selection lets more in, the paper's central point.
- **Model M at 4× ran out of steps.** LossH gets only 1,361 facts and is still climbing steeply when the budget ends (third figure): 854 → 1,149 → 1,361 over the last 6,000 steps. With 121k facts, 30,000 steps aren't enough to find and learn the facts worth keeping, so this point says more about our step budget than about the method.

| File | What it is |
|---|---|
| [`demo/cramless/data.py`](demo/cramless/data.py) | Synthetic power-law phonebook |
| [`demo/cramless/model.py`](demo/cramless/model.py) | Tiny GPT-2-style decoder (pre-LN blocks, tied embeddings) |
| [`demo/cramless/selection.py`](demo/cramless/selection.py) | LossH / LossHF selection (Algorithm 1) |
| [`demo/cramless/train.py`](demo/cramless/train.py) | One training run + evaluation |
| [`demo/run_grid.py`](demo/run_grid.py) | Runs the grid, resumes, exports results |
| [`demo/make_figures.py`](demo/make_figures.py) | Draws the static figures in [`figures/`](figures) from `docs/results.json` |

### Run it yourself (tested setup: Apple-silicon Mac, e.g. an M2 MacBook)
Needs Python 3.10+. Training uses the Mac's GPU through PyTorch's MPS backend automatically, and falls back to the CPU (or uses CUDA on a PC with an NVIDIA GPU).

```bash
git clone https://github.com/josh-reed-dev/cram-less-to-fit-more.git
cd cram-less-to-fit-more
python3 -m venv .venv && source .venv/bin/activate
pip install -r demo/requirements.txt

python demo/run_grid.py run --preset smoke   # ~1 min: checks everything works
python demo/run_grid.py bench                # ms per step on CPU vs MPS
```

Then pick one:

```bash
# Quick: 32 runs, one model size (the cliff + the alpha sweep). Roughly 2-3 hours.
caffeinate -i python demo/run_grid.py run --preset quick

# Full: 80 runs (includes quick's 32), adds skewed data and a 4x bigger model. Roughly 6-8 hours.
caffeinate -i python demo/run_grid.py run --preset full
```

`caffeinate -i` keeps the Mac awake; keep it plugged in. Each line prints the result and an ETA. Time estimates are rough until `bench` has run on your machine.

**Stopping and resuming:** press Ctrl-C at any time. Every finished run is saved to `demo/runs/results.jsonl`, so re-running the same command skips finished runs and continues. Running `full` after `quick` reuses quick's 32 runs. Add `--device cpu` if MPS ever errors, and `--verbose` to see the learning curve.

**Export results** (for the interactive page):
```bash
python demo/run_grid.py export   # demo/runs/results.jsonl -> docs/results.json
```

**Redraw the README figures:** `python demo/make_figures.py` (reads `docs/results.json`, writes `figures/*.png`, one set per model size and β).

**Preview the page locally:** `python3 -m http.server -d docs 8000`, then open http://localhost:8000. Without `docs/results.json` the page falls back to `docs/results.stub.json`, which holds **fake** numbers from `python demo/make_stub.py` (for building the page) and shows a "placeholder data" banner. Once `docs/results.json` is committed, the stub is ignored.

**Simplifications vs. the paper:** shorter facts (8 digits, not 22), 2-layer models, loss only on the answer tokens, a coarse α grid, a fixed step budget instead of training to convergence, random pruning only at α = 0.5, and one seed per setting. With one seed, differences of a few hundred facts between methods may be noise.

---

## Contributions

This is a solo project. Josh Reed is the only team member and is responsible for every part: the paper write-up, the demo code and training runs, the interactive page, and the recorded presentation (one speaker).

**AI assistance:** Josh designed the project and ran the experiments, analysis and presentation. Claude (Anthropic) helped write the demo code and the interactive viewer, and helped draft the write-up of the replication results from Josh's runs, as the assignment allows ("AI assistance is welcome").

---

## Licenses

The interactive page bundles [plotly.js](https://github.com/plotly/plotly.js) v2.35.2 (`docs/vendor/`, MIT license, © Plotly, Inc.) so it runs offline.

---

## References

1. **Ye, J., Feldman, V., & Talwar, K. (2026).** *Cram Less to Fit More: Training Data Pruning Improves Memorization of Facts.* ICML 2026, PMLR 306. [arXiv:2604.08519](https://arxiv.org/abs/2604.08519) · [Apple ML Research summary](https://machinelearning.apple.com/research/cram-less). The paper presented here.
2. **Allen-Zhu, Z., & Li, Y. (2024).** *Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws.* [arXiv:2404.05405](https://arxiv.org/abs/2404.05405). This is where the "2 bits per parameter" capacity number comes from, which the whole fact-accuracy limit is built on.
3. **Morris, J. X., et al. (2025).** *How Much Do Language Models Memorize?* [arXiv:2505.24832](https://arxiv.org/abs/2505.24832). It measures memorization capacity (~3.6 bits/param for GPT-style models) and separates memorization from generalization; it's also paper 3.4 on our course list.
4. **Kandpal, N., et al. (2023).** *Large Language Models Struggle to Learn Long-Tail Knowledge.* ICML 2023. It documents the long-tail problem this paper sets out to fix: accuracy on a fact tracks how often it appears in pretraining.
5. **Lin, Z., et al. (2024).** *Not All Tokens Are What You Need for Pretraining (Rho-1).* NeurIPS 2024. It's the opposite selection rule (keep high-excess-loss tokens), which helps frame the memorization-vs-generalization tradeoff.
