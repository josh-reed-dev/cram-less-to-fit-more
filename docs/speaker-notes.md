# Speaker notes: Cram Less to Fit More

For recording the video. The README is the page people read. This is what you *say*.

- One bullet = one sentence, more or less. Glance, look up, say it your way.
- **Bold** = the word to land on. *(Show: …)* = what to have on screen.
- Numbers are written the way to say them out loud.
- 📖 = a term defined the first time it comes up. Say the definition. Your audience doesn't know it either.

---

## Before you hit record

What the practice take showed, and what to do about it:

1. **Don't read the README on camera.** Its sentences pack three ideas each, so you paraphrase on the fly and trip ("answered as many facts as Wikipedia questions…"). Talk from these bullets and scroll the README only as the visual.
2. **Define a term before you use it, not after.** In the practice take you said "SimpleQA", then stopped to explain it. Say what it is first, then the result.
3. **One number per sentence.** "A small model. 110 million parameters." Then the next sentence. Don't stack numbers mid-sentence.
4. **Get the size ratio right.** 1.3 billion ÷ 110 million is about **twelve times**, not ten. Say "about twelve times bigger", or just "a model more than ten times bigger".
5. **Keep the casual voice.** "How's it going" and "LLMs love to hallucinate" sound good. Keep that.
6. **Cut the fillers.** "Like" and "it's going to" are the big two. A short pause works better than either.
7. **Trim the edges.** Start talking right away (cut "Okay, should be recording") and stop cleanly at the end. Or trim both in editing.
8. **Rough pacing:** ~1 min for §0, ~2 min for §1, ~4 min for §2, ~3 min for §3, ~1 min for §4, ~2–3 min for the demo. Practice one section at a time.

---

## Cheat sheet: terms in plain English

Say these the first time each comes up. They're repeated below where they first appear.

| Term | Say this |
|---|---|
| **Paper 3.2** | The paper's number on our class reading list. |
| **ICML** | The International Conference on Machine Learning. One of the top two or three AI research conferences. Getting in is a big deal. |
| **arXiv** (say "archive") | A free website where researchers post papers, often before they're officially published. |
| **Apple, NUS** | Where the authors work: Apple's machine learning research group, and the National University of Singapore. |
| **Parameters** | The numbers inside a model that get adjusted during training. They're the model's memory. More parameters, bigger model. |
| **110M / 1.3B** | "A hundred and ten million" parameters (small, GPT-2 sized) and "one point three billion" (about twelve times bigger). |
| **Hallucinate** | When a model makes up a fact and says it confidently. |
| **SimpleQA** | A quiz from OpenAI, released in 2024. Short fact questions with one clear right answer, like "what year did X happen". |
| **Closed-book** | The model answers from memory. No internet, no looking things up. |
| **Benchmark** | A standard test everyone runs their model on, so scores can be compared. |
| **Log-linear** | Every time you multiply the model size by ten, accuracy goes up by about the same small step. So you need huge size jumps for small gains. |
| **10²⁰** | "Ten to the twentieth." A one followed by twenty zeros. Today's biggest models are around a trillion, which is ten to the twelfth. |
| **Long-tailed / power law** | A few facts show up all the time, and most facts show up once or twice. Like word counts: "the" is everywhere, most words are rare. The rare stuff is "the tail". |
| **Memorization** | The model storing a specific fact in its weights so it can repeat it back exactly. |
| **Capacity** | How much the model can store. Measured in bits. |
| **Bit** | The smallest unit of information. One yes-or-no answer. |
| **2 bits per parameter** | Earlier research measured that a model can store about two bits of facts for every parameter it has. |
| **Loss** | The model's error score on a piece of training data. Low loss means it already predicts that text well. High loss means it's getting it wrong. |
| **Training** | Showing the model data over and over and nudging its parameters to lower the loss. |
| **Gradient descent** | The nudging method. Each step moves the parameters a little in the direction that lowers the loss. |
| **Batch** | The small chunk of training examples the model looks at in one step. |
| **Pruning (data)** | Throwing out some of the training data on purpose. Not pruning the model, pruning what it studies. |
| **Data selection** | Choosing which training data to keep. Pruning is one kind. |
| **Synthetic data** | Fake data made up for the experiment, so the researchers know exactly what's in it. |
| **Fano's inequality** | A result from information theory. Here it turns "how many bits can the model hold" into "how many facts can it get right, at most". |
| **α (alpha)** | The knob in this method. The fraction of each batch you keep. Alpha of 0.2 means keep the easiest 20 percent. |
| **LossH / LossHF** | The paper's two methods. "H" is for Head: keep the low-loss facts. "F" is for Flattened: also skip facts the model already knows cold. |
| **Head vs. tail** | The head is the common facts. The tail is the rare ones. |
| **Ablation** | Turning off one piece of a method to see if that piece matters. |
| **GPT-2-style** | The same basic design as OpenAI's GPT-2, a transformer that predicts the next word. |
| **From scratch** | Starting with a blank model, not one that was already trained. |
| **Token** | A chunk of text the model reads, about a word or part of a word. Here, one letter or one digit. |
| **NLU** | Natural language understanding. General "does it still understand English" tests. |
| **MMLU** | A big multiple-choice test across school subjects. A common benchmark. |
| **LoRA** (say "lora") | A cheap way to fine-tune a big model: you freeze it and train a small add-on instead. |
| **Fine-tuning** | Extra training on top of an already-trained model, for a specific job. |
| **Rho-1** (say "row one") | An earlier data-selection method that does the opposite: it trains on the *hardest* text. |
| **RAG** | Retrieval-augmented generation. The model looks facts up in a database instead of memorizing them. |
| **Convergence** | Training until the model stops improving. |

---

## 0. Intro and the one-sentence version

*(Show: top of the README.)*

- How's it going? I'm **Josh Reed**.
- Today I'm presenting **paper 3.2** on our list. It's called **"Cram Less to Fit More."**
- It's by **Ye, Feldman, and Talwar**, from **Apple** and the **National University of Singapore**.
- It was published at **ICML** this year. 📖 That's the International Conference on Machine Learning, one of the top AI conferences.
- Here's the whole idea in one sentence.
- If a small model has **too many facts** to learn, give it **fewer**, and it'll **remember more**.
- Here's the headline result.
- They trained a **small** model. **A hundred and ten million** parameters. 📖 Parameters are the numbers inside the model that store what it learns.
- They trained it on a **trimmed-down** set of facts from **Wikipedia**.
- It got as many Wikipedia facts right as a model **about twelve times bigger** that saw **all** the facts.
- That sounds backwards. So let me walk through why it works.

---

## 1. The problem and what this paper adds

*(Show: §1 "The limitation".)*

### The problem
- LLMs **love to hallucinate**. 📖 That means they make up facts and say them confidently.
- They're **worst at rare facts**. Stuff that barely shows up online.
- Here's one example. 📖 **SimpleQA** is a quiz from OpenAI. Short questions, each with one right answer.
- It's **closed-book**. 📖 The model answers from memory, no looking things up.
- When it came out, even the **best models got under half** right.
- The usual fix is **"just make the model bigger."**
- But fact accuracy grows **really slowly** with size.
- 📖 It's **log-linear**: every time you make the model ten times bigger, you get about the same small bump.
- One 2023 paper estimated you'd need about **ten to the twentieth** parameters to know Wikipedia as well as a person. 📖 That's a one with twenty zeros.
- The biggest models today are around **a trillion**. So that's **not happening**.
- And real data makes it worse. It's **long-tailed**. 📖 A few facts show up thousands of times, and **most** facts show up once or twice.

### What earlier work found
*(Show: §1 "What earlier work did".)*
- Earlier papers measured how much a model can store. About **two bits per parameter**. 📖 A bit is one yes-or-no answer worth of information.
- So a model has a **fixed amount of room**.
- But those papers looked at **loss**, 📖 the model's error score, not whether it **actually gets the fact right**.
- Other work picks which training data to keep. 📖 That's called **data selection**.
- But they treat **how much to keep** as a knob you guess at. They never connect it to **model size**.

### What this paper adds
*(Show: §1 "What this paper adds". Point at the formula, don't read it.)*
- Three things.
- **One: a limit.** They prove the most facts a model can get right.
- In plain words: **room in the model, divided by the size of each fact.** That's your max.
- (They use a tool from information theory called **Fano's inequality** to get there. You don't need the details.)
- **Two: normal training falls short.** When there are more facts than room, regular training lands way below that limit.
- **Three: a simple fix.** Watch the training loss. **Keep the facts the model is already getting**, drop the rest.
- That gets close to the limit on fake data, and about **one point three times** more facts on Wikipedia.
- Tie-in to class: we learned a model is its **weights** plus activations. This paper asks how many facts the weights can hold, and says the **training data** decides which facts make it in.

---

## 2. How it works

### 2.1 The suitcase
*(Show: §2.1 diagram.)*
- Think of a **suitcase** that's already full.
- Say each fact is a phone number, and each one takes **seventy-three bits** to store.
- The small model has room for about **three million** of them.
- Now give it **ten million**.
- Normal training doesn't pick favorites. It spreads its room across **all ten million**.
- So each one gets about **twenty-two bits**. Way less than seventy-three.
- It knows a little about everything, and **can't recall any of them exactly**.
- In the paper's run, that model gets **zero** right.
- If you instead let in about as many as fit, it remembers about **two million**.

### 2.2 The experiment: a fake phonebook
*(Show: §2.2.)*
- To test this, they made a **fake phonebook**. 📖 It's **synthetic** data: made up, so they know exactly what's in it.
- Each entry is a random **six-letter name** and a random **twenty-two-digit number**.
- Because it's random, they know **exactly** how much information each fact holds. Seventy-three bits.
- Some names show up way more than others. They control how lopsided that is with a setting called **beta**.
- **Beta zero**: every fact equally common. **Beta one**: very lopsided, like real data.
- The model is **GPT-2-style**, 📖 the same basic design as GPT-2, trained **from scratch**, 📖 meaning from a blank model.
- **Two bits** times **a hundred and ten million** parameters, divided by **seventy-three** bits per fact, is about **three million facts**. That's the room.

### 2.3 Using the loss to choose facts
*(Show: §2.3.)*
- In real data, you don't know which facts are common.
- The key trick: **the loss tells you**.
- 📖 Loss is the model's error on each example.
- **Low loss**: the model's seen it a lot, or it's easy. It fits. **Keep it.**
- **High loss**: it's rare or hard. It probably won't fit. **Drop it.**
- That's it. That's the method.
- There's one knob, **alpha**. 📖 The share of each batch you keep. Alpha of point two means keep the easiest twenty percent.
- Two versions. **LossH**, H for "head": keep the low-loss facts. 📖 The head is the common facts; the tail is the rare ones.
- **LossHF**, F for "flattened": same thing, but it also **skips facts the model already knows cold**, so common facts don't hog the training.
- They turned pieces off to see what matters. 📖 That's called an **ablation**. Three things turned out to matter:
- **Pick whole facts**, not single letters or digits. Otherwise it breaks facts in half and learns nothing.
- **Recheck the cutoff every batch** with the current model. Which facts are "easy" changes as it learns.
- **Add up the error** across the whole fact, don't average it. The total tracks how big the fact is.

### 2.4 The code
*(Show: §2.4 pseudocode. Scroll slowly; don't read it line by line.)*
- Here's one training step in code.
- Grab a batch. Score every fact's loss, **without training yet**.
- Find the alpha cutoff. **Drop everything above it.**
- Keep going until you have a full batch of kept facts.
- Then do a normal training step on just those.
- For **real text** like Wikipedia, they keep all the normal sentences. They only apply this to the **marked fact spans**, like a date or a name.

---

## 3. Results, critique, and where it's useful

### 3.1 The fake phonebook
*(Show: §3.1 first table.)*
- Remember, the room is about **three million** facts.
- With **one point six million** facts, everything fits. Normal training gets basically all of them.
- With **five million**, normal training **collapses**. About **ten thousand** right.
- With **ten million**: **zero**.
- And training **eight times longer doesn't help**.
- It's not that the facts are unlearnable. A **ten times bigger** model gets all of them right.
- With the loss trick, the small model gets about **two million**. That's **two-thirds to three-quarters** of the limit.
- The gain shrinks on very **lopsided** data. Loss is a noisier signal there.

### 3.1 Wikipedia
*(Show: §3.1 second table.)*
- Now real data. They pretrained on Wikipedia with the facts marked.
- The test has about **seven thousand** facts.
- Small model, **all** the facts: about **seven hundred** right.
- Small model, a **random** twenty percent of facts: about **six fifty**. **Random pruning doesn't help.**
- Small model, **loss-based**, keeping twenty percent: about **nine thirty**. That's **one point three three times** more.
- That matches the **one point three billion** model trained on everything.
- So it's **which** facts you keep, not just how many.
- And general language skills stayed **flat**. 📖 Those are the NLU tests, basic "does it still understand English" tests.

### 3.2 Critique
*(Show: §3.2.)*
- A few things to be skeptical about.
- **The numbers are small.** Nine thirty out of seven thousand is about **thirteen percent**, up from ten. It's a relative gain.
- **It needs marked facts.** Most text doesn't come with fact boundaries. They suggest using a small model to label them.
- **It's not free.** You score extra examples to fill each batch, and you have to search for the best alpha.
- **"Close to the limit" is generous.** Best case is about **two point one million** out of **three million**.
- **It gives up the rare facts on purpose.** For medicine or law, the rare facts are the point. There, looking things up is probably better. 📖 That's **RAG**: the model searches a database instead of memorizing.
- **It's the opposite of an earlier method, Rho-1.** 📖 Rho-1 trains on the **hardest** text and helps reasoning. This keeps the **easiest** facts and helps memorizing. So "good data" depends on your goal.

### 3.3 Where it's useful
- **Small or on-phone models** that need to know a fixed set of facts. A product catalog, a company knowledge base.
- Choosing **how much data to keep based on model size**, instead of guessing.
- On top of **removing duplicates**. Wikipedia was already deduplicated, and this still helped.

---

## 4. Question for you

*(Show: §4. Read the question slowly.)*
- Quick question. Pause the video and think about it.
- Say you trained the small model and alpha point two worked best.
- Now you train the **one point three billion** model on the same data.
- Should alpha go **up**, go **down**, or **stay** at point two?
- *(Pause two seconds.)*
- It should go **up**.
- Alpha is how many facts you let in. A bigger model has **more room**, so it can take more.
- Leave it at point two and you're **throwing away facts it had room for**.
- In the paper, the best alpha went from **point two** for the small model to **point three** for the bigger ones.
- And a big enough model wants alpha **one**: just train on everything.
- **Model size decides the right data.** That's the whole paper.

---

## 5. My replication and the demo

*(Show: the live demo page.)*
- I ran a **tiny version** of this myself, on my laptop.
- Little models, about **a hundred thousand** and **four hundred thousand** parameters. **Eighty** training runs.
- A fake phonebook again: **four-letter names**, **eight-digit numbers**.
- *(Show the cliff chart.)* **The cliff shows up.** Under capacity, normal training gets almost everything. At **four times** capacity, it gets **zero**.
- The loss trick still gets about **forty-six hundred** facts there. (Thirty-four hundred with the paper's scoring; see step 11 below.)
- *(Switch beta to 1.)* On lopsided data, **which** facts you keep matters. Loss-based gets about **double** what random does at four times capacity.
- *(Switch model S to model M.)* **The bigger model wants a bigger alpha.** Point two five for the small one, point five for the four-times bigger one. Same as the paper.
- Honest caveats: my models are tiny, I didn't train to the finish, and I ran one seed each. Small differences might be noise.
- One surprise: on **evenly spread** data, a **random** half did about as well. When every fact is equally common, any subset that fits is as good as another.
- The link's in the README. **Go play with it.**

### 5.1 Demo walkthrough, click by click

The bullets above are the short version. This is the long one, for recording the demo live. Every number below is what the page shows on hover (greedy metric unless a step says otherwise). The 🔸 steps are optional; skip them to stay near three minutes.

**Setup, before you hit record**
- Open [josh-reed-dev.github.io/cram-less-to-fit-more](https://josh-reed-dev.github.io/cram-less-to-fit-more/). Light mode, browser zoom around 110%.
- Check there's **no yellow notice** under the title. If it says "Placeholder data", you're on the stub; hard-refresh.
- The three filters at the top are **Model size**, **Skew β**, and **Count a fact as correct by**. They don't follow you down the page, so you'll scroll back up to change them.
- Starting state: Model size **S**, Skew β **0 (uniform)**, correct by **greedy decoding (exact answer)**. That's the default on load.

**Step 1. Title and filters** *(Show: top of the page.)*
- Point at the title, then the three filters.
- Say: "This is my replication. Every number here is from a real training run. Up top I can pick the model size, how lopsided the data is, and how we score a correct answer."

**Step 2. §1 "How big is the suitcase?"** *(Show: the capacity box.)*
- On screen: "Model **S** has 103,488 parameters → … ≈ **7,788 facts**."
- Say: "Model S has about a hundred thousand parameters. At two bits each, and about twenty-seven bits per phone number, it can hold about **seventy-eight hundred** facts. That's the suitcase."

**Step 3. §2 "Overfill it": the predict prompt** *(Show: the 🤔 line above the chart.)*
- Read it: "If you give the model four times more facts than fit, will it answer more facts correctly, or fewer?"
- *(Pause one second.)*

**Step 4. §2 cliff chart, β = 0** *(Show: the chart.)*
- On screen: x is facts in the training set (3,894 / 7,788 / 15,576 / 31,153, so half, 1×, 2×, 4× capacity). Dashed line = capacity ≈ 7,788. Dotted line = every fact correct.
- Point at the **blue Full data line**: it sits on the dotted line at the first point, then falls.
- Hover the **last point (31,153)**. The box shows Full data **3**, Random prune **320**, LossH **4,636 (best α = 0.25)**, LossHF **3,501 (best α = 0.25)**.
- Say: "Under capacity, normal training gets almost **everything**. At four times capacity, it gets **three** facts. That's the **cliff**."
- Say: "The loss trick, with alpha a quarter, still gets about **forty-six hundred**. It doesn't reach the capacity line, but it doesn't fall off the cliff."
- 🔸 Click **Table view** under the chart to show the same numbers as a table, then click it closed.

**Step 5. Switch Skew β to 1** *(Scroll up. Set Skew β → "1 (very skewed)". Scroll back to §2.)*
- On screen: no cliff. The blue line slides down slowly instead.
- Hover the **last point (31,153)**: Full data **1,874**, Random prune **2,214**, LossH **2,973 (α = 0.75)**, LossHF **4,408 (α = 0.75)**.
- Say: "Now the data is lopsided, like real data. There's no cliff, because the common facts show up often enough to stick."
- Say: "But at four times capacity, LossHF gets about **forty-four hundred**. That's about **double** random pruning. So **which** facts you keep matters."

**Step 6. §3 "Find the sweet spot for α", β = 1** *(Scroll to §3. Leave β at 1.)*
- On screen: x is α (fraction of facts let through), the dashed blue line is full data. The **Facts in training set** dropdown starts at **31,153**.
- Point at the **yellow LossHF line**: it climbs to **4,408 at α = 0.75**. Random prune is the single orange dot at α = 0.5 (**2,214**). The dashed line says **full data: 1,874**.
- Say: "This is the knob. Alpha is how much you let through. On lopsided data, LossHF at alpha three-quarters beats both random and full training."

**Step 7. §3, β = 0, the peak moves** *(Scroll up. Set Skew β → "0 (uniform)". Scroll back to §3.)*
- Facts still **31,153**. On screen: LossH peaks at **α = 0.25 (4,636)**, then drops to almost nothing. Full data: **3**.
- Change **Facts in training set → 7,788** (1× capacity). Now the lines climb all the way right: LossHF **6,022 at α = 0.75**, full data **3,460**.
- Say: "With more data, the best alpha moves **left**. More facts, so you let a smaller share through. Same idea as the paper."
- 🔸 Change **Facts → 15,576** (2×). Random prune at α = 0.5 gets **3,486**, more than LossH at the same α (**3,086**).
- 🔸 Say: "One surprise. On evenly spread data, a random half does about as well. When every fact is equally common, any subset that fits is as good as another."

**Step 8. §4 "Which facts got packed?"** *(Scroll up. Set Skew β → "1 (very skewed)". Scroll to §4.)*
- Read the 🤔 prompt: "Which facts does LossHF train on less than full training does: the common ones, the rare ones, or both?"
- Leave **Facts** at **31,153**. Set **Compare full data with → "LossHF, α = 0.75"** (it starts on "Random prune, α = 0.5").
- On screen, two charts, both with frequency rank on a log x-axis (rank 1 = most common):
  - **Left, "Times trained on (per fact)":** the blue full-data line starts way higher on the left. Full trains the most common fact about **700,000** times; LossHF about **57,000**. In the middle (rank ~1,000 to 2,000) the yellow line is **above** the blue one. At the far right, both are low.
  - **Right, "% answered correctly":** both start at 100%. Blue falls off around rank 1,000. Yellow holds on much longer: around rank 2,000 it's about **67%** vs **36%**, and around rank 3,000 about **56%** vs **13%**. Past rank ~20,000, both are at zero.
- Say: "The answer is **both ends**. LossHF trains the common facts about **twelve times less**, because it already knows them cold."
- Say: "It spends that time on the **middle** facts, and those are the ones it now remembers. The rarest facts it gives up on, on purpose."

**Step 9. Switch Model size to M** *(Scroll up. Set Model size → M.)*
- Skew β jumps to **0 (uniform)** by itself. Model M only has uniform runs, and only Full data and LossH.
- §1 now says **403,584 parameters → ≈ 30,373 facts**. Say: "Model M is four times bigger, so it holds about **thirty thousand** facts."
- §2 cliff: hover the last point (**121,491**, 4×). Full data **0**, LossH **2,609 (α = 0.25)**. Say: "Same cliff on the bigger model."

**Step 10. §3, bigger model, bigger α** *(Scroll to §3.)*
- The Facts dropdown resets to **15,186**. Set **Facts in training set → 30,373**.
- On screen: LossH peaks at **α = 0.5 (16,258)**. Full data: **4,641**.
- Say: "Compare this with model S on about the same data, thirty-one thousand facts. The small model wanted alpha **a quarter**. The four-times bigger one wants **a half**."
- Say: "**The bigger model wants a bigger alpha.** That's the paper's main point, and it shows up even at this tiny scale."
- 🔸 Set **Facts → 15,186**. Full data **15,178**, better than any LossH point (best **11,946** at α = 0.75). Say: "And when everything fits, just train on all of it. Alpha one."

**Step 11 🔸. The metric toggle** *(Scroll up. Set Count a fact as correct by → "expected, as in the paper".)*
- Numbers drop a bit, most near the cliff. Model M at 30,373: LossH α = 0.5 goes from 16,258 to **16,050**. Model S, β = 0, 31,153: LossH goes from 4,636 to **3,433**. That's the "thirty-four hundred" in the README.
- Say: "This is the paper's scoring. It gives partial credit by confidence. The story doesn't change."
- Set it back to **greedy** if you keep recording.

**Step 12. Close out** *(Scroll back to the top.)*
- Say the honest caveats from above (tiny models, not trained to the finish, one seed each), then: "The link's in the README. **Go play with it.**"

### Wrap
- So: **cram less, fit more.**
- A full model can't learn everything. Choose what fits, and it'll actually remember it.
- Thanks for watching.

---

*AI use: Claude (Anthropic) drafted these notes from the README and a practice recording; Josh edits and delivers them.*
