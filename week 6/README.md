# Advanced NLP on BBC News — NER, Topic Modeling & Transfer Learning

An end-to-end advanced NLP pipeline over 2,225 BBC News articles spanning five editorial
sections. The project runs three independent systems on the same corpus — named entity
recognition, unsupervised topic discovery, and transfer-learning text classification — and
benchmarks four classification approaches on one shared held-out test set.

**Headline result: a fine-tuned DistilBERT reaches 98.33% accuracy / 0.9830 macro-F1**, and
unsupervised LDA independently rediscovers the five editorial sections at 89.1% purity
without ever seeing a label.

<p align="center">
  <img src="figures/07_model_leaderboard.png" width="900" alt="Model leaderboard and confusion matrix">
</p>

---

## Key Features

- **Three complete NLP systems, one corpus** — spaCy NER, LDA topic modeling with an NMF
  cross-check, and a four-way transfer-learning benchmark, all sharing the same cleaned and
  de-duplicated dataset.
- **Coherence metrics implemented from first principles** — `gensim` will not build on
  Python 3.14, so **C_NPMI, C_UMass and topic diversity are written from their mathematical
  definitions** against a binarised document-term matrix, with the formulas derived in
  markdown.
- **Topic count swept, not guessed** — k is chosen over the range 4–14 by a **selection rule
  declared before the results were seen** (maximise C_NPMI; among scores within 0.005 of the
  peak, prefer the smaller k). That rule independently selects **k = 5**.
- **Two transfer strategies, isolating where the value comes from** — the *same* DistilBERT
  backbone is run both frozen (feature extraction) and fine-tuned, so the gap between them is
  attributable to adaptation alone rather than to swapping models.
- **One split, shared by every model** — stratified 70/10/20. Validation drives XGBoost's
  early stopping and the transformer's checkpoint selection; the test set is untouched until
  final scoring.
- **Verified model persistence** — the saved artefact is reloaded from disk and its
  predictions asserted byte-identical to the in-memory model.
- **Eight figures on a CVD-validated palette** — colours checked programmatically for
  colour-blind separation, lightness band and chroma floor, with direct value labels
  throughout.

---

## Analytics Preview

| Corpus Overview | Entity Types |
|---|---|
| ![Corpus overview](figures/01_corpus_overview.png) | ![Entity types](figures/02_entity_types.png) |

| Entities by Category | Topic Count Sweep |
|---|---|
| ![Entities by category](figures/03_entity_by_category.png) | ![Topic sweep](figures/04_topic_count_sweep.png) |

| Topic Keywords | Topics vs Editorial Sections |
|---|---|
| ![Topic keywords](figures/05_topic_top_words.png) | ![Topic heatmap](figures/06_topic_category_heatmap.png) |

| Model Leaderboard & Confusion Matrix | Accuracy vs Compute Cost |
|---|---|
| ![Leaderboard](figures/07_model_leaderboard.png) | ![Cost vs accuracy](figures/08_cost_vs_accuracy.png) |

---

## Classification Results

Four approaches, one stratified 70/10/20 split, one held-out test set of **419 articles** that
no model touched during fitting or hyper-parameter selection. Ranked on macro-F1, which
weights all five sections equally regardless of class size.

| Rank | Model | Family | Accuracy | Macro-F1 | Macro-Precision | Macro-Recall | Train Cost | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | **DistilBERT fine-tuned** | Transfer (fine-tuned) | **98.33%** | **0.9830** | 0.9834 | 0.9828 | 22.9 min | **Saved for production** |
| 2 | DistilBERT features + LR | Transfer (frozen) | 96.66% | 0.9653 | 0.9650 | 0.9661 | 6.4 min | Benchmarked |
| 3 | TF-IDF + Logistic Regression | Classical | 96.42% | 0.9629 | 0.9629 | 0.9631 | 0.8 s | Baseline |
| 4 | TF-IDF + XGBoost | Classical | 93.79% | 0.9367 | 0.9360 | 0.9376 | 117 s | Baseline |

### Per-class performance of the winning model

| Section | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| business | 0.9703 | 0.9800 | 0.9751 | 100 |
| entertainment | 0.9863 | 0.9863 | 0.9863 | 73 |
| politics | 0.9753 | 0.9875 | 0.9814 | 80 |
| sport | 1.0000 | 0.9899 | **0.9949** | 99 |
| tech | 0.9848 | 0.9701 | 0.9774 | 67 |

---

## NER Results (Part 1)

spaCy `en_core_web_sm` extracted **80,950 entity mentions** — 21,669 unique, ≈38.7 per
article — across 18 entity types.

| Metric | Value |
|---|---|
| Total mentions | 80,950 |
| Unique entities | 21,669 |
| Mentions per article | 38.7 |
| Share held by PERSON + ORG + GPE | **61.3%** |

The per-category breakdown normalises to *mentions per article* rather than raw counts —
otherwise the chart would just re-measure how many articles each section contains. That split
the corpus into two families:

- **ORG-first sections** — business and tech, where the actors are companies.
- **PERSON-first sections** — sport, entertainment and politics, where the actors are people.

**Sport names the most places per article** of any section. That reads as a surprise until you
notice fixtures are inherently geographic: clubs are named for cities, tournaments for
countries, and every match report carries a venue.

---

## Topic Modeling Results (Part 2)

| Metric | LDA (final) | NMF (cross-check) |
|---|---|---|
| C_NPMI | 0.241 | 0.300 |
| C_UMass | −1.113 | — |
| Topic diversity | 0.90 | — |
| Purity vs true sections | **89.1%** | 88.5% |
| Adjusted Mutual Information | **0.740** | 0.730 |
| Adjusted Rand Index | 0.750 | — |

Per-section recovery: politics **95%**, sport 94%, entertainment 89%, business 84%, tech 84%.

Two methodological notes worth reading the notebook for:

- **Perplexity is computed and plotted but deliberately not used for selection.** It is known
  to anti-correlate with human interpretability (Chang et al., 2009, *Reading Tea Leaves*).
- **NMF is scored on the same reference corpus as LDA** so the coherence numbers are
  comparable. A different algorithm on different features (TF-IDF vs counts) recovering
  substantially the same structure is the strongest available evidence the topics are real
  and not an artefact of one model's inductive bias.

---

## Findings Worth Arguing About

**1. The transformer wins, but the margin is small and the cost is not.** Fine-tuning buys
**+2.0 macro-F1 points** over TF-IDF + logistic regression — for **1,700× the training time**
and a 268 MB artefact instead of a 12 MB one. If the deployment constraint were latency or
footprint rather than accuracy, the honest recommendation would be the linear model. Figure 8
is drawn specifically so that trade-off is visible rather than buried.

**2. Frozen embeddings barely beat TF-IDF (+0.24 F1).** This is the most informative number in
the table. It says the pre-trained *representations alone* are worth almost nothing here over
a good bag-of-words — essentially all of the transformer's advantage comes from **fine-tuning**.
Running both strategies is what makes that attributable; running only the fine-tune would have
credited the win to "BERT" in general.

**3. XGBoost lost to logistic regression.** Gradient boosting is usually the stronger classical
model, but on 40,530 sparse TF-IDF features with 1,464 training rows, trees must carve
axis-aligned splits through a space where the linear boundary is already close to correct.
High-dimensional sparse text is the one regime where the simpler model is genuinely better.

**4. Unsupervised topics recovered supervised categories at 89% purity.** LDA saw no labels and
still reproduced the newsroom's own section structure. Business and tech separate least (84%
each) — and their confusion is *semantic*, not model error. An article about a telecoms merger
is genuinely both.

**5. 88.2% of articles were truncated at 256 tokens, and it barely mattered.** The fine-tuned
model still reached 98.3% while discarding the tail of nearly every article — the inverted
pyramid of news writing showing up as a measurable property.

---

## Methodology

### Part 1 — Named Entity Recognition
`en_core_web_sm`, a transition-based NER model over 18 entity types. Text is cleaned for NER
**with case and punctuation preserved** — capitalisation is a primary NER feature, so the
aggressive lowercasing used for topic modeling would destroy it. Entities are normalised
(punctuation, leading articles and possessives stripped) and purely numeric labels
(`CARDINAL`, `DATE`, `MONEY`, …) are excluded from the "who/what/where" analysis.

### Part 2 — Topic Modeling
LDA (`batch` learning, 50 iterations) on a `CountVectorizer` DTM with `min_df=8`, `max_df=0.5`
and a journalese stop-word extension. Documents are lemmatised and filtered to content words
(`NOUN`, `VERB`, `ADJ`, `ADV`).

**The preprocessing asymmetry matters and is handled deliberately:** NER needs raw case and
punctuation; LDA needs lowercased lemmas. Both are harvested in a **single spaCy pass** —
entities *and* lemmas/POS from the same `nlp.pipe()` loop — so the corpus is only walked once.

### Part 3 — Transfer Learning
`distilbert-base-uncased`, `MAX_LEN=256`, 2 epochs, batch 16, LR 3e-5, 10% linear warmup, AdamW
with weight decay 0.01 excluded from bias/LayerNorm, gradient clipping at 1.0.

The fine-tune is a **plain PyTorch loop** — no `Trainer`, no `datasets` library — so every
hyper-parameter is visible rather than hidden in a config object, and the dependency list
stays short. Feature extraction uses **attention-masked mean pooling**, not `[CLS]`:
DistilBERT was pre-trained with masked language modelling only and has no
next-sentence-prediction objective, so its `[CLS]` token was never trained to summarise a
sequence.

---

## Project Structure

```
week 6/
├── notebooks/
│   ├── week6 advanced nlp.ipynb    # main deliverable — 66 cells, all outputs visible
│   └── _week6_src.py               # percent-format source the notebook is built from
├── data/
│   └── bbc-news-data.csv           # 2,225 BBC articles (tab-separated)
├── figures/
│   ├── 01_corpus_overview.png
│   ├── 02_entity_types.png
│   ├── 03_entity_by_category.png
│   ├── 04_topic_count_sweep.png
│   ├── 05_topic_top_words.png
│   ├── 06_topic_category_heatmap.png
│   ├── 07_model_leaderboard.png
│   └── 08_cost_vs_accuracy.png
├── model/
│   ├── best_transformer/           # fine-tuned DistilBERT (268 MB) — the winner
│   │   ├── config.json
│   │   ├── model.safetensors
│   │   ├── tokenizer.json
│   │   └── tokenizer_config.json
│   └── metadata.json               # labels, metrics, split sizes, seed, full leaderboard
├── _build_nb.py                    # percent-format → .ipynb converter
├── requirements.txt
└── README.md
```

---

## Dataset

**BBC News articles**, 2004–2005, five editorial sections.

| Property | Value |
|---|---|
| Raw rows | 2,225 |
| After de-duplication | **2,092** |
| Columns | `category`, `filename`, `title`, `content` |
| Null values | 0 |
| Duplicate articles removed | 133 |

| Section | Articles | Share |
|---|---|---|
| sport | 511 | 23.0% |
| business | 510 | 22.9% |
| politics | 417 | 18.7% |
| tech | 401 | 18.0% |
| entertainment | 386 | 17.3% |

> **A real gotcha:** the file is named `.csv` but is **tab-separated**. Reading it with pandas'
> default comma separator raises `ParserError: Expected 30 fields in line 7, saw 34`. It must
> be loaded with `sep="\t"`.

---

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Then open the notebook:

```bash
jupyter notebook "notebooks/week6 advanced nlp.ipynb"
```

Run all cells top to bottom. **Expected total runtime is roughly 40 minutes on CPU**, dominated
by three stages: the spaCy pass (~2 min), DistilBERT embedding (~6 min), and the fine-tune
(~23 min). No GPU is required.

### Behind an SSL-inspecting corporate proxy

If `spacy download` or the HuggingFace model download fails with
`SSLError: CERTIFICATE_VERIFY_FAILED`, your network is intercepting TLS. The notebook's first
cell already handles this at runtime:

```python
import truststore
truststore.inject_into_ssl()   # use the OS certificate store
```

For the spaCy model, install the wheel directly:

```bash
pip install --trusted-host github.com --trusted-host objects.githubusercontent.com \
  "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
```

---

## Using the Saved Model

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch, json

path = "model/best_transformer"
model = AutoModelForSequenceClassification.from_pretrained(path)
tokenizer = AutoTokenizer.from_pretrained(path)
model.eval()

text = "Shares in the telecoms group rose sharply after the merger was announced."
enc = tokenizer(text, truncation=True, max_length=256, return_tensors="pt")

with torch.no_grad():
    probs = model(**enc).logits.softmax(-1)[0]

labels = json.load(open("model/metadata.json"))["labels"]
pred = int(probs.argmax())
print(f"{labels[str(pred)]}  ({probs[pred]:.1%} confidence)")
```

`model/metadata.json` also carries the label order, the full leaderboard, the split sizes and
the seed — everything needed to interpret a prediction or reproduce the run.

---

## Limitations

- **2,092 articles is small** for fine-tuning a 66M-parameter model. The 98.3% figure comes
  from a single 419-article test set, so a ±1 point swing is within sampling noise. The
  fine-tuned/frozen *gap* is solid; the exact decimal is not.
- **One seed.** Every result is `SEED = 42`. Reporting mean ± std over several seeds would be
  more rigorous; it was traded away to keep the notebook runnable end-to-end on CPU.
- **BBC 2004–2005 only.** Entity distribution and vocabulary are anchored to that period —
  "Blair" and "Yukos" are frequent, "smartphone" and "streaming" absent. Nothing here should be
  assumed to transfer to a modern feed without re-evaluation.
- **`en_core_web_sm` is the small NER model** (~0.85 F1 on OntoNotes), so a meaningful minority
  of the 80,950 mentions are wrong or mis-typed. Aggregate patterns are robust to that;
  individual entity counts are not.
- **256-token truncation was measured on the fine-tune only.** Whether the frozen-feature model
  would close its gap at 512 tokens is untested.

---

## Future Work

1. **Cross-validated evaluation** with multiple seeds, reporting confidence intervals rather
   than point estimates.
2. **Hierarchical or dynamic topic modeling** to find sub-structure inside each section —
   "football" versus "cricket" inside sport.
3. **Entity linking** on top of NER, resolving "Blair", "Tony Blair" and "the Prime Minister"
   to one canonical node so the entity graph becomes queryable.
4. **Distillation or quantisation** of the fine-tuned model — keeping the +2 points of accuracy
   without the 268 MB artefact, directly addressing finding 1.

---

## Tech Stack

`pandas` · `numpy` · `scikit-learn` · `spaCy` · `transformers` · `PyTorch` · `XGBoost` ·
`matplotlib` · `seaborn` · `joblib`

---

*Week 6 — ITSimplera Institute AI/ML Internship*
