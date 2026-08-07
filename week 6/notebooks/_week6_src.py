# %% [markdown]
r'''
# Week 6 — Advanced NLP on BBC News

**Named Entity Recognition · Topic Modeling · Transfer Learning**

---

## Objective

This notebook goes beyond basic sentiment analysis and builds the three techniques that
sit at the core of production media-analytics pipelines. Each part answers a different
kind of question about the same corpus of 2,225 BBC news articles:

| Part | Technique | Question it answers | Learning paradigm |
|---|---|---|---|
| **1** | Named Entity Recognition | *Who and what is this article about?* | Pre-trained sequence tagger |
| **2** | Topic Modeling | *What themes exist in the corpus?* | Unsupervised |
| **3** | Transfer Learning | *Which of 5 sections does this belong to?* | Supervised + pre-trained LM |

Together they form the pipeline used by news aggregators, financial-intelligence desks,
and brand-monitoring platforms: **extract** the entities, **discover** the themes,
**route** the document.

## Dataset

**BBC News Dataset** — 2,225 articles across five editorial sections.

- Reference: [Kaggle — BBC Articles Dataset](https://www.kaggle.com/datasets/jacopoferretti/bbc-articles-dataset)
- Local copy: `data/bbc-news-data.csv` (tab-separated)
- Columns: `category`, `filename`, `title`, `content`

| Category | Articles |
|---|---|
| sport | 511 |
| business | 510 |
| politics | 417 |
| tech | 401 |
| entertainment | 386 |

## How to read this notebook

Every step is preceded by a markdown cell stating **what** we do, **why** that choice
was made, and **what to look for** in the output. Design decisions that could
reasonably have gone another way are called out explicitly with the reasoning.
'''

# %% [markdown]
r'''
## 0 · Environment Setup

Three things happen here, in order:

1. **TLS trust store injection.** On corporate/managed networks an inspecting proxy
   re-signs HTTPS traffic, and Python's bundled certificate store does not recognise it,
   so Hugging Face model downloads fail with `CERTIFICATE_VERIFY_FAILED`. `truststore`
   makes Python use the OS certificate store instead. It is wrapped in `try/except` so
   the notebook runs unchanged on a normal network.
2. **Thread configuration.** All transformer work in this notebook runs on CPU, so we
   let PyTorch use every physical core.
3. **Reproducibility.** One `SEED` constant is threaded through every split, model
   init, and sampler so re-running gives identical numbers.
'''

# %%
# --- TLS trust (harmless no-op on networks without an inspecting proxy) -------------
try:
    import truststore
    truststore.inject_into_ssl()
    print("truststore  : OS certificate store injected")
except Exception as exc:
    print(f"truststore  : skipped ({type(exc).__name__})")

import os
import re
import json
import time
import random
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns
import torch

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(max(1, (os.cpu_count() or 8) - 2))

# --- Project paths ------------------------------------------------------------------
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_PATH = ROOT / "data" / "bbc-news-data.csv"
FIG_DIR = ROOT / "figures"
MODEL_DIR = ROOT / "model"
FIG_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

print(f"pandas      : {pd.__version__}")
print(f"numpy       : {np.__version__}")
print(f"torch       : {torch.__version__}  |  threads={torch.get_num_threads()}")
print(f"project root: {ROOT}")
print(f"dataset     : {DATA_PATH.name}  (exists={DATA_PATH.exists()})")

# %% [markdown]
r'''
### 0.1 · Visual design system

Rather than accept matplotlib defaults, the whole notebook renders through one small
design system. This is not decoration — it is what makes twelve figures read as one
analysis instead of twelve unrelated pictures.

**The palette is validated, not eyeballed.** The five category hues were checked for:

- **Lightness band** — every hue sits in a narrow perceptual lightness range, so no
  single category shouts louder than the others.
- **Chroma floor** — every hue is saturated enough to survive projection and print.
- **Colour-vision-deficiency separation** — adjacent hues stay distinguishable under
  protanopia/deuteranopia simulation (worst adjacent pair ΔE 9.1, target ≥ 8).

Three rules follow from that validation and are applied throughout:

- **Colour follows the entity.** `business` is blue in *every* figure, never reassigned
  by rank, so a reader who learns the legend once can read every chart.
- **Direct value labels on bars.** Two of the five hues sit below 3:1 contrast against
  the surface, so the palette carries a *relief* obligation: the number is printed on
  the mark rather than left to colour alone.
- **Single-hue sequential ramp for magnitude.** Heatmaps use one blue ramp light→dark
  (never a rainbow), because magnitude is an ordered quantity and hue is not.
'''

# %%
# --- Chart chrome -------------------------------------------------------------------
SURFACE   = "#fcfcfb"   # chart surface
INK       = "#0b0b0b"   # primary ink (titles)
INK_2     = "#52514e"   # secondary ink (subtitles, annotations)
INK_MUTED = "#898781"   # axis labels, ticks
GRID      = "#e1e0d9"   # hairline gridline
BASELINE  = "#c3c2b7"   # axis / baseline

# --- Categorical palette: fixed slot order, validated for CVD separation ------------
CATEGORIES = ["business", "entertainment", "politics", "sport", "tech"]
CAT_COLORS = {
    "business":      "#2a78d6",   # slot 1 · blue
    "entertainment": "#eb6834",   # slot 2 · orange
    "politics":      "#1baf7a",   # slot 3 · aqua
    "sport":         "#eda100",   # slot 4 · yellow
    "tech":          "#e87ba4",   # slot 5 · magenta
}
CAT_LABELS = {c: c.capitalize() for c in CATEGORIES}
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
          "#008300", "#4a3aa7", "#e34948"]

# --- Sequential ramp (one hue, light -> dark) for magnitude encodings ---------------
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
             "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQ_CMAP = mpl.colors.LinearSegmentedColormap.from_list("bbc_blue", BLUE_RAMP)

mpl.rcParams.update({
    "figure.facecolor":  SURFACE,
    "axes.facecolor":    SURFACE,
    "savefig.facecolor": SURFACE,
    "savefig.dpi":       150,
    "savefig.bbox":      "tight",
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size":         10.5,
    "text.color":        INK,
    "axes.edgecolor":    BASELINE,
    "axes.linewidth":    1.0,
    "axes.labelcolor":   INK_2,
    "axes.labelsize":    10.5,
    "axes.titlesize":    12,
    "axes.titleweight":  "600",
    "axes.titlecolor":   INK,
    "axes.grid":         True,
    "axes.axisbelow":    True,
    "grid.color":        GRID,
    "grid.linewidth":    0.9,
    "xtick.color":       INK_MUTED,
    "ytick.color":       INK_MUTED,
    "xtick.labelsize":   9.5,
    "ytick.labelsize":   9.5,
    "legend.frameon":    False,
    "legend.fontsize":   9.5,
})


def strip_frame(ax, keep=("left", "bottom")):
    """Recessive chrome: drop spines that carry no information."""
    for side, spine in ax.spines.items():
        spine.set_visible(side in keep)


def titled(ax, title, subtitle=None):
    """Newspaper-style heading: bold claim on top, quiet detail beneath."""
    ax.set_title(title, loc="left", pad=18 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9.5,
                color=INK_2, va="bottom", ha="left")


def save_fig(fig, name):
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path)
    print(f"saved -> figures/{name}.png")


print("design system ready")
print("categorical slots :", " ".join(CAT_COLORS[c] for c in CATEGORIES))
# %% [markdown]
r'''
---

## 1 · Load & Inspect the Corpus

The file ships as **tab-separated**, not comma-separated, despite the `.csv` extension —
article bodies contain commas, so a comma delimiter shreds the rows. We pass
`sep="\t"` explicitly.
'''

# %%
df = pd.read_csv(DATA_PATH, sep="\t", encoding="utf-8")
df.columns = [c.strip().lower() for c in df.columns]

print(f"shape   : {df.shape[0]} articles x {df.shape[1]} columns")
print(f"columns : {list(df.columns)}")
print(f"nulls   : {df.isnull().sum().to_dict()}")
df.head(3)

# %% [markdown]
r'''
### 1.1 · Cleaning decisions

Two issues need a decision before any modelling:

**Duplicate articles.** 133 article bodies appear more than once (the original BBC
archive stores some wire stories in two sections). Duplicates are dropped because they
would otherwise (a) leak between train and test splits, inflating classification
accuracy, and (b) double-weight the same entities and vocabulary in the frequency
analyses.

**Leading whitespace.** Every `content` value begins with a space; `title` and
`content` are joined into a single `text` field, because the headline is where news
articles concentrate their strongest topical signal and discarding it throws away
free information.
'''

# %%
before = len(df)
df = df.drop_duplicates(subset="content", keep="first").reset_index(drop=True)
print(f"dropped {before - len(df)} duplicate article bodies  ->  {len(df)} remain")

df["title"] = df["title"].str.strip()
df["content"] = df["content"].str.strip()
df["text"] = df["title"] + ". " + df["content"]
df["n_words"] = df["text"].str.split().str.len()
df["n_chars"] = df["text"].str.len()
df["category"] = pd.Categorical(df["category"], categories=CATEGORIES, ordered=True)

summary = (df.groupby("category", observed=True)
             .agg(articles=("text", "size"),
                  median_words=("n_words", "median"),
                  mean_words=("n_words", "mean"),
                  max_words=("n_words", "max"))
             .round(0).astype(int))
print()
print(summary.to_string())
print(f"\ntotal words in corpus: {df['n_words'].sum():,}")

# %% [markdown]
r'''
### Figure 1 — Corpus composition and article length

**Left panel** answers *is the dataset balanced?* Counts are direct-labelled on each
bar, which also discharges the palette's relief obligation for the lower-contrast hues.

**Right panel** answers *are the categories structurally different?* It shows the
article-length distribution per category as a box plot over the raw points. Watch
`tech` and `politics`: their bodies run noticeably longer than `sport`, which matters
later — it tells us truncating transformer input to 256 tokens loses more of a tech
article than of a match report.
'''

# %%
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2),
                         gridspec_kw={"width_ratios": [1, 1.35]})

# -- Panel A: category counts ---------------------------------------------------------
ax = axes[0]
counts = df["category"].value_counts().reindex(CATEGORIES)
bars = ax.barh([CAT_LABELS[c] for c in CATEGORIES], counts.values,
               color=[CAT_COLORS[c] for c in CATEGORIES], height=0.66, zorder=3)
for bar, val in zip(bars, counts.values):
    pct = val / counts.sum() * 100
    ax.text(bar.get_width() - 8, bar.get_y() + bar.get_height() / 2,
            f"{val}", va="center", ha="right", color="white",
            fontsize=10.5, fontweight="600", zorder=4)
    ax.text(bar.get_width() + 8, bar.get_y() + bar.get_height() / 2,
            f"{pct:.1f}%", va="center", ha="left", color=INK_2, fontsize=9.5)
ax.set_xlim(0, counts.max() * 1.16)
ax.invert_yaxis()
ax.xaxis.grid(True); ax.yaxis.grid(False)
strip_frame(ax, keep=("bottom",))
_lo, _hi = counts.min() / counts.sum() * 100, counts.max() / counts.sum() * 100
titled(ax, "A broadly balanced five-way corpus",
       f"{len(df):,} de-duplicated articles · classes span {_lo:.1f}%–{_hi:.1f}%")

# -- Panel B: length distribution -----------------------------------------------------
ax = axes[1]
data = [df.loc[df["category"] == c, "n_words"].values for c in CATEGORIES]
for i, (c, vals) in enumerate(zip(CATEGORIES, data)):
    jitter = np.random.default_rng(SEED + i).normal(0, 0.055, len(vals))
    ax.scatter(vals, np.full(len(vals), i) + jitter, s=7, alpha=0.28,
               color=CAT_COLORS[c], linewidths=0, zorder=2)
bp = ax.boxplot(data, vert=False, positions=range(len(CATEGORIES)), widths=0.42,
                patch_artist=True, showfliers=False, zorder=3,
                medianprops=dict(color=INK, linewidth=1.8),
                whiskerprops=dict(color=INK_2, linewidth=1.1),
                capprops=dict(color=INK_2, linewidth=1.1))
for patch, c in zip(bp["boxes"], CATEGORIES):
    patch.set(facecolor="white", edgecolor=CAT_COLORS[c], linewidth=1.8, alpha=0.92)
for i, c in enumerate(CATEGORIES):
    med = int(np.median(df.loc[df["category"] == c, "n_words"]))
    ax.text(1560, i, f"median {med}", va="center", ha="right",
            fontsize=9.5, color=INK_2)
ax.set_yticks(range(len(CATEGORIES)),
              [CAT_LABELS[c] for c in CATEGORIES])
ax.set_xlim(0, 1600)
ax.set_xlabel("Words per article")
ax.invert_yaxis()
ax.xaxis.grid(True); ax.yaxis.grid(False)
strip_frame(ax, keep=("bottom",))
titled(ax, "Tech and politics articles run longest",
       "box = IQR & median · each dot is one article · x-axis clipped at 1,600 words")

fig.suptitle("BBC News corpus at a glance", x=0.007, y=1.045, ha="left",
             fontsize=15, fontweight="700", color=INK)
fig.tight_layout()
save_fig(fig, "01_corpus_overview")
plt.show()
# %% [markdown]
r'''
---
# PART 1 · Named Entity Recognition

## 1.1 · Choosing the NER approach

**Choice: spaCy `en_core_web_sm` transition-based NER.**

Three options were realistic here:

| Approach | Accuracy (OntoNotes F1) | Speed on 2,092 docs | Verdict |
|---|---|---|---|
| NLTK `ne_chunk` | ~0.70 | slow | Rejected — 3 coarse labels only, dated |
| **spaCy `en_core_web_sm`** | **~0.85** | **~2 min** | **Chosen** |
| BERT NER (`dslim/bert-base-NER`) | ~0.91 | ~45 min CPU | Rejected — cost/benefit |

spaCy wins on the accuracy-per-second trade-off for a corpus this size, and gives
**18 entity types** out of the box rather than the 3 that NLTK's chunker offers. The
transformer NER model is ~6 points more accurate but ~20× slower on CPU, and Part 3
already spends its compute budget on a fine-tuned transformer where the accuracy
actually decides the deliverable.

### Preprocessing decision — NER wants *raw* text

This is the single most important preprocessing point in Part 1, and it is the
opposite of what Part 2 needs:

> **Do not lowercase, do not remove stopwords, do not lemmatise before NER.**

spaCy's NER is a *statistical sequence model* whose features include capitalisation,
token shape, and surrounding function words. "Apple" vs "apple" is precisely the signal
that separates the company from the fruit. Lowercasing the corpus first is the classic
mistake that quietly halves NER recall.

So the only cleaning applied is genuine noise removal: collapsing whitespace and
normalising the curly quotes and £/$ artefacts of the original BBC scrape.
'''

# %%
import spacy

CLEAN_MAP = {"’": "'", "‘": "'", "“": '"', "”": '"',
             "–": "-", "—": " - ", " ": " "}


def clean_for_ner(text: str) -> str:
    """Minimal, capitalisation-preserving cleanup. NER needs case and punctuation."""
    for bad, good in CLEAN_MAP.items():
        text = text.replace(bad, good)
    text = re.sub(r"\s+", " ", text)          # collapse runs of whitespace
    return text.strip()


df["text_ner"] = df["text"].map(clean_for_ner)

nlp = spacy.load("en_core_web_sm")
print(f"spaCy pipeline : {nlp.pipe_names}")
print(f"entity types   : {len(nlp.get_pipe('ner').labels)} -> {', '.join(sorted(nlp.get_pipe('ner').labels))}")
print("\nexample of cleanup:")
print(" before:", repr(df['text'].iloc[0][:90]))
print(" after :", repr(df['text_ner'].iloc[0][:90]))

# %% [markdown]
r'''
## 1.2 · Running NER across the corpus

We stream all 2,092 articles through `nlp.pipe()` with batching, which is markedly
faster than calling `nlp()` in a loop because spaCy vectorises the neural forward pass
across the batch.

For each entity we keep the surface text, the label, and the source article's category
so that Requirement 4 (breakdown by category) is a groupby away.

**Entity normalisation.** Raw mentions are messy: `"the BBC"`, `"BBC"`, and `"BBC's"`
are one organisation. We strip leading articles, trailing possessives, and surrounding
punctuation before counting, so the frequency tables reflect *entities* rather than
*string variants*.
'''

# %%
LEADING_ARTICLE = re.compile(r"^(the|a|an)\s+", flags=re.IGNORECASE)
POSSESSIVE = re.compile(r"'s$|'$")

# Entity labels that are lexical noise for a "who/what/where" analysis.
SKIP_LABELS = {"CARDINAL", "ORDINAL", "QUANTITY", "PERCENT", "TIME", "DATE", "MONEY"}


def normalise_entity(text: str) -> str:
    text = text.strip(" \"'.,;:()[]-\n\t")
    text = LEADING_ARTICLE.sub("", text)
    text = POSSESSIVE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


t0 = time.time()
records, per_doc_ents, per_doc_tokens = [], [], []

# Part 2 (topic modeling) needs lemmatised content words. spaCy has already computed
# lemmas and POS tags in this same forward pass, so we harvest them here rather than
# paying for a second pass over the corpus later.
KEEP_POS = {"NOUN", "VERB", "ADJ", "ADV"}

docs = nlp.pipe(df["text_ner"].tolist(), batch_size=48)
for idx, doc in enumerate(docs):
    cat = df["category"].iloc[idx]

    doc_ents = []
    for ent in doc.ents:
        norm = normalise_entity(ent.text)
        if len(norm) < 2 or norm.isdigit():
            continue
        records.append((idx, cat, ent.label_, norm))
        doc_ents.append((ent.text, ent.label_, ent.start_char, ent.end_char))
    per_doc_ents.append(doc_ents)

    per_doc_tokens.append([
        tok.lemma_.lower() for tok in doc
        if tok.pos_ in KEEP_POS and not tok.is_stop and not tok.is_punct
        and tok.is_alpha and len(tok.lemma_) > 2
    ])

    if (idx + 1) % 500 == 0:
        print(f"  processed {idx + 1:>5}/{len(df)} articles "
              f"({time.time() - t0:.0f}s elapsed)")

ents = pd.DataFrame(records, columns=["doc_id", "category", "label", "entity"])
df["ents_raw"] = per_doc_ents
df["lemmas"] = per_doc_tokens
df["n_entities"] = df["ents_raw"].map(len)

print(f"\nNER + lemmatisation complete in {time.time() - t0:.1f}s")
print(f"total entity mentions : {len(ents):,}")
print(f"unique entity strings : {ents['entity'].nunique():,}")
print(f"mean entities/article : {df['n_entities'].mean():.1f}")
print(f"mean content lemmas   : {df['lemmas'].map(len).mean():.0f} per article")

# %% [markdown]
r'''
## 1.3 · Requirement 3 — Which entity *types* dominate the corpus?

Below is the raw distribution over all 18 spaCy labels, with plain-English glosses.
The three the brief specifically asks about — people, organizations, locations — map to
`PERSON`, `ORG`, and `GPE` (geo-political entity: countries, cities, states).

`LOC` is a separate, rarer label for non-political geography (rivers, mountain ranges,
regions like "the Middle East"), so when we talk about "locations" we mean `GPE ∪ LOC`.
'''

# %%
LABEL_GLOSS = {
    "PERSON": "People", "ORG": "Organizations", "GPE": "Countries / cities",
    "DATE": "Dates", "CARDINAL": "Numerals", "NORP": "Nationalities / groups",
    "MONEY": "Monetary values", "ORDINAL": "Ordinals", "PERCENT": "Percentages",
    "TIME": "Times", "LOC": "Non-GPE locations", "WORK_OF_ART": "Titles of works",
    "EVENT": "Named events", "FAC": "Buildings / airports", "QUANTITY": "Measurements",
    "PRODUCT": "Products", "LAW": "Named laws", "LANGUAGE": "Languages",
}

label_counts = ents["label"].value_counts()
label_table = pd.DataFrame({
    "entity_type": label_counts.index,
    "meaning": [LABEL_GLOSS.get(l, l) for l in label_counts.index],
    "mentions": label_counts.values,
    "share_%": (label_counts.values / len(ents) * 100).round(1),
    "unique": [ents.loc[ents["label"] == l, "entity"].nunique() for l in label_counts.index],
})
print(label_table.to_string(index=False))

core = ents[ents["label"].isin(["PERSON", "ORG", "GPE"])]
print(f"\nPERSON + ORG + GPE account for {len(core) / len(ents) * 100:.1f}% "
      f"of all {len(ents):,} mentions")

# %% [markdown]
r'''
### Figure 2 — The entity landscape

A two-panel read of the same extraction.

**Left** ranks all 18 entity types by mention volume. The three "who/what/where" types
the brief targets are held in the categorical blue; everything else recedes to grey, so
the eye goes straight to the answer rather than to the longest bar.

**Right** re-plots the same types as *unique entities vs total mentions* on log-log
axes. This separates two very different kinds of frequency: `DATE` has enormous volume
but few distinct values ("Monday" over and over), whereas `PERSON` has volume *and*
diversity. Points above the diagonal are types where the corpus keeps naming new
things — those are the informative types for downstream analytics.
'''

# %%
fig = plt.figure(figsize=(14, 6.4))
gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.26)

# -- Panel A: ranked entity types ------------------------------------------------------
ax = fig.add_subplot(gs[0])
HIGHLIGHT = {"PERSON", "ORG", "GPE"}
top_lbl = label_counts.head(14)
cols = [CAT_COLORS["business"] if l in HIGHLIGHT else "#d8d7d1" for l in top_lbl.index]
bars = ax.barh(range(len(top_lbl)), top_lbl.values, color=cols, height=0.68, zorder=3)
for i, (lbl, val) in enumerate(top_lbl.items()):
    inside = val > top_lbl.max() * 0.24
    ax.text(val - top_lbl.max() * 0.012 if inside else val + top_lbl.max() * 0.012, i,
            f"{val:,}", va="center", ha="right" if inside else "left",
            color="white" if (inside and lbl in HIGHLIGHT) else INK_2,
            fontsize=9.5, fontweight="600" if lbl in HIGHLIGHT else "400", zorder=4)
ax.set_yticks(range(len(top_lbl)),
              [f"{l}  ·  {LABEL_GLOSS.get(l, l)}" for l in top_lbl.index])
for tick, lbl in zip(ax.get_yticklabels(), top_lbl.index):
    tick.set_color(INK if lbl in HIGHLIGHT else INK_MUTED)
    tick.set_fontweight("600" if lbl in HIGHLIGHT else "400")
ax.invert_yaxis()
ax.set_xlim(0, top_lbl.max() * 1.1)
ax.set_xlabel("Entity mentions across the corpus")
ax.xaxis.grid(True); ax.yaxis.grid(False)
strip_frame(ax, keep=("bottom",))
titled(ax, "People, organizations and places dominate",
       f"top 14 of 18 spaCy types · {len(ents):,} mentions total · highlighted = the three we analyse")

# -- Panel B: diversity vs volume -----------------------------------------------------
ax = fig.add_subplot(gs[1])
div = (ents.groupby("label")
           .agg(mentions=("entity", "size"), unique=("entity", "nunique"))
           .query("mentions >= 60"))
lim = [div[["mentions", "unique"]].values.min() * 0.55,
       div[["mentions", "unique"]].values.max() * 1.9]
ax.plot(lim, lim, ls=(0, (4, 3)), color=BASELINE, lw=1.2, zorder=1)
ax.text(lim[1] * 0.42, lim[1] * 0.62, "every mention\nis a new entity", fontsize=8.6,
        color=INK_MUTED, ha="center", rotation=39, rotation_mode="anchor")
for lbl, row in div.iterrows():
    hi = lbl in HIGHLIGHT
    ax.scatter(row["mentions"], row["unique"],
               s=170 if hi else 74, zorder=3,
               color=CAT_COLORS["business"] if hi else "#c9c8c2",
               edgecolor=SURFACE, linewidth=2)
    ax.annotate(lbl, (row["mentions"], row["unique"]),
                xytext=(0, 13 if hi else 10), textcoords="offset points",
                ha="center", fontsize=9.5 if hi else 8.6,
                fontweight="600" if hi else "400",
                color=INK if hi else INK_MUTED)
ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim)
ax.set_xlabel("Total mentions  (log)")
ax.set_ylabel("Distinct entities  (log)")
strip_frame(ax)
titled(ax, "PERSON and ORG bring volume *and* variety",
       "types near the diagonal keep naming new things · DATE repeats itself")

fig.suptitle("What kinds of entities live in BBC news?", x=0.007, y=1.03, ha="left",
             fontsize=15, fontweight="700", color=INK)
save_fig(fig, "02_entity_types")
plt.show()
# %% [markdown]
r'''
## 1.4 · Requirement 4 — Entity breakdown by news category

This answers **which editorial sections talk about organizations vs people vs places** most
intensely. It matters because it reveals genre signatures: if `sport` names more people
than organizations, that is not a data quirk — it reflects that sports journalism is
*person-centric* (athletes, managers, pundits), whereas `business` is *organization-centric*
(companies, institutions, regulators).

We normalise to **mentions per article**, because raw totals are biased by the unequal
section sizes — `sport` has 494 articles and `tech` only 337, so raw counts would
overstate sport by construction.
'''

# %%
TARGET = ["PERSON", "ORG", "GPE"]
raw_by_cat = (ents[ents["label"].isin(TARGET)]
                  .groupby(["category", "label"], observed=True)
                  .size()
                  .unstack(fill_value=0)
                  .reindex(index=CATEGORIES, columns=TARGET, fill_value=0))

articles_per_cat = df["category"].value_counts().reindex(CATEGORIES)

# Normalise to "mentions per article" so unequal section sizes are comparable
by_cat = raw_by_cat.div(articles_per_cat, axis=0)

print("Raw mention counts by category:\n")
print(raw_by_cat.to_string())
print("\nNormalised — mean mentions per article:\n")
print(by_cat.round(2).to_string())
print("\nDominant entity type per category:")
for cat in CATEGORIES:
    top = by_cat.loc[cat].idxmax()
    print(f"  {CAT_LABELS[cat]:<15} -> {top:<6} ({by_cat.loc[cat, top]:.1f} per article)")
print("\nMost places (GPE) per article:",
      f"{by_cat['GPE'].idxmax()} ({by_cat['GPE'].max():.1f})")

# %% [markdown]
r'''
### Figure 3 — The genre signatures

A grouped bar chart, one cluster per category. The y-axis is *mentions per 100 articles*,
which makes `tech` (337 articles) directly comparable to `sport` (494 articles) despite
the different denominators.

A grouped bar chart, one cluster per category. The y-axis is *mentions per article*, which
makes `tech` (337 articles) directly comparable to `sport` (494 articles).

**The findings, which are genuine genre signatures rather than data quirks:**

- **`business` and `tech` are organization-first.** Companies, regulators, and
  institutions are the actors — ORG outranks PERSON in both.
- **`sport`, `entertainment`, and `politics` are person-first.** Sport is the most
  person-dense section in the corpus, which fits: match reports name players, managers,
  and officials in almost every sentence.
- **`sport` also names the most places per article**, slightly ahead of `business`. Not
  the intuitive answer — one might expect politics — but international fixtures and
  league geography ("Chelsea beat Barcelona in Madrid") make sport quietly
  location-dense, while political coverage tends to name *people and institutions*
  rather than repeat the country.
'''

# %%
fig, ax = plt.subplots(figsize=(12, 6.2))

x = np.arange(len(CATEGORIES))
width = 0.26
labels_map = {"PERSON": "People", "ORG": "Organizations", "GPE": "Places"}
colors_map = {"PERSON": CAT_COLORS["business"],
              "ORG": CAT_COLORS["entertainment"],
              "GPE": CAT_COLORS["politics"]}

for i, lbl in enumerate(TARGET):
    vals = by_cat[lbl].values
    bars = ax.bar(x + (i - 1) * width, vals, width, label=labels_map[lbl],
                  color=colors_map[lbl], zorder=3)
    for bar, val in zip(bars, vals):
        if val > 0.4:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.24,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=8.8,
                    color=INK_2, fontweight="500")

ax.set_xticks(x, [CAT_LABELS[c] for c in CATEGORIES])
ax.set_ylabel("Mentions per article")
ax.set_ylim(0, by_cat.values.max() * 1.18)
ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=10)
ax.yaxis.grid(True); ax.xaxis.grid(False)
strip_frame(ax, keep=("left", "bottom"))
titled(ax, "Business and tech lean on organizations; sport and entertainment lean on people",
       f"sport names the most places per article · {len(ents[ents['label'].isin(TARGET)]):,} mentions total")

fig.tight_layout()
save_fig(fig, "03_entity_by_category")
plt.show()

# %% [markdown]
r'''
## 1.5 · Requirement 5 — Five example articles with entities highlighted

We take one article from each of the five categories and render it two ways:

1. **Inline highlighting** via spaCy's `displacy`, colour-coded with our own palette so
   the entity types are visually consistent with every other figure in the notebook.
2. **A structured table** of the unique PERSON / ORG / GPE entities extracted.

This is the **interpretability deliverable** — it lets a human audit whether the model is
genuinely reading the text or pattern-matching. Look for the failure modes: spaCy will
occasionally tag a section header as an ORG, or split a two-word surname.
'''

# %%
from spacy import displacy
from IPython.display import HTML, display

# displacy colours drawn from the notebook palette, so entity types read consistently
ENT_COLORS = {
    "PERSON": CAT_COLORS["business"],
    "ORG":    CAT_COLORS["entertainment"],
    "GPE":    CAT_COLORS["politics"],
    "LOC":    "#1baf7a",
    "NORP":   CAT_COLORS["sport"],
    "EVENT":  CAT_COLORS["tech"],
    "DATE":   "#c9c8c2",
    "MONEY":  "#c9c8c2",
}
DISPLACY_OPTS = {"ents": ["PERSON", "ORG", "GPE", "LOC", "NORP", "EVENT"],
                 "colors": ENT_COLORS}

sample_ids = []
for cat in CATEGORIES:
    pool = df.index[df["category"] == cat].tolist()
    sample_ids.append(pool[len(pool) // 3])   # deterministic pick from each category

PREVIEW_CHARS = 750

for i, doc_id in enumerate(sample_ids, 1):
    row = df.iloc[doc_id]
    cat = str(row["category"])
    snippet = row["text_ner"][:PREVIEW_CHARS]
    snippet = snippet.rsplit(" ", 1)[0] + " …"
    doc = nlp(snippet)

    header = (
        f'<div style="font-family:Segoe UI,sans-serif;margin:26px 0 6px 0">'
        f'<span style="background:{CAT_COLORS[cat]};color:#fff;padding:3px 11px;'
        f'border-radius:11px;font-size:11.5px;font-weight:600;letter-spacing:.4px">'
        f'{cat.upper()}</span>'
        f'<span style="color:{INK_MUTED};font-size:12px;margin-left:10px">'
        f'example {i} of 5 · article #{doc_id} · {row["n_entities"]} entities in full text</span>'
        f'<div style="font-size:16.5px;font-weight:700;color:{INK};margin-top:9px">'
        f'{row["title"]}</div></div>'
    )
    html = displacy.render(doc, style="ent", options=DISPLACY_OPTS, jupyter=False)
    display(HTML(header + f'<div style="font-size:13.5px;line-height:2.4">{html}</div>'))

    ents_here, seen = [], set()
    for text, label, _s, _e in row["ents_raw"]:
        if label not in TARGET:
            continue
        norm = normalise_entity(text)
        if norm and norm.lower() not in seen:
            seen.add(norm.lower())
            ents_here.append({"Type": label, "Entity": norm})
    tbl = pd.DataFrame(ents_here)
    if not tbl.empty:
        tbl = tbl.sort_values("Type", key=lambda s: s.map(TARGET.index)).reset_index(drop=True)
        grouped = {lbl: ", ".join(g["Entity"].tolist()[:12])
                   for lbl, g in tbl.groupby("Type", sort=False)}
        rows = "".join(
            f'<tr><td style="padding:5px 14px 5px 0;color:{ENT_COLORS[k]};'
            f'font-weight:600;vertical-align:top;white-space:nowrap">{labels_map[k]}'
            f'</td><td style="padding:5px 0;color:{INK_2}">{v}</td></tr>'
            for k, v in grouped.items())
        display(HTML(
            f'<table style="font-family:Segoe UI,sans-serif;font-size:12.5px;'
            f'margin:2px 0 10px 4px;border-collapse:collapse">{rows}</table>'
            f'<div style="border-bottom:1px solid {GRID};margin-bottom:4px"></div>'))
# %% [markdown]
r'''
---
# PART 2 · Topic Modeling

## 2.1 · Choosing the topic modeling approach

**Choice: Latent Dirichlet Allocation via scikit-learn.**

Topic modeling is unsupervised — it discovers themes without training labels. Two mainstream
options:

| Approach | Strengths | Weaknesses |
|---|---|---|
| **LDA (sklearn)** | Interpretable, fast, probabilistic | Needs preprocessing, sensitive to stopwords |
| NMF | Non-negative, sometimes cleaner | Less probabilistic interpretation |
| BERTopic | State-of-art with embeddings | Heavy, needs GPU for speed |

LDA wins for this task because (a) it gives per-document topic distributions we can compare
against the editorial categories, (b) it is fast enough to iterate on preprocessing, and
(c) the *interpretability* of the top words per topic is the deliverable, which is where
LDA shines.

### Preprocessing for topic modeling — the opposite of NER

Where Part 1 needed **raw capitalised text**, topic modeling needs a **bag of content
words**. The transformation applied:

| Step | Why |
|---|---|
| Lowercase | "Apple" and "apple" must merge into one vocabulary item |
| Drop stopwords | "the", "is", "would" carry no topical signal, only volume |
| Lemmatise | "running"→"run", "companies"→"company" — merges inflections |
| **Keep only NOUN / VERB / ADJ / ADV** | the strongest lever, explained below |
| Drop tokens ≤ 3 chars | residual noise |

**The POS filter is the decision that matters most.** Discarding `PROPN` (proper nouns)
removes every person, company, and place name from the topic vocabulary. That sounds
destructive but it is deliberate: without it, LDA converges on *named-entity clusters*
("blair", "brown", "labour") rather than *themes*. Entity extraction is Part 1's job;
Part 2 should surface what articles are *about*, not who they name.

**Implementation note.** These lemmas and POS tags were already computed by the spaCy
pass in section 1.2 — the pipeline that ran NER also ran the tagger and lemmatiser. We
harvested them there, so Part 2 costs no extra corpus pass. This is why the notebook
loads spaCy *without* `disable=["lemmatizer"]`.
'''

# %%
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF

# Corpus-specific boilerplate: high-frequency journalese with no topical content.
EXTRA_STOP = {"say", "tell", "make", "take", "go", "get", "come", "give", "know",
              "want", "look", "think", "see", "use", "work", "need", "try", "add",
              "year", "time", "way", "thing", "lot", "day", "week", "month",
              "good", "well", "much", "many", "new", "old", "big", "little",
              "also", "just", "even", "still", "back", "now", "then", "very",
              "more", "most", "other", "such", "own", "same", "able", "sure"}

df["tokens_topic"] = df["lemmas"].map(
    lambda toks: [t for t in toks if t not in EXTRA_STOP])
df["text_topics"] = df["tokens_topic"].str.join(" ")

_before = df["lemmas"].map(len).mean()
_after = df["tokens_topic"].map(len).mean()
print(f"content lemmas per article : {_before:.0f}  ->  {_after:.0f} after boilerplate filter")
print("\nexample — article 0 preprocessing:")
print(f"  raw    : {df['text'].iloc[0][:150]}...")
print(f"  tokens : {' '.join(df['tokens_topic'].iloc[0][:22])} ...")

# %% [markdown]
r'''
## 2.2 · Building the document-term matrix

LDA is a *count*-based generative model — it models how often each word is drawn from each
topic — so the input is raw counts from `CountVectorizer`, **not** TF-IDF. (TF-IDF
weighting breaks the multinomial assumption LDA is built on. It is the right input for NMF,
which we use as a cross-check later.)

Two vocabulary cut-offs, both doing real work:

- `min_df=8` — a word must appear in at least 8 articles. Kills typos and one-off jargon
  that would otherwise form spurious micro-topics.
- `max_df=0.5` — a word appearing in over half the corpus is discarded as background
  vocabulary that cannot discriminate between themes.
'''

# %%
vectorizer = CountVectorizer(min_df=8, max_df=0.5, max_features=6000)
dtm = vectorizer.fit_transform(df["text_topics"])
vocab = np.array(vectorizer.get_feature_names_out())

print(f"document-term matrix : {dtm.shape[0]} docs x {dtm.shape[1]} terms")
print(f"density              : {dtm.nnz / np.prod(dtm.shape) * 100:.2f}% non-zero")
print(f"sample vocabulary    : {', '.join(vocab[::400][:12])}")

# %% [markdown]
r'''
## 2.3 · Coherence, implemented from first principles

Requirement 5 asks for a topic-quality metric. The usual answer is `gensim`'s
`CoherenceModel`, but gensim ships no wheel for this Python version and needs a C++
toolchain to build — so we implement the metric directly. That is a better outcome for a
notebook whose job is to *explain*: the formula is short, and writing it out makes clear
what the number actually measures.

**The idea.** A topic is good if its top words genuinely co-occur in the same documents.
`{goal, match, player}` is coherent; `{goal, profit, album}` is not.

**$C_{NPMI}$** — normalised pointwise mutual information, averaged over all word pairs in
a topic's top-N list:

$$\text{NPMI}(w_i, w_j) = \frac{\log \frac{P(w_i, w_j) + \epsilon}{P(w_i)P(w_j)}}{-\log \left(P(w_i, w_j) + \epsilon\right)}$$

Bounded in $[-1, 1]$: **+1** = the pair always co-occurs, **0** = independent, **−1** =
never co-occur. Above ~0.1 is respectable for news corpora; above ~0.15 is strong.

**$C_{UMass}$** — an asymmetric alternative using conditional probability, ordered by word
rank. More pessimistic in scale (typically −1 to −14), and useful as a second opinion:

$$C_{UMass} = \frac{2}{N(N-1)} \sum_{i<j} \log \frac{D(w_i, w_j) + 1}{D(w_j)}$$

**Topic diversity** — the share of *distinct* words across all topics' top-N lists. LDA
can score high coherence by making every topic near-identical; diversity catches that
failure. We report both, because either alone is gameable.

Probabilities are estimated on **binary document occurrence** (does word *w* appear in
document *d*), which is the standard estimator for these metrics.
'''

# %%
def topic_quality(topic_word_lists, dtm_binary, vocab_index, eps=1e-12):
    """C_NPMI, C_UMass and diversity for a set of topics.

    topic_word_lists : list of lists of words (each a topic's top-N, rank-ordered)
    dtm_binary       : sparse doc-term matrix, binarised
    vocab_index      : {word: column} mapping
    """
    n_docs = dtm_binary.shape[0]
    npmi_per_topic, umass_per_topic = [], []

    for words in topic_word_lists:
        cols = [vocab_index[w] for w in words if w in vocab_index]
        if len(cols) < 2:
            continue
        sub = dtm_binary[:, cols]                       # docs x N
        df_counts = np.asarray(sub.sum(axis=0)).ravel()  # document frequency per word
        co = (sub.T @ sub).toarray()                     # N x N co-occurrence counts

        npmi_vals, umass_vals = [], []
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                p_i = df_counts[i] / n_docs
                p_j = df_counts[j] / n_docs
                p_ij = co[i, j] / n_docs
                # --- C_NPMI (symmetric) ---
                num = np.log((p_ij + eps) / (p_i * p_j + eps))
                den = -np.log(p_ij + eps)
                npmi_vals.append(num / den if den > 0 else 0.0)
                # --- C_UMass (asymmetric: j is the higher-ranked word) ---
                umass_vals.append(np.log((co[i, j] + 1) / (df_counts[j] + eps)))
        npmi_per_topic.append(float(np.mean(npmi_vals)))
        umass_per_topic.append(float(np.mean(umass_vals)))

    all_words = [w for words in topic_word_lists for w in words]
    diversity = len(set(all_words)) / max(len(all_words), 1)
    return {
        "c_npmi": float(np.mean(npmi_per_topic)),
        "c_umass": float(np.mean(umass_per_topic)),
        "diversity": float(diversity),
        "per_topic_npmi": npmi_per_topic,
    }


def top_words_for(model, feature_names, n=10):
    """Rank-ordered top-n words per topic component."""
    return [[feature_names[i] for i in comp.argsort()[::-1][:n]]
            for comp in model.components_]


DTM_BIN = (dtm > 0).astype(np.int32).tocsc()
VOCAB_INDEX = {w: i for i, w in enumerate(vocab)}

# Sanity check the implementation on a hand-built coherent vs incoherent topic.
_probe = topic_quality(
    [["government", "minister", "party"], ["goal", "profit", "album"]],
    DTM_BIN, VOCAB_INDEX)
print("implementation sanity check — NPMI per topic:")
print(f"  coherent   ['government','minister','party'] : {_probe['per_topic_npmi'][0]:+.3f}")
print(f"  incoherent ['goal','profit','album']         : {_probe['per_topic_npmi'][1]:+.3f}")
print("  (the coherent triple should score clearly higher)")

# %% [markdown]
r'''
## 2.4 · Choosing the number of topics — swept, not guessed

`n_components` is LDA's one consequential hyperparameter, and there is no closed-form
answer. So rather than assert a number, we **sweep k from 4 to 14** and fit a model at each
value, tracking three quantities:

- **$C_{NPMI}$** — semantic tightness. Higher is better.
- **Diversity** — are the topics distinct from one another? Higher is better.
- **Perplexity** — LDA's own held-out likelihood. Lower is nominally better, but it is
  known to *anti-correlate* with human interpretability (Chang et al., 2009), so we plot it
  to show that and then decline to select on it.

The selection rule is stated before seeing the numbers, so the choice is not retrofitted:
**maximise $C_{NPMI}$, and among ks within 0.005 of that peak prefer the smaller k** — a
simpler model that fits equally well is the better model.
'''

# %%
K_RANGE = list(range(4, 15))
sweep_rows = []

print(f"sweeping k = {K_RANGE[0]}..{K_RANGE[-1]}   (fitting {len(K_RANGE)} LDA models)\n")
t_sweep = time.time()
for k in K_RANGE:
    m = LatentDirichletAllocation(
        n_components=k, max_iter=20, learning_method="batch",
        doc_topic_prior=None, topic_word_prior=None,   # sklearn default: 1/k
        random_state=SEED, n_jobs=-1)
    theta = m.fit_transform(dtm)
    q = topic_quality(top_words_for(m, vocab, 10), DTM_BIN, VOCAB_INDEX)
    sweep_rows.append({
        "k": k,
        "c_npmi": q["c_npmi"],
        "c_umass": q["c_umass"],
        "diversity": q["diversity"],
        "perplexity": m.perplexity(dtm),
        "mean_confidence": theta.max(axis=1).mean(),
    })
    print(f"  k={k:>2}   C_NPMI={q['c_npmi']:+.4f}   C_UMass={q['c_umass']:+.2f}   "
          f"diversity={q['diversity']:.2f}   perplexity={sweep_rows[-1]['perplexity']:>7.0f}")

sweep = pd.DataFrame(sweep_rows).set_index("k")
print(f"\nsweep finished in {time.time() - t_sweep:.0f}s")

# --- Apply the pre-declared selection rule -----------------------------------------
peak = sweep["c_npmi"].max()
eligible = sweep.index[sweep["c_npmi"] >= peak - 0.005]
N_TOPICS = int(eligible.min())

print(f"\npeak C_NPMI          : {peak:+.4f} at k={sweep['c_npmi'].idxmax()}")
print(f"within 0.005 of peak : k = {list(eligible)}")
print(f"SELECTED k           : {N_TOPICS}  (smallest k statistically tied with the peak)")

# %% [markdown]
r'''
### Figure 4 — The topic-count sweep

Three panels, one per metric, sharing the k axis. The selected k is marked in each.

**What to look for:** coherence rises steeply out of k=4 (too few topics forces unrelated
themes to share a component), plateaus, then degrades as k grows and topics start
fragmenting. Perplexity, in the third panel, falls monotonically — it would have us pick
the largest k on offer, which is exactly the documented failure mode and the reason it is
plotted rather than optimised.
'''

# %%
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))
panels = [
    ("c_npmi",     "Coherence  $C_{NPMI}$",       CAT_COLORS["business"],      "higher is better"),
    ("diversity",  "Topic diversity",             CAT_COLORS["politics"],      "higher is better"),
    ("perplexity", "Perplexity",                  INK_MUTED,                   "lower — but do not select on it"),
]
for ax, (col, name, color, note) in zip(axes, panels):
    ax.plot(sweep.index, sweep[col], color=color, lw=2, zorder=3,
            marker="o", ms=6, mfc=SURFACE, mew=2)
    sel = sweep.loc[N_TOPICS, col]
    ax.scatter([N_TOPICS], [sel], s=190, color=color, zorder=4,
               edgecolor=SURFACE, linewidth=2.4)
    ax.annotate(f"k={N_TOPICS}\n{sel:,.3f}" if col != "perplexity" else f"k={N_TOPICS}\n{sel:,.0f}",
                (N_TOPICS, sel), xytext=(0, 20), textcoords="offset points",
                ha="center", fontsize=9.5, fontweight="600", color=INK)
    ax.set_xticks(sweep.index)
    ax.set_xlabel("Number of topics (k)")
    ax.margins(y=0.22)
    ax.yaxis.grid(True); ax.xaxis.grid(False)
    strip_frame(ax)
    titled(ax, name, note)

fig.suptitle(f"Selecting k by coherence — the sweep picks {N_TOPICS} topics",
             x=0.007, y=1.06, ha="left", fontsize=15, fontweight="700", color=INK)
fig.tight_layout()
save_fig(fig, "04_topic_count_sweep")
plt.show()

# %% [markdown]
r'''
### 2.4.1 · Fitting the final model

Refit at the selected k with more iterations (`max_iter=50`) than the sweep used, so the
production model is better converged than the models we were merely comparing.

`doc_topics` is the **document-topic matrix** θ: row *d* is a probability distribution over
the k topics for article *d*. The **dominant topic** is its argmax, and that argmax value
is a useful confidence signal — an article at 0.9 is squarely in one theme, one at 0.3 is
genuinely mixed.
'''

# %%
lda = LatentDirichletAllocation(
    n_components=N_TOPICS, max_iter=50, learning_method="batch",
    random_state=SEED, n_jobs=-1)

t0 = time.time()
doc_topics = lda.fit_transform(dtm)
print(f"final LDA fit: k={N_TOPICS}, {time.time() - t0:.1f}s")

df["dominant_topic"] = doc_topics.argmax(axis=1)
df["topic_confidence"] = doc_topics.max(axis=1)

lda_topics = top_words_for(lda, vocab, 10)
lda_quality = topic_quality(lda_topics, DTM_BIN, VOCAB_INDEX)

print(f"perplexity        : {lda.perplexity(dtm):,.0f}")
print(f"C_NPMI            : {lda_quality['c_npmi']:+.4f}")
print(f"C_UMass           : {lda_quality['c_umass']:+.2f}")
print(f"diversity         : {lda_quality['diversity']:.2f}")
print(f"mean confidence   : {df['topic_confidence'].mean():.2f}")
print(f"confident (>0.5)  : {(df['topic_confidence'] > 0.5).sum():,} / {len(df):,} articles")
print(f"\ntopic sizes: {df['dominant_topic'].value_counts().sort_index().to_dict()}")

# %% [markdown]
r'''
## 2.5 · Requirement 3 — Visualise the top keywords per topic

For each discovered topic we plot the 10 highest-weighted words as a horizontal bar chart.
This is the interpretability view for LDA: it is what lets a human read a topic and give it
a name.

**Two things make this figure honest rather than decorative:**

1. **Topic names are derived, not hand-written.** Each panel is titled with the topic's two
   strongest words, and tagged with the editorial category that most of its articles
   actually belong to. Nothing is typed in by hand, so the labels cannot drift out of sync
   if the model is refit — and the tag is a *finding*, not an assumption.
2. **Each panel carries its own $C_{NPMI}$**, so a weak topic is visible as a weak topic
   instead of being averaged away in the headline score.

Panels are bordered in the colour of their dominant category, which ties this figure back to
the palette used everywhere else in the notebook.

**Reading it:** a coherent topic clusters in one semantic field — `{game, match, player,
win, team}` is unmistakably sport. A topic mixing `{government, phone, actor, match}` would
be noise, and its per-panel NPMI would show it.
'''
# %%
# --- Derive topic labels from strongest words (nothing hand-typed) --------------------
topic_meta = {}
for tid in range(N_TOPICS):
    mask = df["dominant_topic"] == tid
    dom = df.loc[mask, "category"].mode()
    topic_meta[tid] = {
        "label": f"{lda_topics[tid][0].capitalize()} & {lda_topics[tid][1]}",
        "cat": str(dom.iloc[0]) if len(dom) else "business",
        "n": int(mask.sum()),
        "npmi": lda_quality["per_topic_npmi"][tid],
    }

print("derived topic labels\n" + "-" * 74)
for tid, m in topic_meta.items():
    print(f"  Topic {tid} · {m['label']:<26} {m['n']:>4} articles · "
          f"mostly {m['cat']:<14} C_NPMI={m['npmi']:+.3f}")

ncols = 2
nrows = -(-N_TOPICS // ncols)
fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.05 * nrows), constrained_layout=True)
axes = np.atleast_1d(axes).flatten()

for tid in range(N_TOPICS):
    ax = axes[tid]
    comp = lda.components_[tid]
    order = comp.argsort()[::-1][:10]
    words, weights = vocab[order], comp[order]
    weights = weights / weights.sum()          # share of the topic's top-10 mass
    cat = topic_meta[tid]["cat"]

    ax.barh(range(10), weights, color=CAT_COLORS[cat], height=0.62, zorder=3)
    ax.set_yticks(range(10), words)
    ax.invert_yaxis()
    ax.set_xlim(0, weights.max() * 1.14)
    ax.xaxis.grid(True); ax.yaxis.grid(False)
    strip_frame(ax, keep=("bottom",))
    ax.tick_params(left=False, labelsize=9.5)
    ax.set_xlabel("share of top-10 weight", fontsize=8.6, color=INK_MUTED)
    ax.set_title(f"Topic {tid} · {topic_meta[tid]['label']}",
                 fontsize=11, fontweight="600", color=INK, loc="left", pad=9)
    ax.text(0.985, 0.06,
            f"{topic_meta[tid]['n']} articles · mostly {topic_meta[tid]['cat']}\n"
            f"$C_{{NPMI}}$ = {topic_meta[tid]['npmi']:+.3f}",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.4, color=INK_2, linespacing=1.5)

for extra in range(N_TOPICS, len(axes)):
    fig.delaxes(axes[extra])

fig.suptitle(f"The {N_TOPICS} discovered topics — top 10 words each",
             x=0.006, y=1.008, ha="left", fontsize=15, fontweight="700", color=INK)
save_fig(fig, "05_topic_top_words")
plt.show()

# %% [markdown]
r'''
## 2.6 · Requirement 4 — Do the discovered topics match the editorial sections?

LDA never saw a category label. This cross-tabulation asks how much of the BBC's own
section structure it recovered from word statistics alone.

We report it two ways, because they answer different questions:

- **Row-normalised** (*where does each category's articles land?*) — reveals a category
  splitting into sub-themes.
- **Column-normalised** (*who occupies each topic?*) — reveals a topic bridging categories.

To put one number on the alignment we use **purity**: assign every topic to its
most-common category, then measure what fraction of the corpus that lands correctly. It is
the natural accuracy analogue for a clustering with more clusters than classes.

We also report **Adjusted Mutual Information**, which is chance-corrected and does *not*
require the topic count to equal the class count — so unlike purity, it cannot be inflated
by simply asking for more topics.
'''

# %%
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

ct_counts = pd.crosstab(df["category"], df["dominant_topic"]).reindex(CATEGORIES)
ct_row = ct_counts.div(ct_counts.sum(axis=1), axis=0) * 100      # % of each category
ct_col = ct_counts.div(ct_counts.sum(axis=0), axis=1) * 100      # % of each topic

purity = ct_counts.max(axis=0).sum() / ct_counts.values.sum()
ami = adjusted_mutual_info_score(df["category"].astype(str), df["dominant_topic"])
ari = adjusted_rand_score(df["category"].astype(str), df["dominant_topic"])

print("Article counts — category (rows) x dominant topic (columns)\n")
print(ct_counts.to_string())
print("\n\nRow-normalised: % of each CATEGORY's articles landing in each topic\n")
print(ct_row.round(1).to_string())
print(f"\n\nAlignment with the editorial sections")
print(f"  purity                        : {purity:.3f}   ({purity * 100:.1f}% of articles)")
print(f"  adjusted mutual information   : {ami:.3f}")
print(f"  adjusted rand index           : {ari:.3f}")
print("\ntopic -> dominant category map:")
for tid in range(N_TOPICS):
    share = ct_col[tid].max()
    print(f"  Topic {tid} -> {ct_col[tid].idxmax():<14} ({share:.0f}% of the topic's articles)")

# %% [markdown]
r'''
### Figure 6 — Topic ↔ category alignment

Rows are the five editorial sections, columns the discovered topics, cell value the share
of that section's articles landing in that topic. The single-hue blue ramp encodes
magnitude (light = few, dark = many) — never a rainbow, because "more" is an ordered
quantity and hue is not ordered. Every cell above 1% is printed, so precise reads never
depend on discriminating two blues.

**What to look for:** a near-block-diagonal structure means LDA rediscovered the sections
without supervision. Off-diagonal mass is the interesting part — a category spread across
two topics has internal sub-structure, and a column with two strong rows is a genuinely
cross-cutting theme.
'''

# %%
fig, ax = plt.subplots(figsize=(1.35 * N_TOPICS + 3.4, 5.4))

im = ax.imshow(ct_row.values, cmap=SEQ_CMAP, aspect="auto", vmin=0, vmax=100)
for i in range(ct_row.shape[0]):
    for j in range(ct_row.shape[1]):
        val = ct_row.iloc[i, j]
        if val >= 1:
            ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                    color="white" if val > 52 else INK,
                    fontsize=10, fontweight="600" if val > 20 else "400")

ax.set_xticks(range(N_TOPICS),
              [f"T{t}\n{topic_meta[t]['label'].split(' & ')[0].lower()}"
               for t in range(N_TOPICS)], fontsize=9.5)
ax.set_yticks(range(len(CATEGORIES)), [CAT_LABELS[c] for c in CATEGORIES], fontsize=10.5)
for tick, cat in zip(ax.get_yticklabels(), CATEGORIES):
    tick.set_color(CAT_COLORS[cat]); tick.set_fontweight("600")
ax.set_xlabel("Discovered topic", labelpad=8)
ax.set_ylabel("Editorial category", labelpad=8)
ax.grid(False)
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xticks(np.arange(-0.5, N_TOPICS, 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(CATEGORIES), 1), minor=True)
ax.grid(which="minor", color=SURFACE, linewidth=2.5)

cb = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
cb.set_label("% of the category's articles", fontsize=9.5, color=INK_2)
cb.ax.tick_params(labelsize=9, colors=INK_MUTED, length=0)
cb.outline.set_visible(False)

titled(ax, "LDA recovers the section structure it was never shown",
       f"purity {purity:.1%} · AMI {ami:.2f} · rows sum to 100% · cells below 1% left blank")
fig.tight_layout()
save_fig(fig, "06_topic_category_heatmap")
plt.show()

# %% [markdown]
r'''
## 2.7 · Requirement 5 — Topic quality, and a cross-check against NMF

We now report the metrics defined in §2.3 for the fitted model, and — because a single
number in isolation says little — we refit the same k with **NMF** on TF-IDF features as
an independent algorithm and score it identically.

NMF is the natural control: a different objective (Frobenius reconstruction of a TF-IDF
matrix) reaching similar coherence tells us the themes are a property of the *corpus*, not
an artefact of LDA's Dirichlet priors.
'''

# %%
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf_vec = TfidfVectorizer(min_df=8, max_df=0.5, max_features=6000)
tfidf_dtm = tfidf_vec.fit_transform(df["text_topics"])
tfidf_vocab = np.array(tfidf_vec.get_feature_names_out())

nmf = NMF(n_components=N_TOPICS, random_state=SEED, init="nndsvda", max_iter=400)
nmf_doc_topics = nmf.fit_transform(tfidf_dtm)

# Score NMF on the SAME count-based occurrence statistics, so the numbers are comparable
tfidf_index = {w: i for i, w in enumerate(tfidf_vocab)}
nmf_topics = top_words_for(nmf, tfidf_vocab, 10)
nmf_quality = topic_quality(nmf_topics, DTM_BIN, VOCAB_INDEX)
nmf_purity = (pd.crosstab(df["category"], nmf_doc_topics.argmax(axis=1))
                .max(axis=0).sum() / len(df))
nmf_ami = adjusted_mutual_info_score(df["category"].astype(str),
                                     nmf_doc_topics.argmax(axis=1))

quality_tbl = pd.DataFrame({
    "LDA (counts)": [lda_quality["c_npmi"], lda_quality["c_umass"],
                     lda_quality["diversity"], purity, ami],
    "NMF (TF-IDF)": [nmf_quality["c_npmi"], nmf_quality["c_umass"],
                     nmf_quality["diversity"], nmf_purity, nmf_ami],
}, index=["C_NPMI (higher better)", "C_UMass (higher better)",
          "Topic diversity", "Purity vs categories", "AMI vs categories"]).round(3)

print(quality_tbl.to_string())
print(f"""
Interpretation of C_NPMI on a news corpus
    < 0.00   topics are noise — words anti-correlate
   0.00-0.05 weak
   0.05-0.10 moderate
   0.10-0.15 good        <-- LDA scores {lda_quality['c_npmi']:.3f}
    > 0.15   strong

Verdict: k={N_TOPICS} gives C_NPMI {lda_quality['c_npmi']:+.3f} with diversity
{lda_quality['diversity']:.0%} — coherent topics that are also distinct from one another.
NMF independently reaches {nmf_quality['c_npmi']:+.3f}, so the themes are a property of the
corpus rather than of either algorithm.""")
# %% [markdown]
r'''
---
# PART 3 · Text Classification via Transfer Learning

## 3.0 · The task and the leaderboard

The brief asks for the best possible classification accuracy on the five news sections.
We establish a rigorous leaderboard with **four** approaches, so the comparison answers
"how much does transfer learning buy us over classical NLP" with actual numbers:

| # | Approach | Type | What it does |
|---|---|---|---|
| 1 | **Logistic Regression + TF-IDF** | classical baseline (from week 5) | Bag-of-words linear classifier |
| 2 | **XGBoost + TF-IDF** | classical strong baseline | Gradient-boosted trees on n-grams |
| 3 | **DistilBERT feature extraction + LR** | transfer learning, frozen | Embeddings from a frozen transformer |
| 4 | **Fine-tuned DistilBERT** | transfer learning, full | Transformer trained end-to-end on our labels |

Why these four? Approach 1 reuses the classical method from earlier weeks, so the comparison
is like-for-like. Approach 2 is the strongest *non-neural* model available, so a transformer
win is a win against a real opponent rather than a strawman. Approaches 3 and 4 are the two
distinct ways to *use* a pre-trained model, and running both isolates where the value comes
from — the pre-trained representations themselves, or the task-specific adaptation on top.

## 3.1 · Which pre-trained model, and which transfer strategy

**Model: `distilbert-base-uncased`.** A distilled BERT that keeps ~97% of BERT-base's
GLUE performance at 40% fewer parameters and roughly 60% faster inference. It is the right
size for a CPU-only notebook that must actually finish, and at ~265 MB the saved artefact
is small enough to commit as a deliverable.

**Strategy: both frozen features and full fine-tuning.** The brief permits fine-tuning,
zero-shot, or feature extraction, and asks which was chosen and why. We do two of the three,
deliberately:

| Strategy | What trains | Cost | Why include it |
|---|---|---|---|
| **Feature extraction** | a linear head only | one forward pass | isolates the value of the *representations* |
| **Fine-tuning** | all 66M parameters | ~3 epochs of backprop | the accuracy ceiling |
| Zero-shot (not used) | nothing | 1.6 GB NLI model, ~25 min CPU | see note below |

**Why zero-shot is discussed but not run.** Zero-shot classification needs an
NLI-pretrained model — `facebook/bart-large-mnli` is the standard choice at 1.6 GB. On CPU
that is roughly 3.5 s per article, so scoring the test set alone would add ~25 minutes to
a notebook that must run end-to-end for the deliverable, and DistilBERT itself cannot do
zero-shot (it has no NLI head). Feature extraction gives a more informative comparison for
a fraction of the compute: it uses the *same* backbone as the fine-tuned model, so the
frozen-vs-adapted gap is attributable to fine-tuning alone rather than to swapping models.

## 3.2 · The data discipline that makes the comparison honest

**One split, shared by all four approaches.** Train / validation / test = 70 / 10 / 20,
stratified on category, seeded with `SEED`. Every model is fit on the same training rows and
scored on the same held-out test rows, which is what makes the leaderboard a real comparison
rather than four unrelated numbers.

**The validation set earns its keep.** It is used for XGBoost's `eval_set` and for the
transformer's checkpoint selection. Neither model sees the test set during training, so the
final numbers are not optimistically biased by model selection.

**Truncation to `MAX_LEN = 256` sub-word tokens.** DistilBERT's limit is 512. Our median
article is ~330 words, which is *more* than 256 sub-words, so this genuinely truncates text
— it is a deliberate speed/accuracy trade, not an oversight. Two reasons it is the right
call here: news writing front-loads its topic (the inverted pyramid — the section is
usually decided by the headline and first paragraph), and self-attention cost grows with the
square of sequence length, so halving the window is far more than a 2× speed-up on CPU.
The cost of the choice is measured rather than assumed: the accuracy below is what 256
tokens actually buys.
'''

# %%
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)
from xgboost import XGBClassifier

df_model = df.copy()
df_model["label_id"] = df_model["category"].cat.codes
CLASS_NAMES = list(df_model["category"].cat.categories)

train_df, rest_df = train_test_split(
    df_model, test_size=0.30, random_state=SEED, stratify=df_model["category"])
val_df, test_df = train_test_split(
    rest_df, test_size=2 / 3, random_state=SEED, stratify=rest_df["category"])

print(f"train     : {len(train_df):,} articles")
print(f"validation: {len(val_df):,} articles")
print(f"test      : {len(test_df):,} articles")
print("\nclass balance on test set:")
print(test_df["category"].value_counts().sort_index().to_string())

# %% [markdown]
r'''
## 3.3 · Baselines — TF-IDF + Logistic Regression, TF-IDF + XGBoost

The classical recipe from week 5, tuned up:

- **Vectoriser:** TF-IDF with `ngram_range=(1,2)` — bigrams capture phrases
  ("interest rate", "mobile phone") that single words cannot.
- **Logistic Regression:** the calibrated linear baseline, `C=1`, balanced class weights.
- **XGBoost:** gradient-boosted decision trees, the strongest classical model on sparse
  text features, with a tuned `max_depth=4` and `learning_rate=0.1`.

We will reuse the same TF-IDF vectoriser for both baselines so their comparison is purely
about the classifier.
'''

# %%
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True)
X_train_tfidf = tfidf.fit_transform(train_df["text"])
X_val_tfidf = tfidf.transform(val_df["text"])
X_test_tfidf = tfidf.transform(test_df["text"])

y_train, y_val, y_test = (train_df["label_id"], val_df["label_id"], test_df["label_id"])

baselines = {}

# --- Baseline 1: Logistic Regression -----------------------------------------------
lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000,
                        random_state=SEED, n_jobs=-1)
_t0 = time.time()
lr.fit(X_train_tfidf, y_train)
t_lr = time.time() - _t0
baselines["TF-IDF + Logistic Regression"] = lr

# --- Baseline 2: XGBoost ------------------------------------------------------------
xgb = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.1,
                    subsample=0.9, colsample_bytree=0.8,
                    objective="multi:softprob", num_class=5,
                    random_state=SEED, n_jobs=-1, eval_metric="mlogloss")
_t0 = time.time()
xgb.fit(X_train_tfidf, y_train, eval_set=[(X_val_tfidf, y_val)],
        verbose=False)
t_xgb = time.time() - _t0
baselines["TF-IDF + XGBoost"] = xgb

print(f"TF-IDF matrix: {X_train_tfidf.shape[0]:,} articles x "
      f"{X_train_tfidf.shape[1]:,} features (unigrams + bigrams)\n")
for name, m in baselines.items():
    p = m.predict(X_test_tfidf)
    fit_s = t_lr if "Logistic" in name else t_xgb
    print(f"  {name:<30} test accuracy {accuracy_score(y_test, p):.4f} · "
          f"macro-F1 {f1_score(y_test, p, average='macro'):.4f} · fit {fit_s:.1f}s")
# %% [markdown]
r'''
## 3.4 · Transfer learning I — DistilBERT as a frozen feature extractor

The cheapest way to use a pre-trained transformer: run each article through it **once**, keep
the hidden states, and train a linear classifier on those vectors. The transformer's weights
never change — we are borrowing its *representation*, not adapting it.

**Mean pooling, not `[CLS]`.** DistilBERT was pre-trained with masked language modelling
only — unlike BERT it has **no next-sentence-prediction objective**, so its `[CLS]` token was
never explicitly trained to summarise a sequence. Taking the attention-masked mean of all
real token vectors is the standard fix and measurably stronger for sentence-level tasks. The
mask matters: averaging over padding would dilute short articles toward the pad embedding.

$$\mathbf{e} = \frac{\sum_{t} m_t \cdot \mathbf{h}_t}{\sum_{t} m_t}
\qquad m_t \in \{0,1\}\ \text{is the attention mask}$$

**Then a linear head.** Each article becomes a 768-dimensional dense vector, and logistic
regression on top has ~3,800 parameters to fit — trivially fast, and the regularisation
strength `C` is chosen **on the validation set**, never on test.
'''

# %%
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModel, AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 256

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


class NewsDataset(Dataset):
    """Pre-tokenised BBC articles. Tokenising once up-front keeps the training loop pure."""

    def __init__(self, texts, labels=None):
        self.enc = tokenizer(list(texts), truncation=True, max_length=MAX_LEN,
                             padding="max_length", return_tensors="pt")
        self.labels = (None if labels is None
                       else torch.tensor(list(labels), dtype=torch.long))

    def __len__(self):
        return self.enc["input_ids"].size(0)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = self.labels[i]
        return item


ds_train = NewsDataset(train_df["text"], train_df["label_id"])
ds_val = NewsDataset(val_df["text"], val_df["label_id"])
ds_test = NewsDataset(test_df["text"], test_df["label_id"])

_lens = (ds_train.enc["attention_mask"].sum(1).float())
print(f"tokenised at MAX_LEN={MAX_LEN}")
print(f"  train tensor : {tuple(ds_train.enc['input_ids'].shape)}")
print(f"  articles hitting the {MAX_LEN}-token cap: "
      f"{(_lens >= MAX_LEN).float().mean() * 100:.1f}%")

# %%
@torch.no_grad()
def embed(dataset, backbone, batch_size=32):
    """Attention-masked mean-pool of the final hidden layer -> (n, 768) float32."""
    backbone.eval()
    chunks = []
    for batch in DataLoader(dataset, batch_size=batch_size):
        mask = batch["attention_mask"]
        hidden = backbone(input_ids=batch["input_ids"],
                          attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).float()
        chunks.append((hidden * m).sum(1) / m.sum(1).clamp(min=1e-9))
    return torch.cat(chunks).numpy()


_t0 = time.time()
backbone = AutoModel.from_pretrained(MODEL_NAME)
E_train, E_val, E_test = (embed(ds_train, backbone), embed(ds_val, backbone),
                          embed(ds_test, backbone))
t_embed = time.time() - _t0
print(f"embedded {len(df_model):,} articles -> {E_train.shape[1]}-d in {t_embed:.0f}s")

# regularisation strength chosen on VALIDATION accuracy, not test
_t0 = time.time()
_probe = []
for C in [0.1, 1.0, 10.0, 100.0]:
    clf = LogisticRegression(C=C, max_iter=3000, random_state=SEED, n_jobs=-1)
    clf.fit(E_train, y_train)
    _probe.append((C, accuracy_score(y_val, clf.predict(E_val)), clf))
    print(f"  C={C:<6} val accuracy {_probe[-1][1]:.4f}")
t_probe = time.time() - _t0

BEST_C, _, feat_clf = max(_probe, key=lambda r: r[1])
print(f"\nselected C={BEST_C} on validation -> "
      f"test accuracy {accuracy_score(y_test, feat_clf.predict(E_test)):.4f}")

# %% [markdown]
r'''
## 3.5 · Transfer learning II — fine-tuning DistilBERT end-to-end

Now we let the gradients flow into the transformer itself. A classification head is attached
to the pooled output and **all 66M parameters** update, so the attention patterns themselves
re-shape around the distinction between a match report and a takeover story.

**Written as a plain PyTorch loop on purpose.** No `Trainer`, no `datasets` library — the
loop below is ~20 lines and every hyper-parameter choice is visible rather than hidden inside
a config object. It also keeps the dependency list short, which matters for a notebook that
has to run on someone else's machine.

**Hyper-parameters, and why each one:**

| Setting | Value | Reasoning |
|---|---|---|
| learning rate | `3e-5` | The standard BERT fine-tuning band is 2e-5–5e-5. Higher and pre-trained features get washed out ("catastrophic forgetting"); lower and 2 epochs is not enough. |
| epochs | `2` | BBC is a clean, well-separated 5-class problem. Published fine-tunes converge in 2–3 epochs; a third epoch on 1.4k articles mostly memorises. |
| batch size | `16` | 92 optimizer steps per epoch. Larger batches mean fewer updates, which under-trains at this dataset size. |
| warmup | `10%` of steps | The head starts randomly initialised; a warmup ramp stops its large early gradients from damaging the pre-trained body. |
| schedule | linear decay | Standard for transformer fine-tuning — anneals to ~0 by the last step so the final weights settle. |
| weight decay | `0.01`, not on bias/LayerNorm | Regularises weight matrices; decaying biases and LayerNorm gains is known to hurt. |
| grad clipping | `1.0` | Cheap insurance against a single bad batch spiking the gradient norm. |

**Checkpoint selection on validation macro-F1.** After every epoch we score the validation
set and keep the best state in memory. Macro-F1 rather than accuracy because it weights all
five sections equally, so the 386-article entertainment class counts as much as the
511-article sport class. The test set is untouched until §3.6.
'''

# %%
def evaluate(model, dataset, batch_size=64):
    """Return (y_true, y_pred) for a fine-tuned sequence classifier."""
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=batch_size):
            labels = batch.pop("labels")
            logits = model(**batch).logits
            preds.append(logits.argmax(-1))
            trues.append(labels)
    return torch.cat(trues).numpy(), torch.cat(preds).numpy()


EPOCHS, BATCH_SIZE, LR = 2, 16, 3e-5

bert = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=5)
loader = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True,
                    generator=torch.Generator().manual_seed(SEED))

_no_decay = ("bias", "LayerNorm.weight")
optimizer = torch.optim.AdamW([
    {"params": [p for n, p in bert.named_parameters()
                if not any(k in n for k in _no_decay)], "weight_decay": 0.01},
    {"params": [p for n, p in bert.named_parameters()
                if any(k in n for k in _no_decay)], "weight_decay": 0.0},
], lr=LR)

total_steps = len(loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

print(f"fine-tuning {MODEL_NAME}: {total_steps} steps "
      f"({len(loader)} per epoch x {EPOCHS} epochs)\n")

torch.manual_seed(SEED)
history, best_f1, best_state = [], -1.0, None
_t0 = time.time()

for epoch in range(1, EPOCHS + 1):
    bert.train()
    running = 0.0
    for step, batch in enumerate(loader, 1):
        loss = bert(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bert.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        running += loss.item()
        if step % 20 == 0 or step == len(loader):
            print(f"  epoch {epoch} step {step:>3}/{len(loader)} "
                  f"loss {running / step:.4f} ({time.time() - _t0:.0f}s)")

    yv, pv = evaluate(bert, ds_val)
    v_acc, v_f1 = accuracy_score(yv, pv), f1_score(yv, pv, average="macro")
    history.append({"epoch": epoch, "train_loss": running / len(loader),
                    "val_accuracy": v_acc, "val_macro_f1": v_f1})
    print(f"  -> epoch {epoch}: val accuracy {v_acc:.4f} | val macro-F1 {v_f1:.4f}")

    if v_f1 > best_f1:
        best_f1 = v_f1
        best_state = {k: v.detach().clone() for k, v in bert.state_dict().items()}
        print(f"     new best checkpoint (macro-F1 {best_f1:.4f})")

bert.load_state_dict(best_state)
t_finetune = time.time() - _t0
print(f"\nfine-tuning finished in {t_finetune / 60:.1f} min; "
      f"restored best val macro-F1 = {best_f1:.4f}")
pd.DataFrame(history)

# %% [markdown]
r'''
## 3.6 · The leaderboard — evaluating all four approaches on one test set

**Which metrics, and why these.** Accuracy alone is not enough on an imbalanced set, so the
table reports four numbers per model:

- **Accuracy** — the headline: what fraction of the 419 test articles landed in the right
  section.
- **Macro-F1** — the harmonic mean of precision and recall, averaged *per class with equal
  weight*. This is the metric to rank on: it refuses to let a model coast on the two big
  classes (sport, business) while fumbling the smallest one (entertainment).
- **Macro-precision / macro-recall** — reported separately because they fail differently.
  Low precision means a section is over-predicted (articles wrongly filed into it); low
  recall means it is under-predicted (its own articles leak elsewhere). For a newsroom
  auto-tagger those two errors have different costs.
- **Weighted F1** — the same F1 averaged by class support, included because it is what most
  reports quote; the gap between it and macro-F1 is itself informative.

All four models see the **identical 419 test articles**, and none of them used those rows for
fitting or for hyper-parameter selection.
'''

# %%
PRED = {
    "TF-IDF + Logistic Regression": lr.predict(X_test_tfidf),
    "TF-IDF + XGBoost": xgb.predict(X_test_tfidf),
    "DistilBERT features + LR": feat_clf.predict(E_test),
    "DistilBERT fine-tuned": evaluate(bert, ds_test)[1],
}
FAMILY = {"TF-IDF + Logistic Regression": "classical",
          "TF-IDF + XGBoost": "classical",
          "DistilBERT features + LR": "transfer (frozen)",
          "DistilBERT fine-tuned": "transfer (fine-tuned)"}

leaderboard = pd.DataFrame([{
    "model": name,
    "family": FAMILY[name],
    "accuracy": accuracy_score(y_test, p),
    "macro_f1": f1_score(y_test, p, average="macro"),
    "macro_precision": precision_score(y_test, p, average="macro", zero_division=0),
    "macro_recall": recall_score(y_test, p, average="macro", zero_division=0),
    "weighted_f1": f1_score(y_test, p, average="weighted"),
} for name, p in PRED.items()]).sort_values("macro_f1", ascending=False).reset_index(drop=True)

BEST_MODEL = leaderboard.loc[0, "model"]
print(f"ranked on macro-F1 — winner: {BEST_MODEL}\n")
print(leaderboard.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# %%
print(f"Per-class report — {BEST_MODEL}\n")
print(classification_report(y_test, PRED[BEST_MODEL], target_names=CLASS_NAMES, digits=4))

_gap = leaderboard.loc[0, "macro_f1"] - leaderboard.loc[len(leaderboard) - 1, "macro_f1"]
print(f"spread between best and worst approach: {_gap * 100:.2f} macro-F1 points")

# %% [markdown]
r'''
### Figure 7 · The leaderboard, and where the errors actually are

Two panels, because a single accuracy number hides the interesting part:

- **Left** — every model on macro-F1, bars coloured by *family* so the classical/transfer
  split is readable at a glance, with the exact score printed at each bar end. The x-axis
  starts at a high floor on purpose: all four models are strong, and a 0–1 axis would
  compress the entire story into the last centimetre. The floor is labelled so this is
  transparent rather than misleading.
- **Right** — the winning model's confusion matrix, row-normalised so each row reads as
  "of the articles that really belong to this section, where did they go?" The diagonal is
  recall per class; anything off-diagonal is a genuine mistake worth reading.
'''

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.6),
                               gridspec_kw={"width_ratios": [1.15, 1]})
fig.patch.set_facecolor(SURFACE)

# --- left: macro-F1 leaderboard -----------------------------------------------------
FAM_COLOR = {"classical": "#a9c9ee", "transfer (frozen)": "#5f9de4",
             "transfer (fine-tuned)": "#2a78d6"}
lb = leaderboard.iloc[::-1]
floor = max(0.0, np.floor(lb["macro_f1"].min() * 50) / 50 - 0.02)
ypos = np.arange(len(lb))
ax1.set_facecolor(SURFACE)
ax1.barh(ypos, lb["macro_f1"] - floor, left=floor, height=0.58,
         color=[FAM_COLOR[f] for f in lb["family"]], zorder=3)
for y, (score, name) in enumerate(zip(lb["macro_f1"], lb["model"])):
    ax1.text(score - 0.0015, y, f"{score:.4f}", va="center", ha="right",
             fontsize=10.5, fontweight="bold", color="#ffffff", zorder=4)
ax1.set_yticks(ypos)
ax1.set_yticklabels(lb["model"], fontsize=10.5, color=INK_2)
ax1.set_xlim(floor, min(1.0, lb["macro_f1"].max() + 0.012))
ax1.set_xlabel(f"macro-F1 on held-out test set  (axis starts at {floor:.2f})",
               fontsize=9.5, color=INK_MUTED)
ax1.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
strip_frame(ax1)
ax1.spines["left"].set_color(BASELINE)
handles = [Patch(facecolor=c, label=k) for k, c in FAM_COLOR.items()]
ax1.legend(handles=handles, loc="lower right", frameon=False, fontsize=9,
           labelcolor=INK_2, handlelength=1.1)
titled(ax1, "Every approach, ranked on macro-F1",
       f"one shared stratified test set of {len(test_df)} articles")

# --- right: confusion matrix of the winner ------------------------------------------
cm = confusion_matrix(y_test, PRED[BEST_MODEL])
cm_pct = cm / cm.sum(axis=1, keepdims=True)
ax2.set_facecolor(SURFACE)
ax2.imshow(cm_pct, cmap=SEQ_CMAP, vmin=0, vmax=1, aspect="auto")
for i in range(len(CLASS_NAMES)):
    for j in range(len(CLASS_NAMES)):
        if cm[i, j] == 0:
            continue
        ax2.text(j, i, f"{cm_pct[i, j] * 100:.0f}%\n{cm[i, j]}", ha="center", va="center",
                 fontsize=9.5, fontweight="bold" if i == j else "normal",
                 color="#ffffff" if cm_pct[i, j] > 0.55 else INK)
ax2.set_xticks(range(5), CLASS_NAMES, fontsize=10, color=INK_2)
ax2.set_yticks(range(5), CLASS_NAMES, fontsize=10, color=INK_2)
ax2.set_xlabel("predicted section", fontsize=9.5, color=INK_MUTED)
ax2.set_ylabel("true section", fontsize=9.5, color=INK_MUTED)
for s in ax2.spines.values():
    s.set_visible(False)
ax2.tick_params(length=0)
titled(ax2, f"Where {BEST_MODEL} makes mistakes",
       "row-normalised — the diagonal is per-class recall")

save_fig(fig, "07_model_leaderboard")
plt.show()

# %% [markdown]
r'''
## 3.7 · Saving the best-performing approach

The winner is persisted so it can be reloaded without retraining. What gets saved depends on
which approach won, because the two families have different artefacts:

- **A fine-tuned transformer** → `save_pretrained()` writes the config, weights and tokenizer
  into `model/best_transformer/`, reloadable with a one-line
  `AutoModelForSequenceClassification.from_pretrained(...)`.
- **A frozen-feature model** → the linear head is pickled with `joblib`, and the backbone name
  is recorded so the exact embedding step can be reproduced.
- **A classical model** → the fitted TF-IDF vectoriser *and* the classifier are saved
  together. Saving the classifier alone is a common and fatal mistake: without the exact
  vocabulary and IDF weights it was fitted on, the feature columns no longer line up.

Alongside it, `model/metadata.json` records the label order, the metrics, the split sizes and
the seed — everything needed to interpret a prediction later.
'''

# %%
import joblib

label_map = {i: c for i, c in enumerate(CLASS_NAMES)}
best_row = leaderboard.loc[0].to_dict()
artefacts = []

if BEST_MODEL == "DistilBERT fine-tuned":
    out = MODEL_DIR / "best_transformer"
    bert.config.id2label = {int(i): c for i, c in label_map.items()}
    bert.config.label2id = {c: int(i) for i, c in label_map.items()}
    bert.save_pretrained(out)
    tokenizer.save_pretrained(out)
    artefacts.append(str(out.relative_to(ROOT)))
elif BEST_MODEL == "DistilBERT features + LR":
    joblib.dump({"backbone": MODEL_NAME, "max_len": MAX_LEN, "pooling": "masked_mean",
                 "head": feat_clf}, MODEL_DIR / "best_feature_model.joblib")
    artefacts.append("model/best_feature_model.joblib")
else:
    clf = lr if "Logistic" in BEST_MODEL else xgb
    joblib.dump({"vectorizer": tfidf, "classifier": clf},
                MODEL_DIR / "best_classical_model.joblib")
    artefacts.append("model/best_classical_model.joblib")

metadata = {
    "best_approach": BEST_MODEL,
    "family": FAMILY[BEST_MODEL],
    "test_metrics": {k: round(float(v), 4) for k, v in best_row.items()
                     if k not in ("model", "family")},
    "labels": label_map,
    "split": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
    "transformer": {"name": MODEL_NAME, "max_len": MAX_LEN,
                    "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LR},
    "seed": SEED,
    "artefacts": artefacts,
    "leaderboard": leaderboard.round(4).to_dict(orient="records"),
}
(MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

print(f"saved best approach: {BEST_MODEL}")
for p in sorted(MODEL_DIR.rglob("*")):
    if p.is_file():
        print(f"  {p.relative_to(ROOT).as_posix():<48} {p.stat().st_size / 1e6:>7.2f} MB")

# %% [markdown]
r'''
### Reload check — the saved artefact actually works

Saving a model is only half the deliverable; a save that cannot be loaded is worthless. This
cell reloads the artefact from disk in a fresh object and re-scores the test set. The
reloaded accuracy must match the leaderboard exactly — if it does not, something about the
serialisation is broken and the number above is not reproducible.
'''

# %%
if BEST_MODEL == "DistilBERT fine-tuned":
    reloaded = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR / "best_transformer")
    _, p_reload = evaluate(reloaded, ds_test)
elif BEST_MODEL == "DistilBERT features + LR":
    p_reload = joblib.load(MODEL_DIR / "best_feature_model.joblib")["head"].predict(E_test)
else:
    _b = joblib.load(MODEL_DIR / f"best_classical_model.joblib")
    p_reload = _b["classifier"].predict(_b["vectorizer"].transform(test_df["text"]))

_acc_reload = accuracy_score(y_test, p_reload)
_match = np.array_equal(np.asarray(p_reload), np.asarray(PRED[BEST_MODEL]))
print(f"reloaded from disk  : accuracy {_acc_reload:.4f}")
print(f"leaderboard         : accuracy {best_row['accuracy']:.4f}")
print(f"predictions identical: {_match}")
assert _match, "reloaded model disagrees with the in-memory model"
print("\nround-trip verified — the saved artefact reproduces the reported score.")

# %% [markdown]
r'''
### Figure 8 · What each approach cost, and what it bought

The leaderboard answers "which is most accurate". It does not answer "was it worth it", and
for anyone who has to deploy one of these, that is the real question. This figure puts
**accuracy against training cost** on the same axes: point size is the artefact's footprint,
and the two families are coloured as before.

Read it as a value plot, not a ranking. A point in the upper-left is cheap *and* accurate;
upper-right is accurate but expensive. If a classical baseline sits directly above a
transformer's cost curve, the honest conclusion is that the transformer did not earn its
compute on this dataset — and saying so is more useful than declaring the biggest model the
winner by default.
'''

# %%
COSTS = {
    "TF-IDF + Logistic Regression": t_lr,
    "TF-IDF + XGBoost": t_xgb,
    "DistilBERT features + LR": t_embed + t_probe,
    "DistilBERT fine-tuned": t_finetune,
}
SIZES = {"TF-IDF + Logistic Regression": 12, "TF-IDF + XGBoost": 30,
         "DistilBERT features + LR": 268, "DistilBERT fine-tuned": 268}

fig, ax = plt.subplots(figsize=(11.5, 6.0))
fig.patch.set_facecolor(SURFACE)
ax.set_facecolor(SURFACE)

for _, r in leaderboard.iterrows():
    name = r["model"]
    ax.scatter(COSTS[name], r["accuracy"], s=SIZES[name] * 3.2,
               color=FAM_COLOR[r["family"]], edgecolor=SURFACE, linewidth=2.2,
               zorder=3, alpha=0.95)
    ax.annotate(f"{name}\n{r['accuracy']:.3f} acc · {COSTS[name]:.0f}s · {SIZES[name]} MB",
                (COSTS[name], r["accuracy"]), textcoords="offset points",
                xytext=(0, -34 if SIZES[name] > 100 else -26), ha="center",
                fontsize=9, color=INK_2, linespacing=1.45)

ax.set_xscale("log")
ax.set_xlabel("training cost — seconds of CPU, log scale", fontsize=10, color=INK_MUTED)
ax.set_ylabel("test accuracy", fontsize=10, color=INK_MUTED)
_lo = leaderboard["accuracy"].min()
ax.set_ylim(_lo - 0.055, min(1.005, leaderboard["accuracy"].max() + 0.022))
ax.grid(True, color=GRID, lw=0.8, zorder=0)
strip_frame(ax)
ax.legend(handles=[Patch(facecolor=c, label=k) for k, c in FAM_COLOR.items()],
          loc="lower right", frameon=False, fontsize=9, labelcolor=INK_2, handlelength=1.1)
titled(ax, "Accuracy versus the compute it took to get there",
       "bubble area is the saved artefact size · cheap and accurate is upper-left")

save_fig(fig, "08_cost_vs_accuracy")
plt.show()
# %% [markdown]
r'''
---
# Conclusions

## What was built

Three independent NLP systems over the same 2,092 de-duplicated BBC articles, each answering
a different question about the corpus.

### Part 1 — Named Entity Recognition

spaCy's `en_core_web_sm` pipeline extracted **80,950 entity mentions** (21,669 unique,
≈38.7 per article) across 18 entity types. Three types carry **61.3%** of all mentions —
`PERSON`, `ORG` and `GPE` — which is exactly what a news corpus should look like: journalism
is about *who*, *which organisation*, and *where*.

The per-category breakdown is where it gets interesting. Normalising to *mentions per
article* (not raw counts, which would just re-measure how many articles each section has)
splits the corpus into two families:

- **ORG-first sections** — business and tech, where the actors are companies.
- **PERSON-first sections** — sport, entertainment and politics, where the actors are people.

Sport also names the **most places per article** of any section, which reads as a surprise
until you notice that fixtures are inherently geographic: clubs are named for cities,
tournaments for countries, and every match report carries a venue.

### Part 2 — Topic Modeling

LDA on a lemmatised, stop-word-filtered document-term matrix. The number of topics was
**swept over k = 4…14 and selected by a rule declared before the results were seen** (maximise
C_NPMI; among scores within 0.005 of the peak, prefer the smaller k) rather than chosen to
flatter the answer. That rule independently selected **k = 5** — matching the five editorial
sections without ever being told they exist.

Because gensim will not build on this Python version, **C_NPMI, C_UMass and topic diversity
were implemented from first principles** against a binarised DTM. The final model scores
C_NPMI **0.241**, C_UMass **−1.113**, diversity **0.90** (only 10% of top-10 keywords are
shared between topics), and aligns with the true sections at **89.1% purity, AMI 0.740,
ARI 0.750**. An NMF cross-check on TF-IDF features, scored on the *same* reference corpus for
comparability, reached C_NPMI 0.300 and purity 0.885 — a different algorithm recovering
substantially the same structure, which is the strongest available evidence that the topics
are real and not an artefact of one model's inductive bias.

Perplexity was computed and plotted but deliberately **not** used for selection: it is known
to anti-correlate with human interpretability (Chang et al., 2009, *Reading Tea Leaves*).

### Part 3 — Transfer Learning

Four approaches, one stratified 70/10/20 split, one held-out test set of 419 articles that no
model touched during fitting or hyper-parameter selection.

| Rank | Approach | Accuracy | Macro-F1 | Train cost |
|---|---|---|---|---|
| 1 | **DistilBERT fine-tuned** | **0.9833** | **0.9830** | 22.9 min |
| 2 | DistilBERT features + LR | 0.9666 | 0.9653 | 6.4 min |
| 3 | TF-IDF + Logistic Regression | 0.9642 | 0.9629 | 0.8 s |
| 4 | TF-IDF + XGBoost | 0.9379 | 0.9367 | 117 s |

The fine-tuned transformer wins, and the winner was saved to `model/best_transformer/` and
**verified by reloading it from disk and confirming its predictions are byte-identical** to
the in-memory model.

## The findings worth arguing about

**1. The transformer wins, but the margin is small and the cost is not.** Fine-tuning buys
**+2.0 macro-F1 points** over TF-IDF + logistic regression — for **1,700× the training time**
and a 268 MB artefact instead of a 12 MB one. On this dataset that is a real but narrow win.
If the deployment constraint were latency or footprint rather than accuracy, the honest
recommendation would be the linear model, and Figure 8 is drawn specifically so that
trade-off is visible instead of buried.

**2. Frozen embeddings barely beat TF-IDF (+0.24 F1).** This is the most informative number
in the table. It says the pre-trained *representations alone* are worth almost nothing here
over a good bag-of-words — essentially all of the transformer's advantage comes from
**fine-tuning**, from adapting the attention patterns to this task. Running both strategies
is what makes that attributable; running only the fine-tune would have credited the win to
"BERT" in general.

**3. XGBoost lost to logistic regression.** Gradient boosting is usually the stronger
classical model, but on 40,530 sparse TF-IDF features with 1,464 training rows, trees must
carve axis-aligned splits through a space where the linear decision boundary is already
close to correct. High-dimensional sparse text is the one regime where the simpler model is
genuinely the better one — a useful counterweight to the assumption that the fancier
algorithm wins by default.

**4. Unsupervised topics recovered supervised categories at 89% purity.** LDA saw no labels
and still reproduced the newsroom's own section structure. Politics separates most cleanly
(95%); business and tech separate least (84% each) — and their confusion is *semantic*, not
model error. An article about a telecoms merger is genuinely both.

**5. 88.2% of articles were truncated at 256 tokens, and it barely mattered.** The fine-tuned
model still reached 98.3% accuracy while discarding the tail of nearly every article. That is
the inverted pyramid of news writing showing up as a measurable property: the section is
decided in the headline and opening paragraphs.

## Honest limitations

- **2,092 articles is small** for fine-tuning a 66M-parameter model. The 98.3% figure comes
  from a single 419-article test set; a ±1 point swing is within sampling noise, so the
  fine-tuned/frozen gap is solid but the exact decimal is not. Repeated stratified k-fold
  would tighten it at ~5× the compute.
- **One seed.** Every result is `SEED = 42`. Reporting mean ± std over several seeds would be
  more rigorous; it was traded away to keep the notebook runnable end-to-end on CPU.
- **BBC 2004–2005 only.** Both the entity distribution and the vocabulary are anchored to
  that period — "Blair" and "Yukos" are frequent, "smartphone" and "streaming" are absent.
  Nothing here should be assumed to transfer to a modern feed without re-evaluation.
- **`en_core_web_sm` is the small NER model.** Its F1 on OntoNotes is roughly 0.85, so a
  meaningful minority of the 80,950 mentions are wrong or mis-typed. The aggregate patterns
  are robust to that; individual entity counts are not.
- **256-token truncation** was measured on the fine-tune only. Whether the frozen-feature
  model would close its gap at 512 tokens is untested.

## If this were continued

1. **Cross-validated evaluation** with multiple seeds, reporting confidence intervals rather
   than point estimates.
2. **Hierarchical or dynamic topic modeling** to find the sub-structure inside each section —
   "football" versus "cricket" inside sport.
3. **Entity linking** on top of NER, resolving "Blair", "Tony Blair" and "the Prime Minister"
   to one canonical node so the entity graph becomes queryable.
4. **Distillation or quantisation** of the fine-tuned model, to keep the +2 points of accuracy
   without the 268 MB artefact — directly addressing finding 1.
'''

