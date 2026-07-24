# Week 4 — Customer Segmentation with Clustering (Credit Card Data)

Unsupervised learning project: segmenting ~9,000 credit card customers into meaningful
behavioural groups using **K-Means** and **Hierarchical (Agglomerative) Clustering**, so a
bank could use the segments for targeted marketing, credit-risk management, and
personalised service offers.

## Repository structure

```
.
├── notebooks/
│   └── week4_clustering.ipynb   # full analysis, all cells run, all outputs visible
├── data/
│   └── CC_GENERAL.csv           # dataset used by the notebook
├── README.md
└── requirements.txt
```

## Dataset

- **Name:** Credit Card Dataset for Clustering
- **Source:** https://www.kaggle.com/datasets/arjunbhasin2013/ccdata
- **Content:** behavioural data for ~9,000 active credit card holders over 6 months —
  18 features covering balance, purchase habits, cash-advance usage, payment history,
  credit limit, and tenure.

> **Important note:** `data/CC_GENERAL.csv` in this repo is a **synthetically generated
> stand-in** for the real Kaggle file (built offline, with the same 18 columns, value
> ranges, missing-value pattern, and realistic customer archetypes). The notebook code is
> written against the exact same column names as the real dataset, so to run this on the
> genuine data, just download `CC GENERAL.csv` from the Kaggle link above and replace the
> file in `data/` — no code changes needed.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/week4_clustering.ipynb
```

Run all cells top to bottom (`Kernel → Restart & Run All`).

## Method summary

### Part 1 — K-Means Clustering
1. Load data, drop `CUST_ID` (identifier, not a feature).
2. Handle missing values (`MINIMUM_PAYMENTS`, `CREDIT_LIMIT`) via median imputation —
   robust to the heavy right-skew in both columns.
3. Standardise all features with `StandardScaler` (mandatory for distance-based
   clustering — otherwise large-magnitude columns like `BALANCE`/`CASH_ADVANCE` would
   dominate the distance metric).
4. Fit K-Means for k = 2–10, recording inertia for each.
5. Plot the elbow curve **and** a marginal-improvement bar chart to pinpoint the elbow.
6. Compute and plot the silhouette score across k, plus a full per-sample silhouette
   diagram for the chosen k — both confirm **k = 4**.
7. Fit final K-Means (k=4) and assign labels.
8. Profile clusters with a mean-value heatmap **and** a PCA 2-D scatter for visual
   separation.
9. Business interpretation of each cluster (see notebook for full write-up):
   - **Low-Activity / Dormant**
   - **Transactors / Everyday Spenders**
   - **Big Spenders / Premium**
   - **Revolvers / Cash-Advance Users**

### Part 2 — Hierarchical Clustering
1. Agglomerative clustering (Ward linkage, via `scipy`) on a random 300-row sample of
   the scaled data.
2. Dendrogram with a labelled cut threshold — full view **and** a truncated,
   presentation-ready view.
3. `sklearn.AgglomerativeClustering` with the same k=4 on the same sample.
4. Cross-tabulation (`pd.crosstab`) and side-by-side PCA visual comparison against
   K-Means on the same 300 customers.
5. Written comparison report: K-Means recommended for production (scales to the full
   customer base, supports scoring new customers); hierarchical clustering recommended
   as a complementary exploratory/validation tool (the dendrogram helps justify k
   visually).

## Tools used

Python, pandas, NumPy, scikit-learn, SciPy, Matplotlib, Seaborn.
