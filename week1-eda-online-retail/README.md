# Online Retail II — Exploratory Data Analysis

Customer purchase behavior analysis for a UK-based online retailer (2009–2011), built as Week 1 of a data analytics internship task. The goal is to understand who the customers are, which products sell the most, and which countries generate the most revenue — before the company invests in a recommendation system.

## Dataset

- **Name:** Online Retail II
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Online+Retail+II)
- **Content:** Invoices, product descriptions, quantities, prices, and customer IDs from 2009–2011.

## Project Structure

```
├── Online_Retail_EDA.ipynb   # Full EDA notebook
├── deploy/
│   ├── streamlit_app.py      # Live interactive dashboard
│   └── requirements.txt      # Dependencies
├── online_retail_II.xlsx     # Dataset (or loaded via fallback link)
└── README.md
```

## What the Notebook Covers

- Dataset shape, columns, and data types
- Missing value and duplicate row analysis
- Top 10 best-selling products by quantity and by revenue
- Sales performance by country
- Monthly revenue trend
- Correlation heatmap of Quantity, Price, and Revenue
- Outlier detection using box plots and the IQR method
- 7 business insights derived from the data

No data is modified or removed at any stage — this task is observation only.

## Running Locally

```bash
pip install -r deploy/requirements.txt
jupyter notebook Online_Retail_EDA.ipynb
```

Place `online_retail_II.xlsx` in the same folder as the notebook. If it's missing, the notebook automatically falls back to a hosted Google Sheets copy.

## Live Dashboard

```bash
cd deploy
pip install -r requirements.txt
streamlit run streamlit_app.py
```

**Live link:** _add your Streamlit Community Cloud URL here after deploying_

## Key Business Insights

1. A small share of products drives a disproportionately large share of revenue.
2. The United Kingdom dominates both order volume and revenue.
3. Monthly revenue peaks toward the end of the year — holiday shopping effect.
4. Quantity, Price, and Revenue all contain significant outliers, mostly from bulk wholesale orders.
5. A meaningful share of invoice lines are cancellations, affecting net revenue.
6. A small group of top customers contributes a large portion of total revenue.
7. Missing Customer_ID values limit personalization for a future recommendation system.

## Tools Used

Python, Pandas, NumPy, Matplotlib, Seaborn, Streamlit
