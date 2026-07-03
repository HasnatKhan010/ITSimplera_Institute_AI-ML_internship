from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="Online Retail II - EDA Dashboard", layout="wide")
sns.set_style("whitegrid")

FILE_NAME = "online_retail_II.xlsx"
SHEET_ID = "1c5tysrSJGphf1T39mBs4ecKox5HIdZh9"
APP_DIR = Path(__file__).resolve().parent


@st.cache_data
def load_data():
    local_path = APP_DIR / FILE_NAME
    if local_path.exists():
        source = local_path
    else:
        source = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=xlsx"

    sheet1 = pd.read_excel(source, sheet_name="Year 2009-2010")
    sheet2 = pd.read_excel(source, sheet_name="Year 2010-2011")
    df = pd.concat([sheet1, sheet2], ignore_index=True)
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]

    df["Revenue"] = df["Quantity"] * df["Price"]
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["InvoiceMonth"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    df["IsCancelled"] = df["Invoice"].astype(str).str.startswith("C")
    return df


df = load_data()

st.title("Online Retail II - Customer Purchase Behavior Dashboard")
st.caption("UK-based online retailer, 2009-2011")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Rows", f"{len(df):,}")
col2.metric("Unique Customers", f"{df['Customer_ID'].nunique():,}")
col3.metric("Countries", f"{df['Country'].nunique()}")
col4.metric("Total Revenue", f"£{df['Revenue'].sum():,.0f}")

st.divider()

left, right = st.columns(2)

with left:
    st.subheader("Top 10 Products by Quantity")
    top_qty = df.groupby("Description")["Quantity"].sum().sort_values(ascending=False).head(10)
    fig, ax = plt.subplots()
    top_qty.sort_values().plot(kind="barh", ax=ax, color="steelblue")
    ax.set_xlabel("Total Quantity Sold")
    ax.set_ylabel("Product")
    st.pyplot(fig)

with right:
    st.subheader("Top 10 Products by Revenue")
    top_rev = df.groupby("Description")["Revenue"].sum().sort_values(ascending=False).head(10)
    fig, ax = plt.subplots()
    top_rev.sort_values().plot(kind="barh", ax=ax, color="seagreen")
    ax.set_xlabel("Total Revenue (GBP)")
    ax.set_ylabel("Product")
    st.pyplot(fig)

st.divider()

st.subheader("Top 10 Countries by Revenue")
country_rev = df.groupby("Country")["Revenue"].sum().sort_values(ascending=False).head(10)
fig, ax = plt.subplots(figsize=(10, 5))
country_rev.sort_values().plot(kind="barh", ax=ax, color="darkorange")
ax.set_xlabel("Total Revenue (GBP)")
ax.set_ylabel("Country")
st.pyplot(fig)

st.divider()

st.subheader("Monthly Revenue Trend")
monthly_rev = df.groupby("InvoiceMonth")["Revenue"].sum().sort_index()
fig, ax = plt.subplots(figsize=(12, 5))
monthly_rev.plot(kind="line", marker="o", ax=ax, color="crimson")
ax.set_xlabel("Month")
ax.set_ylabel("Revenue (GBP)")
plt.xticks(rotation=45)
st.pyplot(fig)

st.divider()

col_a, col_b = st.columns(2)

with col_a:
    st.subheader("Correlation Heatmap")
    corr = df[["Quantity", "Price", "Revenue"]].corr()
    fig, ax = plt.subplots()
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", square=True, ax=ax)
    st.pyplot(fig)

with col_b:
    st.subheader("Outlier Check: Revenue")
    fig, ax = plt.subplots()
    sns.boxplot(y=df["Revenue"], ax=ax, color="salmon")
    st.pyplot(fig)

st.divider()

st.subheader("Business Insights")
st.markdown(
    """
1. A small share of products drives a disproportionately large share of revenue (80/20 pattern).
2. The United Kingdom dominates both order volume and revenue, showing heavy reliance on the domestic market.
3. Monthly revenue peaks toward the end of the year, consistent with holiday shopping behavior.
4. Quantity, Price, and Revenue all contain significant outliers, largely from bulk wholesale orders.
5. A meaningful percentage of invoice lines are cancellations, impacting net revenue calculations.
6. A relatively small group of top customers contributes a large portion of total revenue.
7. Missing Customer_ID values on some transactions limit personalization for a future recommendation system.
"""
)
