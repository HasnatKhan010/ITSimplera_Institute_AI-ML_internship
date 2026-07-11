"""
Steel Industry Energy Consumption — Interactive Streamlit App
================================================================
Wraps the Week 2 EDA (week2_eda.ipynb) and baseline modeling (week2_baseline_models.ipynb)
workflow into a single interactive app: data overview, EDA charts, model training/evaluation,
and a live "what-if" predictor built on the best baseline model.

Run with:
    streamlit run app.py
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
DATA_PATH = Path(__file__).parent / "data" / "Steel_industry_data.csv"
PLOTLY_TEMPLATE = "plotly_white"
px.defaults.template = PLOTLY_TEMPLATE

st.set_page_config(
    page_title="Steel Industry Energy Consumption",
    page_icon="⚡",
    layout="wide",
)

# ----------------------------------------------------------------------------
# Data loading & feature engineering (mirrors week2_eda.ipynb, self-contained)
# ----------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_raw(file) -> pd.DataFrame:
    return pd.read_csv(file)


@st.cache_data(show_spinner=False)
def engineer_features(_df_raw: pd.DataFrame, _cache_key: str) -> pd.DataFrame:
    """Reproduces the Part 1 feature engineering steps from week2_eda.ipynb.

    The leading underscore on `_df_raw` tells Streamlit not to hash the DataFrame itself
    (hashing large/object-dtype DataFrames can be slow and, on some pandas/pyarrow builds,
    unstable) -- `_cache_key` is the cheap, hashable stand-in used for cache invalidation.
    """
    df = _df_raw.copy()

    # Datetime decomposition
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    df["hour"] = df["date"].dt.hour
    df["day_of_week_num"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["is_weekend"] = df["day_of_week_num"].isin([5, 6]).astype(int)

    # Power_Factor_Ratio = leading / lagging, div-by-zero -> NaN
    df["Power_Factor_Ratio"] = (
        df["Leading_Current_Power_Factor"] / df["Lagging_Current_Power_Factor"]
    )
    df["Power_Factor_Ratio"] = df["Power_Factor_Ratio"].replace([np.inf, -np.inf], np.nan)

    # High_Load binary flag (75th percentile of Usage_kWh)
    usage_75th = df["Usage_kWh"].quantile(0.75)
    df["High_Load"] = (df["Usage_kWh"] > usage_75th).astype(int)

    return df


@st.cache_data(show_spinner=False)
def compute_outliers(_df: pd.DataFrame, _cache_key: str):
    df = _df
    Q1 = df["Usage_kWh"].quantile(0.25)
    Q3 = df["Usage_kWh"].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    mask = (df["Usage_kWh"] < lower_bound) | (df["Usage_kWh"] > upper_bound)
    return lower_bound, upper_bound, mask


@st.cache_data(show_spinner=False)
def build_model_frame(_df: pd.DataFrame, _cache_key: str) -> pd.DataFrame:
    """Reproduces the Part 2 pre-modeling steps from week2_baseline_models.ipynb."""
    drop_cols = ["date", "High_Load", "WeekStatus", "NSM"]
    df_model = _df.drop(columns=[c for c in drop_cols if c in _df.columns])

    df_model = pd.get_dummies(
        df_model, columns=["Load_Type", "Day_of_week"],
        prefix=["Load_Type", "Day_of_week"], drop_first=False,
    )

    if df_model["Power_Factor_Ratio"].isnull().any():
        median_val = df_model["Power_Factor_Ratio"].median()
        df_model["Power_Factor_Ratio"] = df_model["Power_Factor_Ratio"].fillna(median_val)

    df_model = df_model.dropna()
    return df_model


@st.cache_resource(show_spinner="Training all 4 baseline models...")
def train_models(_df_model: pd.DataFrame, _cache_key: str):
    target = "Usage_kWh"

    # Sample down to 10 000 rows to stay within Streamlit Cloud free-tier RAM (~1 GB)
    df_sample = _df_model.sample(n=min(10_000, len(_df_model)), random_state=RANDOM_STATE)
    X = df_sample.drop(columns=[target])
    y = df_sample[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=50, max_depth=10, random_state=RANDOM_STATE, n_jobs=1
        ),
    }

    results, predictions, cv_fold_scores = {}, {}, {}
    # Use 3-fold CV on a small subsample to avoid OOM on free tier
    cv_sample_size = min(5_000, len(X))
    idx = np.random.default_rng(RANDOM_STATE).choice(len(X), cv_sample_size, replace=False)
    X_cv, y_cv = X.iloc[idx], y.iloc[idx]
    kfold = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        predictions[name] = y_pred

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, model.predict(X_train)))

        neg_mse = cross_val_score(model, X_cv, y_cv, cv=kfold, scoring="neg_mean_squared_error", n_jobs=1)
        cv_rmse = np.sqrt(-neg_mse)

        results[name] = {
            "MAE": mae, "RMSE": rmse, "R2": r2, "Train_RMSE": train_rmse,
            "CV_RMSE_mean": cv_rmse.mean(), "CV_RMSE_std": cv_rmse.std(),
        }
        cv_fold_scores[name] = cv_rmse.tolist()

    results_df = pd.DataFrame(results).T
    return models, results_df, predictions, X_train, X_test, y_train, y_test, X.columns.tolist(), cv_fold_scores


# ----------------------------------------------------------------------------
# Sidebar — data source & navigation
# ----------------------------------------------------------------------------

st.sidebar.title("⚡ Steel Energy App")
st.sidebar.caption("Steel Industry Energy Consumption — EDA & Baseline Modeling")

data_source = st.sidebar.radio(
    "Data source", ["Use bundled dataset (data/Steel_industry_data.csv)", "Upload a CSV"]
)

if data_source == "Upload a CSV":
    uploaded = st.sidebar.file_uploader("Upload a CSV matching the UCI schema", type="csv")
    if uploaded is None:
        st.sidebar.info("Upload a file to continue, or switch to the bundled dataset.")
        st.stop()
    df_raw = load_raw(uploaded)
    data_key = uploaded.name
else:
    if not DATA_PATH.exists():
        st.error(
            f"Could not find `{DATA_PATH}`. Run `python data/download_data.py` first, "
            "or switch to 'Upload a CSV' in the sidebar."
        )
        st.stop()
    df_raw = load_raw(DATA_PATH)
    data_key = str(DATA_PATH)

page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Exploratory Data Analysis", "Model Training & Evaluation", "Live Predictor"],
)

st.sidebar.markdown("---")
st.sidebar.caption("Built on top of `week2_eda.ipynb` and `week2_baseline_models.ipynb`.")

df = engineer_features(df_raw, data_key)
lower_bound, upper_bound, outlier_mask = compute_outliers(df, data_key)

# ----------------------------------------------------------------------------
# Page: Overview
# ----------------------------------------------------------------------------

if page == "Overview":
    st.title("⚡ Steel Industry Energy Consumption")
    st.caption("Dataset overview and data-quality check")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns (raw)", df_raw.shape[1])
    c3.metric("Duplicate rows", int(df.duplicated().sum()))
    c4.metric("Missing values", int(df.isnull().sum().sum()))

    st.subheader("Sample rows")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Column summary")
    st.dataframe(df.describe(include="all").T, use_container_width=True)

    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        st.subheader("Missing values by column")
        st.dataframe(missing.rename("missing_count"), use_container_width=True)
    else:
        st.success("No missing values found in any column.")

# ----------------------------------------------------------------------------
# Page: EDA
# ----------------------------------------------------------------------------

elif page == "Exploratory Data Analysis":
    st.title("🔍 Exploratory Data Analysis")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Outliers", "Correlations", "Load Type", "Time Patterns"]
    )

    with tab1:
        n_outliers = int(outlier_mask.sum())
        st.write(
            f"**IQR outlier bounds:** [{lower_bound:.1f}, {upper_bound:.1f}] kWh — "
            f"**{n_outliers}** rows ({n_outliers / len(df) * 100:.2f}%) flagged as outliers."
        )
        col1, col2 = st.columns(2)
        with col1:
            fig_box = px.box(df, y="Usage_kWh", points="outliers", title="Boxplot of Usage_kWh")
            fig_box.add_hline(y=upper_bound, line_dash="dash", line_color="red")
            st.plotly_chart(fig_box, use_container_width=True)
        with col2:
            fig_hist = px.histogram(df, x="Usage_kWh", nbins=80, title="Distribution of Usage_kWh")
            fig_hist.add_vline(x=upper_bound, line_dash="dash", line_color="red")
            fig_hist.add_vline(x=max(lower_bound, 0), line_dash="dash", line_color="orange")
            st.plotly_chart(fig_hist, use_container_width=True)

    with tab2:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        corr_matrix = df[numeric_cols].corr()

        fig_heatmap = px.imshow(
            corr_matrix, text_auto=".2f", color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1, aspect="auto", title="Correlation Heatmap",
        )
        fig_heatmap.update_layout(height=650)
        st.plotly_chart(fig_heatmap, use_container_width=True)

        usage_corr = corr_matrix["Usage_kWh"].drop(["Usage_kWh", "High_Load"], errors="ignore")
        usage_corr = usage_corr.reindex(usage_corr.abs().sort_values().index)
        fig_corr_bar = px.bar(
            x=usage_corr.values, y=usage_corr.index, orientation="h",
            title="Correlation of Each Feature with Usage_kWh",
            labels={"x": "Pearson r", "y": "Feature"},
            color=usage_corr.values, color_continuous_scale="RdBu_r",
        )
        fig_corr_bar.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_corr_bar, use_container_width=True)

        top3 = usage_corr.abs().sort_values(ascending=False).head(3)
        st.write("**Top 3 features most correlated with `Usage_kWh`:**")
        for feat in top3.index:
            st.write(f"- `{feat}` — r = {corr_matrix.loc['Usage_kWh', feat]:.3f}")

    with tab3:
        load_avg = df.groupby("Load_Type")["Usage_kWh"].mean().sort_values(ascending=False)
        col1, col2 = st.columns(2)
        with col1:
            fig_bar = px.bar(
                x=load_avg.index, y=load_avg.values, text=load_avg.round(2),
                title="Average Usage_kWh by Load Type", color=load_avg.index,
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_bar.update_traces(textposition="outside")
            fig_bar.update_layout(showlegend=False)
            st.plotly_chart(fig_bar, use_container_width=True)
        with col2:
            fig_violin = px.violin(
                df, x="Load_Type", y="Usage_kWh", box=True, color="Load_Type",
                title="Usage_kWh Distribution by Load Type",
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_violin.update_layout(showlegend=False)            
            st.plotly_chart(fig_violin, use_container_width=True)

    with tab4:
        hourly_avg = df.groupby("hour")["Usage_kWh"].mean()
        peak_hour = hourly_avg.idxmax()
        fig_hourly = px.line(
            x=hourly_avg.index, y=hourly_avg.values, markers=True,
            title="Average Usage_kWh by Hour of Day",
            labels={"x": "Hour", "y": "Average Usage_kWh"},
        )
        st.plotly_chart(fig_hourly, use_container_width=True)
        st.caption(f"Peak hour: **{peak_hour}:00** ({hourly_avg.max():.2f} kWh)")

        dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        df["day_of_week_name"] = df["day_of_week_num"].map({i: dow_names[i] for i in range(7)})
        hourly_dow_avg = df.groupby(["day_of_week_name", "hour"])["Usage_kWh"].mean().reset_index()
        fig_dow_line = px.line(
            hourly_dow_avg, x="hour", y="Usage_kWh", color="day_of_week_name",
            title="Average Usage_kWh: Hour of Day vs Day of Week",
            labels={"hour": "Hour of Day", "Usage_kWh": "Average Usage (kWh)", "day_of_week_name": "Day of Week"},
            category_orders={"day_of_week_name": dow_names},
        )
        st.plotly_chart(fig_dow_line, use_container_width=True)

        weekend_avg = df.groupby("is_weekend")["Usage_kWh"].mean()
        fig_weekend = px.bar(
            x=["Weekday", "Weekend"], y=weekend_avg.values,
            title="Average Usage_kWh: Weekday vs Weekend",
            color=["Weekday", "Weekend"], color_discrete_sequence=["#4C72B0", "#DD8452"],
        )
        fig_weekend.update_layout(showlegend=False)
        st.plotly_chart(fig_weekend, use_container_width=True)

# ----------------------------------------------------------------------------
# Page: Model Training & Evaluation
# ----------------------------------------------------------------------------

elif page == "Model Training & Evaluation":
    st.title("🤖 Model Training & Evaluation")
    st.caption("Linear Regression, Ridge Regression, Decision Tree, Random Forest — 80/20 split + 3-fold CV (10k sample)")

    df_model = build_model_frame(df, data_key)
    models, results_df, predictions, X_train, X_test, y_train, y_test, feature_names, cv_fold_scores = (
        train_models(df_model, data_key)
    )

    st.subheader("Test-set metrics")
    st.dataframe(results_df.round(3), use_container_width=True)

    best_model_name = results_df["RMSE"].idxmin()
    st.success(f"Best model by test RMSE: **{best_model_name}** (RMSE = {results_df.loc[best_model_name, 'RMSE']:.3f})")

    col1, col2 = st.columns(2)
    with col1:
        metrics_long = results_df.reset_index().rename(columns={"index": "Model"})[["Model", "MAE", "RMSE"]].melt(
            id_vars="Model", var_name="Metric", value_name="Value"
        )
        fig_metrics = px.bar(
            metrics_long, x="Model", y="Value", color="Metric", barmode="group", text_auto=".2f",
            title="Test-Set MAE vs RMSE by Model", color_discrete_sequence=["#4C72B0", "#DD8452"],
        )
        st.plotly_chart(fig_metrics, use_container_width=True)
    with col2:
        fig_cv = go.Figure()
        fig_cv.add_trace(go.Bar(
            x=results_df.index, y=results_df["CV_RMSE_mean"],
            error_y=dict(type="data", array=results_df["CV_RMSE_std"], visible=True),
            marker_color="#55A868",
        ))
        fig_cv.update_layout(title="5-Fold CV RMSE (mean +/- std)", yaxis_title="RMSE (kWh)")
        st.plotly_chart(fig_cv, use_container_width=True)

    st.subheader("Overfitting check — Train vs Test RMSE")
    overfit_long = results_df.reset_index().rename(columns={"index": "Model"})[["Model", "Train_RMSE", "RMSE"]].melt(
        id_vars="Model", var_name="Split", value_name="RMSE_value"
    )
    overfit_long["Split"] = overfit_long["Split"].map({"Train_RMSE": "Train RMSE", "RMSE": "Test RMSE"})
    fig_overfit = px.bar(
        overfit_long, x="Model", y="RMSE_value", color="Split", barmode="group", text_auto=".2f",
        color_discrete_sequence=["#8172B2", "#C44E52"],
    )
    st.plotly_chart(fig_overfit, use_container_width=True)

    st.subheader(f"Predicted vs Actual — {best_model_name}")
    best_pred = predictions[best_model_name]
    lims = [min(y_test.min(), best_pred.min()), max(y_test.max(), best_pred.max())]
    col1, col2 = st.columns(2)
    with col1:
        fig_pa = go.Figure()
        fig_pa.add_trace(go.Scatter(x=y_test, y=best_pred, mode="markers",
                                     marker=dict(color="#4C72B0", size=5, opacity=0.35)))
        fig_pa.add_trace(go.Scatter(x=lims, y=lims, mode="lines", line=dict(color="red", dash="dash")))
        fig_pa.update_layout(title="Predicted vs Actual", xaxis_title="Actual", yaxis_title="Predicted", showlegend=False)
        st.plotly_chart(fig_pa, use_container_width=True)
    with col2:
        residuals = y_test.values - best_pred
        fig_resid = px.scatter(x=best_pred, y=residuals, title="Residuals vs Predicted",
                                labels={"x": "Predicted", "y": "Residual"}, opacity=0.35,
                                color_discrete_sequence=["#C44E52"])
        fig_resid.add_hline(y=0, line_dash="dash", line_color="black")
        st.plotly_chart(fig_resid, use_container_width=True)

    if "Random Forest" in models:
        st.subheader("Random Forest — Feature Importance")
        rf = models["Random Forest"]
        importances = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)
        fig_imp = px.bar(
            importances.head(10).sort_values(), orientation="h",
            title="Top 10 Feature Importances", color=importances.head(10).sort_values().values,
            color_continuous_scale="Greens",
        )
        fig_imp.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_imp, use_container_width=True)

    # ── Additional Beautiful Visualizations ──────────────────────────────────
    st.markdown("---")
    st.subheader("📊 Additional Visualizations")

    MODEL_COLORS = {
        "Random Forest":    "#2ecc71",
        "Linear Regression":"#3498db",
        "Ridge Regression": "#9b59b6",
        "Decision Tree":    "#e74c3c",
    }
    model_order = ["Linear Regression", "Ridge Regression", "Decision Tree", "Random Forest"]

    # ── Chart A: R² Lollipop ─────────────────────────────────────────────────
    st.markdown("#### Chart A — R² Score by Model")
    r2_df = results_df[["R2"]].sort_values("R2").reset_index()
    r2_df.columns = ["Model", "R2"]

    fig_r2 = go.Figure()
    for _, row in r2_df.iterrows():
        color = MODEL_COLORS.get(row["Model"], "#95a5a6")
        fig_r2.add_shape(
            type="line",
            x0=r2_df["R2"].min() - 0.005, x1=row["R2"],
            y0=row["Model"], y1=row["Model"],
            line=dict(color=color, width=3),
        )
        fig_r2.add_trace(go.Scatter(
            x=[row["R2"]], y=[row["Model"]],
            mode="markers+text",
            marker=dict(size=18, color=color, line=dict(color="white", width=2)),
            text=[f"{row['R2']:.4f}"],
            textposition="middle right",
            textfont=dict(size=12, color=color),
            showlegend=False,
            name=row["Model"],
        ))
    fig_r2.update_layout(
        title="R² Score — higher is better",
        xaxis=dict(title="R² Score", tickformat=".3f", gridcolor="#ececec"),
        yaxis=dict(title=""),
        height=380,
        plot_bgcolor="white",
        margin=dict(l=160, r=110, t=50, b=40),
    )
    st.plotly_chart(fig_r2, use_container_width=True)

    # ── Chart B: Radar / Spider Chart ────────────────────────────────────────
    st.markdown("#### Chart B — Multi-Metric Radar (all models)")
    radar_metrics = ["MAE", "RMSE", "CV_RMSE_mean"]
    radar_labels  = ["MAE", "RMSE", "CV RMSE"]
    radar_data    = results_df[radar_metrics].copy()
    radar_norm    = (radar_data.max() - radar_data) / (radar_data.max() - radar_data.min() + 1e-9)

    fig_radar = go.Figure()
    radar_colors = ["#3498db", "#9b59b6", "#e74c3c", "#2ecc71"]
    for i, (model_name, row) in enumerate(radar_norm.iterrows()):
        vals = row[radar_metrics].tolist()
        vals += [vals[0]]
        cats = radar_labels + [radar_labels[0]]
        fig_radar.add_trace(go.Scatterpolar(
            r=vals, theta=cats,
            fill="toself",
            name=model_name,
            line=dict(color=radar_colors[i], width=2),
            fillcolor=radar_colors[i],
            opacity=0.25,
        ))
    fig_radar.update_layout(
        title="Multi-Metric Radar — outward = better",
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1], tickformat=".2f", gridcolor="#cccccc"),
            angularaxis=dict(tickfont=dict(size=12)),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
        height=500,
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    # ── Chart C: Residual Error Distribution ─────────────────────────────────
    st.markdown("#### Chart C — Residual Error Distribution (all models)")
    hist_colors = ["#3498db", "#9b59b6", "#e74c3c", "#2ecc71"]
    fig_hist_res = go.Figure()
    for model_name, color in zip(model_order, hist_colors):
        res = predictions[model_name] - y_test.values
        fig_hist_res.add_trace(go.Histogram(
            x=res,
            name=model_name,
            opacity=0.55,
            nbinsx=60,
            marker_color=color,
            histnorm="probability density",
        ))
    fig_hist_res.add_vline(x=0, line_dash="dash", line_color="black", line_width=1.5,
                           annotation_text="Zero error", annotation_position="top right")
    fig_hist_res.update_layout(
        title="Residual Distribution — centred on zero = unbiased",
        xaxis=dict(title="Residual: ŷ − y  (kWh)", gridcolor="#ececec"),
        yaxis=dict(title="Density", gridcolor="#ececec"),
        barmode="overlay",
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
        height=460,
        plot_bgcolor="white",
    )
    st.plotly_chart(fig_hist_res, use_container_width=True)

    # ── Chart D: 2-D Density Heatmap ─────────────────────────────────────────
    st.markdown(f"#### Chart D — Density Heatmap: Predicted vs Actual ({best_model_name})")
    rf_pred_vals = predictions[best_model_name]
    actual_vals  = y_test.values
    axis_min = float(min(actual_vals.min(), rf_pred_vals.min()))
    axis_max = float(max(actual_vals.max(), rf_pred_vals.max()))

    fig_heat = go.Figure()
    fig_heat.add_trace(go.Histogram2dContour(
        x=actual_vals, y=rf_pred_vals,
        colorscale="Viridis",
        showscale=True,
        colorbar=dict(title="Count"),
        ncontours=25,
        name="Density",
    ))
    fig_heat.add_trace(go.Scatter(
        x=actual_vals, y=rf_pred_vals,
        mode="markers",
        marker=dict(size=3, color="rgba(255,255,255,0.3)"),
        name="Test samples",
    ))
    fig_heat.add_trace(go.Scatter(
        x=[axis_min, axis_max], y=[axis_min, axis_max],
        mode="lines",
        line=dict(color="white", dash="dash", width=2),
        name="Perfect prediction",
    ))
    fig_heat.update_layout(
        title=f"Density Heatmap: Predicted vs Actual — {best_model_name}",
        xaxis=dict(title="Actual Usage_kWh"),
        yaxis=dict(title="Predicted Usage_kWh"),
        plot_bgcolor="#1a1a2e",
        height=500,
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
    )
    st.plotly_chart(fig_heat, use_container_width=True)

    # ── Chart E: Per-Fold CV RMSE Line Chart ─────────────────────────────────
    st.markdown("#### Chart E — Per-Fold CV RMSE (fold-by-fold trend)")

    n_folds = len(next(iter(cv_fold_scores.values()), [1, 2, 3]))
    fold_labels = [f"Fold {i+1}" for i in range(n_folds)]

    fig_fold = go.Figure()
    fold_line_colors = ["#3498db", "#9b59b6", "#e74c3c", "#2ecc71"]
    for model_name, color in zip(model_order, fold_line_colors):
        fold_rmses = cv_fold_scores.get(model_name, [])
        fig_fold.add_trace(go.Scatter(
            x=fold_labels,
            y=fold_rmses,
            mode="lines+markers",
            name=model_name,
            line=dict(color=color, width=2.5),
            marker=dict(size=10, line=dict(color="white", width=1.5)),
        ))
    fig_fold.update_layout(
        title="Per-Fold CV RMSE — consistent ranking across all folds = stable model",
        xaxis=dict(title="Cross-Validation Fold", gridcolor="#ececec"),
        yaxis=dict(title="RMSE (kWh)", gridcolor="#ececec"),
        legend=dict(title="Model", orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
        plot_bgcolor="white",
        height=460,
        hovermode="x unified",
    )
    st.plotly_chart(fig_fold, use_container_width=True)

    st.session_state["best_model_name"] = best_model_name
    st.session_state["models"] = models
    st.session_state["feature_names"] = feature_names
    st.session_state["df_model"] = df_model

# ----------------------------------------------------------------------------
# Page: Live Predictor
# ----------------------------------------------------------------------------

elif page == "Live Predictor":
    st.title("🎛️ Live Predictor")
    st.caption("Adjust inputs and get a real-time Usage_kWh prediction from the best baseline model.")

    if "models" not in st.session_state:
        st.info("Visit the **Model Training & Evaluation** page first to train the models.")
        st.stop()

    models = st.session_state["models"]
    best_model_name = st.session_state["best_model_name"]
    feature_names = st.session_state["feature_names"]
    df_model = st.session_state["df_model"]

    model_choice = st.selectbox(
        "Model", list(models.keys()),
        index=list(models.keys()).index(best_model_name),
    )
    model = models[model_choice]

    st.markdown("#### Input features")
    col1, col2, col3 = st.columns(3)
    input_vals = {}
    numeric_defaults = df_model[feature_names].median(numeric_only=True)

    with col1:
        input_vals["Lagging_Current_Reactive.Power_kVarh"] = st.number_input(
            "Lagging Reactive Power (kVarh)",
            value=float(numeric_defaults.get("Lagging_Current_Reactive.Power_kVarh", 0.0)),
        )
        input_vals["Leading_Current_Reactive_Power_kVarh"] = st.number_input(
            "Leading Reactive Power (kVarh)",
            value=float(numeric_defaults.get("Leading_Current_Reactive_Power_kVarh", 0.0)),
        )
        input_vals["CO2(tCO2)"] = st.number_input(
            "CO2 (tCO2)", value=float(numeric_defaults.get("CO2(tCO2)", 0.0)), format="%.4f"
        )

    with col2:
        input_vals["Lagging_Current_Power_Factor"] = st.slider(
            "Lagging Power Factor (%)", 0.0, 100.0,
            float(numeric_defaults.get("Lagging_Current_Power_Factor", 80.0)),
        )
        input_vals["Leading_Current_Power_Factor"] = st.slider(
            "Leading Power Factor (%)", 0.0, 100.0,
            float(numeric_defaults.get("Leading_Current_Power_Factor", 20.0)),
        )
        # Avoid division by zero if Lagging Power Factor is 0
        lagging_pf = input_vals["Lagging_Current_Power_Factor"] or 1.0
        input_vals["Power_Factor_Ratio"] = input_vals["Leading_Current_Power_Factor"] / lagging_pf

    with col3:
        hour = st.slider("Hour of day", 0, 23, 12)
        day_choice = st.selectbox(
            "Day of week",
            ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        )
        month = st.slider("Month", 1, 12, 6)
        load_type_choice = st.selectbox("Load Type", ["Light_Load", "Medium_Load", "Maximum_Load"])

    dow_num_map = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6}
    input_vals["hour"] = hour
    input_vals["day_of_week_num"] = dow_num_map[day_choice]
    input_vals["month"] = month
    input_vals["is_weekend"] = int(dow_num_map[day_choice] in [5, 6])

    # --- Prediction logic ---
    # Start with a dictionary of all zeros for the one-hot encoded columns
    ohe_cols = {f: 0 for f in feature_names if f.startswith("Load_Type_") or f.startswith("Day_of_week_")}
    
    # Update with the user's selection
    ohe_cols[f"Load_Type_{load_type_choice}"] = 1
    ohe_cols[f"Day_of_week_{day_choice}"] = 1

    # Combine the dictionaries and create the input DataFrame
    # Reindexing with `feature_names` ensures the column order is correct for the model
    full_input = {**input_vals, **ohe_cols}
    X_input = pd.DataFrame([full_input]).reindex(columns=feature_names)

    if st.button("Predict Usage_kWh", type="primary"):
        pred = model.predict(X_input)[0]
        st.metric("Predicted Usage_kWh", f"{pred:.2f} kWh")

    with st.expander("Show raw feature vector sent to the model"):
        st.dataframe(X_input, use_container_width=True)