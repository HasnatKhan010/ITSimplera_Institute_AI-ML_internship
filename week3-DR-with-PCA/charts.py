"""Builds every chart shown on the /dashboard route using matplotlib."""
import io
import base64
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch

INK = "#e9edf1"
MUTED = "#8fa1ac"
BG = "#161c22"
GRID = "#2a333c"
EMBER = "#ff7a33"
EMBER_2 = "#ffb347"
STEEL = "#4fa3c7"
STEEL_2 = "#2c5f77"
SLAG = "#8b98a5"
HAZARD = "#f4c430"

plt.rcParams.update({
    "font.family": "monospace",
    "font.size": 11,
    "text.color": INK,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "figure.facecolor": "none",
    "axes.facecolor": "none",
    "savefig.facecolor": "none",
})


def _style_axes(ax, title=None):
    if title:
        ax.set_title(title, fontsize=13, fontweight="bold", loc="left", pad=12,
                     color=INK, fontfamily="sans-serif")
    ax.grid(True, color=GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9.5)


def _fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                transparent=True, pad_inches=0.25)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _prep(df):
    df = df.copy()
    load_cols = ["Load_Type_Light_Load", "Load_Type_Medium_Load", "Load_Type_Maximum_Load"]
    for c in load_cols:
        if c not in df.columns:
            df[c] = 0
    df["Load_Type"] = df[load_cols].idxmax(axis=1).str.replace("Load_Type_", "", regex=False)
    day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    df["Day_Name"] = df["day_of_week_num"].map(dict(enumerate(day_names)))
    return df


def build_all_charts(df: pd.DataFrame) -> dict:
    df = _prep(df)
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    load_order = ["Light_Load", "Medium_Load", "Maximum_Load"]
    colors = {"Light_Load": STEEL, "Medium_Load": HAZARD, "Maximum_Load": EMBER}
    charts = {}

    hourly = df.groupby("hour")["Usage_kWh"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.fill_between(hourly["hour"], (hourly["mean"] - hourly["std"]).clip(lower=0),
                     hourly["mean"] + hourly["std"], color=EMBER, alpha=0.14, linewidth=0)
    ax.plot(hourly["hour"], hourly["mean"], color=EMBER, linewidth=2.5, marker="o",
            markersize=4.5, markerfacecolor=EMBER_2, markeredgecolor=EMBER_2)
    ax.set_xlabel("Hour")
    ax.set_ylabel("Usage (kWh)")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
    _style_axes(ax, "ENERGY LOAD BY HOUR OF DAY")
    charts["energy_by_hour"] = _fig_to_b64(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    data = [df[df["Load_Type"] == lt]["Usage_kWh"].values for lt in load_order]
    vp = ax.violinplot(data, showmeans=True, showextrema=False)
    for i, body in enumerate(vp["bodies"]):
        c = colors[load_order[i]]
        body.set_facecolor(c)
        body.set_edgecolor(c)
        body.set_alpha(0.5)
    vp["cmeans"].set_color(INK)
    vp["cmeans"].set_linewidth(1.5)
    ax.set_xticks(range(1, len(load_order) + 1))
    ax.set_xticklabels([lt.replace("_", " ") for lt in load_order])
    ax.set_ylabel("Usage (kWh)")
    _style_axes(ax, "USAGE DISTRIBUTION BY LOAD TYPE")
    charts["energy_by_loadtype"] = _fig_to_b64(fig)

    numeric_cols = ["Usage_kWh", "Lagging_Current_Reactive.Power_kVarh",
                     "Leading_Current_Reactive_Power_kVarh", "CO2(tCO2)",
                     "Lagging_Current_Power_Factor", "Leading_Current_Power_Factor",
                     "Power_Factor_Ratio", "hour", "is_weekend"]
    corr = df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "steel_ember", [EMBER, BG, STEEL])
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns, fontsize=8.5)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                    color=INK, fontsize=7.5)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.ax.tick_params(colors=MUTED, labelsize=8)
    cbar.outline.set_visible(False)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("FEATURE CORRELATION MATRIX", fontsize=13, fontweight="bold",
                  loc="left", pad=12, color=INK, fontfamily="sans-serif")
    charts["correlation_heatmap"] = _fig_to_b64(fig)

    daily = df.groupby("Day_Name")["Usage_kWh"].mean().reindex(day_order).reset_index()
    bar_colors = [EMBER if d in ("Saturday", "Sunday") else STEEL for d in day_order]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars = ax.bar([d[:3].upper() for d in day_order], daily["Usage_kWh"], color=bar_colors, width=0.62)
    for b, v in zip(bars, daily["Usage_kWh"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.1f}",
                ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_ylabel("Usage (kWh)")
    _style_axes(ax, "AVERAGE LOAD BY DAY OF WEEK")
    charts["energy_by_weekday"] = _fig_to_b64(fig)

    monthly = df.groupby("month")["Usage_kWh"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.fill_between(monthly["month"], 0, monthly["Usage_kWh"], color=STEEL, alpha=0.14)
    ax.plot(monthly["month"], monthly["Usage_kWh"], color=STEEL, linewidth=2.5,
            marker="o", markersize=5, markerfacecolor=STEEL, markeredgecolor=STEEL)
    ax.set_xlabel("Month")
    ax.set_ylabel("Usage (kWh)")
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(1))
    _style_axes(ax, "MONTHLY LOAD TREND (2018)")
    charts["energy_by_month"] = _fig_to_b64(fig)

    sample = df.sample(min(4000, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for lt in load_order:
        sub = sample[sample["Load_Type"] == lt]
        ax.scatter(sub["Usage_kWh"], sub["CO2(tCO2)"], s=14, color=colors[lt],
                   alpha=0.5, label=lt.replace("_", " "), linewidths=0)
    ax.set_xlabel("Usage (kWh)")
    ax.set_ylabel("CO\u2082 (tCO\u2082)")
    legend = ax.legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="upper left")
    _style_axes(ax, "CO\u2082 EMISSIONS vs. ENERGY USAGE")
    charts["co2_vs_usage"] = _fig_to_b64(fig)

    return charts


def build_model_chart(cv_rmse: dict, cv_std: dict, best_name: str) -> dict:
    names = list(cv_rmse.keys())
    vals = [cv_rmse[n] for n in names]
    errs = [cv_std[n] for n in names]
    colors = [EMBER if n == best_name else STEEL for n in names]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bars = ax.bar(names, vals, yerr=errs, color=colors, width=0.55,
                  error_kw=dict(ecolor=MUTED, elinewidth=1.2, capsize=4))
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.3f}",
                ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_ylabel("RMSE (kWh)")
    _style_axes(ax, "4-MODEL SHOWDOWN \u2014 5-FOLD CV RMSE (LOWER = BETTER)")
    return _fig_to_b64(fig)


def build_pca_chart(evr: list, cum_evr: list, n95: int) -> dict:
    xs = list(range(1, len(evr) + 1))
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.bar(xs, [v * 100 for v in evr], color=STEEL, alpha=0.85, width=0.7, label="Individual")
    ax.plot(xs, [v * 100 for v in cum_evr], color=EMBER, linewidth=2.2, marker="o",
            markersize=4, label="Cumulative")
    ax.axhline(95, color=HAZARD, linestyle="--", linewidth=1.4)
    ax.axvline(n95, color=EMBER_2, linestyle=":", linewidth=1.4)
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Variance Explained (%)")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
    ax.legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="center right")
    _style_axes(ax, f"PCA VARIANCE \u2014 {n95} COMPONENTS REACH 95%")
    return _fig_to_b64(fig)
