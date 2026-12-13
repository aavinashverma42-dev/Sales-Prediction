"""Exploratory Data Analysis (EDA) statistics and visualization generator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm

from src.config import FEATURE_COLUMNS, FIGURES_DIR, TARGET_COLUMN

sns.set_theme(style="whitegrid", palette="deep", context="notebook")


def compute_eda_statistics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive stats, correlations, and OLS statistical significance."""
    numeric_cols = list(FEATURE_COLUMNS) + [TARGET_COLUMN, "Total_Spend", "TV_x_Radio"]
    available_cols = [c for c in numeric_cols if c in df.columns]

    desc = df[available_cols].describe().T
    desc["skewness"] = df[available_cols].skew()
    desc["kurtosis"] = df[available_cols].kurtosis()

    pearson_corr = df[available_cols].corr(method="pearson")[TARGET_COLUMN].to_dict()
    spearman_corr = df[available_cols].corr(method="spearman")[TARGET_COLUMN].to_dict()

    # OLS statistical inference on raw features for p-values and VIF-like insight
    X_ols = sm.add_constant(df[list(FEATURE_COLUMNS)])
    ols_fit = sm.OLS(df[TARGET_COLUMN], X_ols).fit()

    ols_summary = {
        col: {
            "coef": round(float(ols_fit.params[col]), 5),
            "std_err": round(float(ols_fit.bse[col]), 5),
            "t_stat": round(float(ols_fit.tvalues[col]), 3),
            "p_value": float(ols_fit.pvalues[col]),
        }
        for col in ["const", *FEATURE_COLUMNS]
    }

    segment_stats = {}
    if "Budget_Segment" in df.columns:
        seg = (
            df.groupby("Budget_Segment", observed=False)[["TV", "Radio", "Newspaper", "Sales", "Total_Spend"]]
            .mean()
            .round(3)
        )
        segment_stats = seg.to_dict(orient="index")

    return {
        "descriptive_stats": desc.round(4).to_dict(orient="index"),
        "pearson_corr_with_sales": {k: round(float(v), 4) for k, v in pearson_corr.items()},
        "spearman_corr_with_sales": {k: round(float(v), 4) for k, v in spearman_corr.items()},
        "ols_statistical_test": {
            "r_squared": round(float(ols_fit.rsquared), 4),
            "adj_r_squared": round(float(ols_fit.rsquared_adj), 4),
            "f_statistic": round(float(ols_fit.fvalue), 2),
            "f_pvalue": float(ols_fit.f_pvalue),
            "coefficients": ols_summary,
        },
        "segment_means": segment_stats,
    }


def _save_figure(fig: plt.Figure, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_eda_plots(df: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> list[Path]:
    """Generate and save all EDA charts to reports/figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    cols = [*FEATURE_COLUMNS, TARGET_COLUMN]

    # 1. Feature & Target Distributions + Boxplots
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), gridspec_kw={"height_ratios": [3, 1]})
    palette = ["#2563EB", "#059669", "#D97706", "#DC2626"]
    for idx, (col, color) in enumerate(zip(cols, palette)):
        sns.histplot(df[col], kde=True, ax=axes[0, idx], color=color, bins=18, edgecolor="white")
        axes[0, idx].set_title(f"{col} Distribution", fontweight="bold")
        axes[0, idx].set_xlabel("")
        sns.boxplot(x=df[col], ax=axes[1, idx], color=color, width=0.55)
        axes[1, idx].set_xlabel(col)
    fig.suptitle("Advertising Dataset: Feature & Sales Distributions and Outlier Check", fontsize=14, fontweight="bold")
    fig.tight_layout()
    saved_paths.append(_save_figure(fig, figures_dir / "01_distributions_and_outliers.png"))

    # 2. Channel Spend vs Sales (with Synergy Hue & Trend)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    scatter_configs = [
        ("TV", "Radio", "TV Spend vs Sales (colored by Radio)", True),
        ("Radio", "TV", "Radio Spend vs Sales (colored by TV)", False),
        ("Newspaper", "Radio", "Newspaper Spend vs Sales (colored by Radio)", False),
    ]
    for ax, (x_col, hue_col, title, show_poly) in zip(axes, scatter_configs):
        sc = ax.scatter(
            df[x_col],
            df[TARGET_COLUMN],
            c=df[hue_col],
            cmap="viridis",
            alpha=0.85,
            edgecolors="white",
            linewidth=0.6,
            s=55,
        )
        order = 2 if show_poly else 1
        sns.regplot(
            x=df[x_col],
            y=df[TARGET_COLUMN],
            ax=ax,
            scatter=False,
            order=order,
            color="#EF4444",
            line_kws={"linewidth": 2.2, "linestyle": "--"},
        )
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label(hue_col)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(f"{x_col} Spend ($k)")
        ax.set_ylabel("Sales (k units)")
    fig.suptitle("Channel Impact & TV-Radio Synergy on Sales", fontsize=14, fontweight="bold")
    fig.tight_layout()
    saved_paths.append(_save_figure(fig, figures_dir / "02_channel_vs_sales_relationships.png"))

    # 3. Correlation Heatmap & TV x Radio Synergy Matrix
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    corr_cols = [c for c in ["TV", "Radio", "Newspaper", "Total_Spend", "TV_x_Radio", "Sales"] if c in df.columns]
    corr_matrix = df[corr_cols].corr()
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        ax=axes[0],
        cbar_kws={"shrink": 0.8},
    )
    axes[0].set_title("Pearson Correlation Matrix", fontweight="bold")

    tv_bins = pd.cut(df["TV"], bins=5)
    radio_bins = pd.cut(df["Radio"], bins=5)
    synergy_pivot = df.pivot_table(index=radio_bins, columns=tv_bins, values=TARGET_COLUMN, aggfunc="mean", observed=False)
    synergy_pivot = synergy_pivot.iloc[::-1]
    sns.heatmap(synergy_pivot, annot=True, fmt=".1f", cmap="YlGnBu", ax=axes[1], cbar_kws={"label": "Mean Sales"})
    axes[1].set_title("Mean Sales Across TV × Radio Spend Tiers", fontweight="bold")
    axes[1].set_xlabel("TV Spend Tier ($k)")
    axes[1].set_ylabel("Radio Spend Tier ($k)")
    fig.suptitle("Feature Correlations & Cross-Channel Synergy Analysis", fontsize=14, fontweight="bold")
    fig.tight_layout()
    saved_paths.append(_save_figure(fig, figures_dir / "03_correlation_and_synergy_heatmap.png"))

    # 4. Budget Segment & Dominant Platform Comparison
    if "Budget_Segment" in df.columns and "Dominant_Platform" in df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        seg_order = ["Low Budget", "Medium Budget", "High Budget"]
        sns.boxplot(
            data=df,
            x="Budget_Segment",
            y=TARGET_COLUMN,
            hue="Budget_Segment",
            order=seg_order,
            ax=axes[0],
            palette="Blues",
            legend=False,
        )
        axes[0].set_title("Sales Distribution by Total Budget Segment", fontweight="bold")
        axes[0].set_xlabel("Budget Segment")
        axes[0].set_ylabel("Sales (k units)")

        sns.boxplot(
            data=df,
            x="Dominant_Platform",
            y=TARGET_COLUMN,
            hue="Dominant_Platform",
            ax=axes[1],
            palette="Set2",
            legend=False,
        )
        axes[1].set_title("Sales Distribution by Dominant Spend Channel", fontweight="bold")
        axes[1].set_xlabel("Dominant Channel")
        axes[1].set_ylabel("Sales (k units)")
        fig.suptitle("Segment & Platform Strategy Comparison", fontsize=14, fontweight="bold")
        fig.tight_layout()
        saved_paths.append(_save_figure(fig, figures_dir / "04_budget_segments_and_platforms.png"))

    return saved_paths
