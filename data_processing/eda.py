# ============================================================
# data_processing/eda.py
# Exploratory Data Analysis Engine
# Handles all statistical analysis and visualization generation
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server use
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
import warnings
warnings.filterwarnings('ignore')


def fig_to_base64(fig) -> str:
    """Convert a matplotlib figure to a base64 PNG string for Streamlit display."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=120)
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_str


def get_dataset_summary(df: pd.DataFrame) -> dict:
    """
    Generate a comprehensive statistical summary of the dataset.
    
    Returns a dictionary with:
    - shape, dtypes, missing values, duplicates
    - descriptive statistics
    - column categories (numeric vs categorical)
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()

    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_info = missing[missing > 0].to_dict()
    missing_pct_info = missing_pct[missing > 0].to_dict()

    summary = {
        "shape": {"rows": df.shape[0], "columns": df.shape[1]},
        "column_types": {
            "numeric": numeric_cols,
            "categorical": categorical_cols,
            "datetime": datetime_cols,
        },
        "missing_values": missing_info,
        "missing_percentage": missing_pct_info,
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_usage_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 3),
        "numeric_stats": df[numeric_cols].describe().round(4).to_dict() if numeric_cols else {},
        "categorical_stats": {
            col: {
                "unique_values": int(df[col].nunique()),
                "top_value": str(df[col].mode()[0]) if not df[col].mode().empty else "N/A",
                "top_frequency": int(df[col].value_counts().iloc[0]) if not df[col].empty else 0,
            }
            for col in categorical_cols
        },
    }
    return summary


def detect_outliers(df: pd.DataFrame) -> dict:
    """
    Detect outliers in numeric columns using the IQR method.
    Returns a dict with column names and their outlier counts/percentages.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    outlier_report = {}

    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower) | (df[col] > upper)]
        if len(outliers) > 0:
            outlier_report[col] = {
                "count": int(len(outliers)),
                "percentage": round(len(outliers) / len(df) * 100, 2),
                "lower_bound": round(lower, 4),
                "upper_bound": round(upper, 4),
            }

    return outlier_report


def compute_correlations(df: pd.DataFrame) -> dict:
    """
    Compute Pearson correlation matrix for numeric columns.
    Returns top correlated pairs and the full matrix.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        return {"error": "Need at least 2 numeric columns for correlation analysis."}

    corr_matrix = df[numeric_cols].corr().round(4)

    # Extract top correlated pairs (excluding self-correlations)
    pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            col_a = corr_matrix.columns[i]
            col_b = corr_matrix.columns[j]
            val = corr_matrix.iloc[i, j]
            if not np.isnan(val):
                pairs.append({"col_a": col_a, "col_b": col_b, "correlation": round(val, 4)})

    # Sort by absolute correlation value
    pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)

    return {
        "matrix": corr_matrix.to_dict(),
        "top_pairs": pairs[:10],
        "numeric_columns": numeric_cols,
    }


# ============================================================
# CHART GENERATORS
# Each function returns a base64-encoded PNG image
# ============================================================

def plot_correlation_heatmap(df: pd.DataFrame) -> str:
    """Generate a styled correlation heatmap."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        return None

    corr = df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(max(8, len(numeric_cols)), max(6, len(numeric_cols) - 1)))
    mask = np.triu(np.ones_like(corr, dtype=bool))  # Hide upper triangle
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
        center=0, square=True, linewidths=0.5,
        cbar_kws={"shrink": 0.8}, ax=ax
    )
    ax.set_title("Correlation Heatmap", fontsize=16, fontweight='bold', pad=15)
    fig.tight_layout()
    return fig_to_base64(fig)


def plot_missing_values(df: pd.DataFrame) -> str:
    """Bar chart of missing value percentages per column."""
    missing = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
    missing = missing[missing > 0]
    if missing.empty:
        return None

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ['#e74c3c' if v > 20 else '#f39c12' if v > 5 else '#3498db' for v in missing.values]
    bars = ax.bar(missing.index, missing.values, color=colors, edgecolor='white', linewidth=0.8)
    ax.set_xlabel("Columns", fontsize=12)
    ax.set_ylabel("Missing (%)", fontsize=12)
    ax.set_title("Missing Values by Column", fontsize=16, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    for bar, val in zip(bars, missing.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9)
    fig.tight_layout()
    return fig_to_base64(fig)


def plot_distributions(df: pd.DataFrame, max_cols: int = 9) -> str:
    """Grid of histograms for numeric columns."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()[:max_cols]
    if not numeric_cols:
        return None

    n = len(numeric_cols)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows))
    axes = np.array(axes).flatten() if n > 1 else [axes]

    for i, col in enumerate(numeric_cols):
        data = df[col].dropna()
        axes[i].hist(data, bins=30, color='#3498db', edgecolor='white', alpha=0.85)
        axes[i].set_title(col, fontsize=12, fontweight='bold')
        axes[i].set_xlabel("Value")
        axes[i].set_ylabel("Count")
        # Add mean line
        axes[i].axvline(data.mean(), color='#e74c3c', linestyle='--', linewidth=1.5, label=f'Mean: {data.mean():.2f}')
        axes[i].legend(fontsize=8)

    # Hide unused subplots
    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distributions", fontsize=18, fontweight='bold', y=1.01)
    fig.tight_layout()
    return fig_to_base64(fig)


def plot_boxplots(df: pd.DataFrame, max_cols: int = 9) -> str:
    """Grid of boxplots for outlier visualization."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()[:max_cols]
    if not numeric_cols:
        return None

    n = len(numeric_cols)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows))
    axes = np.array(axes).flatten() if n > 1 else [axes]

    for i, col in enumerate(numeric_cols):
        data = df[[col]].dropna()
        bp = axes[i].boxplot(data[col], patch_artist=True, notch=False,
                              medianprops={'color': '#e74c3c', 'linewidth': 2})
        for patch in bp['boxes']:
            patch.set_facecolor('#3498db')
            patch.set_alpha(0.7)
        axes[i].set_title(col, fontsize=12, fontweight='bold')
        axes[i].set_ylabel("Value")

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Boxplots — Outlier Detection", fontsize=18, fontweight='bold', y=1.01)
    fig.tight_layout()
    return fig_to_base64(fig)


def plot_categorical_counts(df: pd.DataFrame, max_cols: int = 6) -> str:
    """Bar charts for categorical column value counts."""
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    # Only plot columns with reasonable cardinality
    cat_cols = [c for c in cat_cols if 1 < df[c].nunique() <= 20][:max_cols]
    if not cat_cols:
        return None

    n = len(cat_cols)
    ncols = min(2, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(8 * ncols, 4 * nrows))
    axes = np.array(axes).flatten() if n > 1 else [axes]

    palette = sns.color_palette("Set2", 20)
    for i, col in enumerate(cat_cols):
        counts = df[col].value_counts().head(15)
        axes[i].bar(counts.index.astype(str), counts.values,
                    color=palette[:len(counts)], edgecolor='white')
        axes[i].set_title(f"{col} — Value Counts", fontsize=12, fontweight='bold')
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Count")
        axes[i].tick_params(axis='x', rotation=45)

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Categorical Variable Distributions", fontsize=18, fontweight='bold', y=1.01)
    fig.tight_layout()
    return fig_to_base64(fig)


def generate_all_charts(df: pd.DataFrame) -> dict:
    """
    Generate all standard EDA charts at once.
    Returns a dict of chart_name -> base64_image_string
    """
    charts = {}
    
    heatmap = plot_correlation_heatmap(df)
    if heatmap:
        charts["correlation_heatmap"] = heatmap

    missing = plot_missing_values(df)
    if missing:
        charts["missing_values"] = missing

    dist = plot_distributions(df)
    if dist:
        charts["distributions"] = dist

    box = plot_boxplots(df)
    if box:
        charts["boxplots"] = box

    cat = plot_categorical_counts(df)
    if cat:
        charts["categorical_counts"] = cat

    return charts
