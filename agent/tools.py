# ============================================================
# agent/tools.py
# LangChain Tool Definitions for the Data Scientist Agent
# Each tool maps to a specific data analysis capability
# ============================================================

import pandas as pd
import json
from typing import Optional
from langchain.tools import tool


# Global reference to the active dataframe and memory
# These are set by the agent when a dataset is loaded
_active_df: Optional[pd.DataFrame] = None
_active_memory = None


def set_active_dataset(df: pd.DataFrame, memory=None):
    """Called by the app to inject the current dataset into tools."""
    global _active_df, _active_memory
    _active_df = df
    _active_memory = memory


def get_df() -> pd.DataFrame:
    """Helper to safely get the active dataframe."""
    if _active_df is None:
        raise ValueError("No dataset loaded. Please upload a CSV file first.")
    return _active_df


# ============================================================
# TOOL 1: Dataset Summary
# ============================================================
@tool
def dataset_summary_tool(query: str = "") -> str:
    """
    Generate a comprehensive statistical summary of the loaded dataset.
    Use this tool when the user asks about dataset overview, shape, data types,
    missing values, basic statistics, or wants to understand the data.
    Input: any string (e.g. 'summarize', 'give me an overview')
    """
    try:
        from data_processing.eda import get_dataset_summary
        df = get_df()
        summary = get_dataset_summary(df)

        result = f"""
📊 Dataset Summary:
- Shape: {summary['shape']['rows']} rows × {summary['shape']['columns']} columns
- Numeric Columns ({len(summary['column_types']['numeric'])}): {', '.join(summary['column_types']['numeric'][:10]) or 'None'}
- Categorical Columns ({len(summary['column_types']['categorical'])}): {', '.join(summary['column_types']['categorical'][:10]) or 'None'}
- Missing Values: {json.dumps(summary['missing_values']) if summary['missing_values'] else 'None detected ✅'}
- Duplicate Rows: {summary['duplicate_rows']}
- Memory: {summary['memory_usage_mb']} MB

Top Numeric Statistics:
"""
        for col, stats in list(summary['numeric_stats'].items())[:5]:
            if isinstance(stats.get('mean'), (int, float)):
                result += f"  • {col}: mean={stats.get('mean', 0):.3f}, std={stats.get('std', 0):.3f}, min={stats.get('min', 0):.3f}, max={stats.get('max', 0):.3f}\n"

        if _active_memory:
            _active_memory.store_analysis_result("dataset_summary", summary)

        return result.strip()
    except Exception as e:
        return f"Error generating summary: {str(e)}"


# ============================================================
# TOOL 2: Correlation Analysis
# ============================================================
@tool
def correlation_analysis_tool(query: str = "") -> str:
    """
    Compute and explain correlations between numeric variables in the dataset.
    Use this tool when the user asks about relationships between variables,
    what factors are correlated, or wants a correlation analysis.
    Input: any string (e.g. 'show correlations', 'what is related to sales?')
    """
    try:
        from data_processing.eda import compute_correlations
        df = get_df()
        corr_data = compute_correlations(df)

        if "error" in corr_data:
            return corr_data["error"]

        result = "🔗 Correlation Analysis:\n\nTop Correlated Pairs:\n"
        for pair in corr_data["top_pairs"][:8]:
            strength = ""
            abs_val = abs(pair["correlation"])
            if abs_val > 0.7:
                strength = "🔴 Strong"
            elif abs_val > 0.4:
                strength = "🟡 Moderate"
            else:
                strength = "🟢 Weak"
            direction = "positive ↑" if pair["correlation"] > 0 else "negative ↓"
            result += f"  • {pair['col_a']} ↔ {pair['col_b']}: {pair['correlation']:.3f} ({strength}, {direction})\n"

        if _active_memory:
            _active_memory.store_correlation_info(corr_data)

        return result.strip()
    except Exception as e:
        return f"Error in correlation analysis: {str(e)}"


# ============================================================
# TOOL 3: Outlier Detection
# ============================================================
@tool
def outlier_detection_tool(query: str = "") -> str:
    """
    Detect outliers and anomalies in the dataset using IQR and Isolation Forest.
    Use this tool when the user asks about anomalies, unusual data points,
    outliers, or data quality issues.
    Input: any string
    """
    try:
        from data_processing.eda import detect_outliers
        from data_processing.ml_models import detect_anomalies
        df = get_df()

        iqr_outliers = detect_outliers(df)
        iso_result = detect_anomalies(df)

        result = "🔍 Outlier Detection Results:\n\n"

        if iqr_outliers:
            result += "IQR-Based Outliers (per column):\n"
            for col, info in iqr_outliers.items():
                result += f"  • {col}: {info['count']} outliers ({info['percentage']}%) — bounds: [{info['lower_bound']:.2f}, {info['upper_bound']:.2f}]\n"
        else:
            result += "IQR Analysis: No significant column-level outliers detected ✅\n"

        result += f"\nIsolation Forest (row-level anomalies):\n"
        if "error" not in iso_result:
            result += f"  • Detected {iso_result['anomaly_count']} anomalous rows ({iso_result['anomaly_percentage']}% of data)\n"
        else:
            result += f"  • {iso_result['error']}\n"

        return result.strip()
    except Exception as e:
        return f"Error in outlier detection: {str(e)}"


# ============================================================
# TOOL 4: Feature Importance Analysis
# ============================================================
@tool
def feature_importance_tool(target_column: str) -> str:
    """
    Calculate feature importance scores to understand which variables most
    influence a target column, using Random Forest.
    Use this when the user asks 'what factors influence X?' or 'what predicts Y?'
    Input: the name of the target column (e.g. 'sales', 'price', 'churn')
    """
    try:
        from data_processing.ml_models import get_feature_importance
        df = get_df()

        # Try to find the column (case-insensitive)
        col_map = {c.lower(): c for c in df.columns}
        target = col_map.get(target_column.lower().strip(), target_column.strip())

        if target not in df.columns:
            available = ", ".join(df.columns.tolist()[:15])
            return f"Column '{target_column}' not found. Available columns: {available}"

        result_data = get_feature_importance(df, target)

        if "error" in result_data:
            return f"Feature importance error: {result_data['error']}"

        result = f"🎯 Feature Importance for target '{target}':\n"
        result += f"Task type: {result_data['task_type']}\n\n"
        result += "Top features (by importance):\n"

        for i, f in enumerate(result_data['feature_importances'][:10], 1):
            bar = "█" * int(f['importance'] * 50)
            result += f"  {i:2}. {f['feature']:25s} {f['importance']:.4f} {bar}\n"

        if _active_memory:
            _active_memory.store_ml_insights(target, result_data)

        return result.strip()
    except Exception as e:
        return f"Error in feature importance: {str(e)}"


# ============================================================
# TOOL 5: ML Model Recommendations
# ============================================================
@tool
def ml_recommendation_tool(target_column: str = "") -> str:
    """
    Recommend appropriate machine learning models for the dataset.
    Use this when the user asks which model to use, wants to predict something,
    or asks about machine learning approaches.
    Input: target column name (optional) or 'general' for general recommendations
    """
    try:
        from data_processing.ml_models import recommend_models, run_quick_model
        df = get_df()

        target = target_column.strip() if target_column.strip() not in ['', 'general', 'none'] else None

        # Map to actual column name
        if target:
            col_map = {c.lower(): c for c in df.columns}
            target = col_map.get(target.lower(), target)
            if target not in df.columns:
                target = None

        rec_data = recommend_models(df, target)

        result = f"🤖 ML Model Recommendations:\n"
        result += f"Dataset: {rec_data['dataset_size']['rows']} rows, {rec_data['dataset_size']['columns']} cols\n"
        result += f"Detected task: {rec_data['detected_task_type']}\n\n"

        for rec in rec_data["recommendations"][:4]:
            result += f"📦 {rec['model']} ({rec['task']})\n"
            result += f"   Use case: {rec['use_case']}\n"
            result += f"   Pros: {rec['pros']}\n"
            result += f"   Best for: {rec['best_for']}\n\n"

        # Run a quick model evaluation if target is specified
        if target:
            result += f"\n⚡ Quick Model Evaluation on '{target}':\n"
            metrics = run_quick_model(df, target)
            if "error" not in metrics:
                result += f"   Model: {metrics['model']}\n"
                if metrics.get('accuracy'):
                    result += f"   Accuracy: {metrics['accuracy'] * 100:.1f}%\n"
                    result += f"   Cross-Val Accuracy: {metrics['cv_mean_accuracy'] * 100:.1f}% ±{metrics['cv_std']:.3f}\n"
                if metrics.get('r2_score') is not None:
                    result += f"   R² Score: {metrics['r2_score']:.4f}\n"
                    result += f"   MAE: {metrics['mae']:.4f}\n"
                    result += f"   RMSE: {metrics['rmse']:.4f}\n"

        return result.strip()
    except Exception as e:
        return f"Error in ML recommendations: {str(e)}"


# ============================================================
# TOOL 6: EDA Quick Stats (bonus tool)
# ============================================================
@tool
def quick_stats_tool(column_name: str) -> str:
    """
    Get detailed statistics for a specific column.
    Use when the user asks about a specific variable or column.
    Input: column name
    """
    try:
        df = get_df()
        col_map = {c.lower(): c for c in df.columns}
        col = col_map.get(column_name.lower().strip(), column_name.strip())

        if col not in df.columns:
            available = ", ".join(df.columns.tolist()[:15])
            return f"Column '{column_name}' not found. Available: {available}"

        series = df[col]
        result = f"📈 Stats for column '{col}':\n"
        result += f"  Type: {series.dtype}\n"
        result += f"  Non-null count: {series.count()} / {len(series)}\n"
        result += f"  Unique values: {series.nunique()}\n"
        result += f"  Missing: {series.isnull().sum()} ({series.isnull().mean()*100:.1f}%)\n"

        if series.dtype in ['int64', 'float64', 'int32', 'float32']:
            result += f"  Mean: {series.mean():.4f}\n"
            result += f"  Std Dev: {series.std():.4f}\n"
            result += f"  Min: {series.min():.4f}\n"
            result += f"  25th Pct: {series.quantile(0.25):.4f}\n"
            result += f"  Median: {series.median():.4f}\n"
            result += f"  75th Pct: {series.quantile(0.75):.4f}\n"
            result += f"  Max: {series.max():.4f}\n"
        else:
            top5 = series.value_counts().head(5)
            result += "  Top values:\n"
            for val, cnt in top5.items():
                result += f"    - {val}: {cnt} ({cnt/len(series)*100:.1f}%)\n"

        return result.strip()
    except Exception as e:
        return f"Error: {str(e)}"


# ============================================================
# Export all tools as a list for the agent
# ============================================================
ALL_TOOLS = [
    dataset_summary_tool,
    correlation_analysis_tool,
    outlier_detection_tool,
    feature_importance_tool,
    ml_recommendation_tool,
    quick_stats_tool,
]
