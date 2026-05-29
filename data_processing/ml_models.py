# ============================================================
# data_processing/ml_models.py
# Machine Learning Engine
# Handles feature importance, model recommendations, and auto-ML
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, r2_score, mean_squared_error,
    mean_absolute_error, classification_report
)
from sklearn.impute import SimpleImputer


def fig_to_base64(fig) -> str:
    """Convert matplotlib figure to base64 string."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=120)
    buf.seek(0)
    result = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return result


def detect_task_type(df: pd.DataFrame, target_col: str) -> str:
    """
    Heuristic to determine if a target column is for classification or regression.
    
    Rules:
    - If the target is categorical (object/category) → classification
    - If the target has <= 10 unique integer values → classification
    - Otherwise → regression
    """
    col = df[target_col].dropna()

    if col.dtype in ['object', 'category']:
        return "classification"

    unique_count = col.nunique()
    if unique_count <= 10 and col.dtype in ['int64', 'int32', 'int16']:
        return "classification"

    return "regression"


def preprocess_for_ml(df: pd.DataFrame, target_col: str):
    """
    Prepare dataframe for ML:
    1. Drop rows where target is null
    2. Encode categorical columns
    3. Impute missing values
    4. Return X, y, feature names
    """
    df_clean = df.dropna(subset=[target_col]).copy()
    y = df_clean[target_col].copy()
    X = df_clean.drop(columns=[target_col])

    # Drop datetime columns (not useful without feature engineering)
    datetime_cols = X.select_dtypes(include=['datetime64']).columns.tolist()
    X = X.drop(columns=datetime_cols)

    # Encode categorical features
    le = LabelEncoder()
    for col in X.select_dtypes(include=['object', 'category']).columns:
        X[col] = le.fit_transform(X[col].astype(str))

    # Encode target if classification
    if y.dtype in ['object', 'category']:
        y = le.fit_transform(y.astype(str))
    else:
        y = y.values

    feature_names = X.columns.tolist()

    # Impute missing values with median
    imputer = SimpleImputer(strategy='median')
    X = imputer.fit_transform(X)

    return X, y, feature_names


def get_feature_importance(df: pd.DataFrame, target_col: str) -> dict:
    """
    Use RandomForest to calculate feature importance for a given target column.
    Returns sorted feature importances and a chart.
    """
    if target_col not in df.columns:
        return {"error": f"Column '{target_col}' not found in dataset."}

    try:
        X, y, feature_names = preprocess_for_ml(df, target_col)
        task = detect_task_type(df, target_col)

        if task == "classification":
            model = RandomForestClassifier(n_estimators=100, random_state=42)
        else:
            model = RandomForestRegressor(n_estimators=100, random_state=42)

        model.fit(X, y)
        importances = model.feature_importances_

        feature_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importances
        }).sort_values("importance", ascending=False)

        # Generate chart
        top_n = min(15, len(feature_df))
        top_features = feature_df.head(top_n)

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, top_n))
        bars = ax.barh(top_features['feature'][::-1], top_features['importance'][::-1],
                       color=colors[::-1], edgecolor='white')
        ax.set_xlabel("Importance Score", fontsize=12)
        ax.set_title(f"Feature Importance → Target: '{target_col}'", fontsize=15, fontweight='bold')

        for bar, val in zip(bars, top_features['importance'][::-1]):
            ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                    f'{val:.4f}', va='center', fontsize=9)

        fig.tight_layout()
        chart = fig_to_base64(fig)

        return {
            "target": target_col,
            "task_type": task,
            "feature_importances": feature_df.to_dict(orient='records'),
            "top_feature": feature_df.iloc[0]['feature'],
            "chart": chart,
        }
    except Exception as e:
        return {"error": str(e)}


def recommend_models(df: pd.DataFrame, target_col: str = None) -> dict:
    """
    Analyze the dataset and recommend suitable ML models with justification.
    
    Returns recommendations based on:
    - Dataset size
    - Number of features
    - Task type (classification vs regression)
    - Data characteristics
    """
    n_rows, n_cols = df.shape
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    task_type = None
    if target_col and target_col in df.columns:
        task_type = detect_task_type(df, target_col)

    recommendations = []

    # ---- Regression Models ----
    if task_type == "regression" or task_type is None:
        recommendations.append({
            "model": "Linear Regression",
            "sklearn_class": "sklearn.linear_model.LinearRegression",
            "use_case": "Predict continuous values (sales, price, temperature)",
            "pros": "Simple, fast, interpretable, works well when relationships are linear",
            "cons": "Assumes linearity; poor with complex non-linear patterns",
            "best_for": f"{'✅ Good fit' if n_rows > 100 else '⚠️ Need more data'} — {n_rows} rows",
            "task": "regression",
        })
        recommendations.append({
            "model": "Random Forest Regressor",
            "sklearn_class": "sklearn.ensemble.RandomForestRegressor",
            "use_case": "Robust regression with feature importance",
            "pros": "Handles non-linearity, missing values, and mixed data types",
            "cons": "Less interpretable, slower on very large datasets",
            "best_for": f"{'✅ Excellent fit' if n_rows >= 500 else '✅ Good fit'} — {n_rows} rows",
            "task": "regression",
        })

    # ---- Classification Models ----
    if task_type == "classification" or task_type is None:
        recommendations.append({
            "model": "Logistic Regression",
            "sklearn_class": "sklearn.linear_model.LogisticRegression",
            "use_case": "Binary or multi-class classification (spam, churn, fraud)",
            "pros": "Fast, interpretable, outputs probabilities",
            "cons": "Assumes linear decision boundary",
            "best_for": "Binary classification with many samples",
            "task": "classification",
        })
        recommendations.append({
            "model": "Random Forest Classifier",
            "sklearn_class": "sklearn.ensemble.RandomForestClassifier",
            "use_case": "Multi-class classification with complex features",
            "pros": "Handles imbalanced data, robust to noise, feature importance built-in",
            "cons": "Memory intensive for large datasets",
            "best_for": f"{'✅ Excellent fit' if n_rows >= 200 else '⚠️ Limited data'} — {n_rows} rows",
            "task": "classification",
        })
        recommendations.append({
            "model": "K-Nearest Neighbors",
            "sklearn_class": "sklearn.neighbors.KNeighborsClassifier",
            "use_case": "Pattern-based classification",
            "pros": "Non-parametric, no training phase, works well for clustered data",
            "cons": "Slow at prediction time, sensitive to scale",
            "best_for": f"{'⚠️ May be slow' if n_rows > 10000 else '✅ Good fit'} — {n_rows} rows",
            "task": "classification",
        })

    # ---- Anomaly Detection ----
    recommendations.append({
        "model": "Isolation Forest",
        "sklearn_class": "sklearn.ensemble.IsolationForest",
        "use_case": "Detect anomalies / outliers in the dataset",
        "pros": "Unsupervised, scales well, no need for labeled data",
        "cons": "May need parameter tuning for contamination rate",
        "best_for": "Fraud detection, quality control, sensor data",
        "task": "anomaly_detection",
    })

    return {
        "dataset_size": {"rows": n_rows, "columns": n_cols},
        "numeric_features": len(numeric_cols),
        "categorical_features": len(cat_cols),
        "detected_task_type": task_type or "unknown (no target specified)",
        "recommendations": recommendations,
    }


def run_quick_model(df: pd.DataFrame, target_col: str) -> dict:
    """
    Auto-train a quick RandomForest model and return performance metrics.
    Uses 80/20 train-test split with cross-validation.
    """
    if target_col not in df.columns:
        return {"error": f"Target column '{target_col}' not found."}

    try:
        X, y, feature_names = preprocess_for_ml(df, target_col)
        task = detect_task_type(df, target_col)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        if task == "classification":
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')

            results = {
                "model": "Random Forest Classifier",
                "task": task,
                "target": target_col,
                "accuracy": round(accuracy_score(y_test, y_pred), 4),
                "cv_mean_accuracy": round(cv_scores.mean(), 4),
                "cv_std": round(cv_scores.std(), 4),
                "train_samples": len(X_train),
                "test_samples": len(X_test),
            }
        else:
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            cv_scores = cross_val_score(model, X, y, cv=5, scoring='r2')

            results = {
                "model": "Random Forest Regressor",
                "task": task,
                "target": target_col,
                "r2_score": round(r2_score(y_test, y_pred), 4),
                "mae": round(mean_absolute_error(y_test, y_pred), 4),
                "rmse": round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
                "cv_mean_r2": round(cv_scores.mean(), 4),
                "cv_std": round(cv_scores.std(), 4),
                "train_samples": len(X_train),
                "test_samples": len(X_test),
            }

        return results

    except Exception as e:
        return {"error": str(e)}


def detect_anomalies(df: pd.DataFrame) -> dict:
    """
    Run Isolation Forest anomaly detection on numeric columns.
    Returns anomaly count and which rows are anomalous.
    """
    from sklearn.ensemble import IsolationForest

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        return {"error": "No numeric columns found for anomaly detection."}

    try:
        X = df[numeric_cols].copy()
        imputer = SimpleImputer(strategy='median')
        X_imputed = imputer.fit_transform(X)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_imputed)

        iso = IsolationForest(contamination=0.05, random_state=42)
        labels = iso.fit_predict(X_scaled)  # -1 = anomaly, 1 = normal

        anomaly_mask = labels == -1
        anomaly_count = int(anomaly_mask.sum())
        anomaly_pct = round(anomaly_count / len(df) * 100, 2)

        return {
            "total_rows": len(df),
            "anomaly_count": anomaly_count,
            "anomaly_percentage": anomaly_pct,
            "normal_count": len(df) - anomaly_count,
            "anomaly_indices": np.where(anomaly_mask)[0].tolist()[:20],  # First 20
            "message": f"Detected {anomaly_count} anomalous rows ({anomaly_pct}% of data) using Isolation Forest."
        }
    except Exception as e:
        return {"error": str(e)}
