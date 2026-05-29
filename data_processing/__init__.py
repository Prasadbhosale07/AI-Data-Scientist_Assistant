# data_processing/__init__.py
from .eda import get_dataset_summary, compute_correlations, detect_outliers, generate_all_charts
from .ml_models import get_feature_importance, recommend_models, run_quick_model, detect_anomalies
