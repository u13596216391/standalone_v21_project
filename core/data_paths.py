"""
Data paths configuration.
All raw data paths are hardcoded here. Modify these paths to match your environment.
"""
from pathlib import Path

# Raw data
DATA_V21_JOBLIB = Path("G:/result_test/project513/6.21test/multitask_summary/results_v21/data_v21.joblib")
SCALER_JOBLIB = Path("G:/result_test/project513/6.21test/multitask_summary/results_v21/scaler.joblib")
BEST_MODEL_PTH = Path("G:/result_test/project513/6.21test/multitask_summary/results_v21/best_model_v21.pth")

# Support data
SUPPORT_CSV = Path("G:/result_test/SP/processed/merged_20250629161139_综采数据.csv")

# HMM analysis
HMM_POSTERIORS_CSV = Path("G:/result_test/project513/6.21test/multitask_summary/results_v21/hmm_analysis/hmm_state_posteriors.csv")
WEIGHTING_DIR = Path("G:/result_test/project513/6.21test/multitask_summary/results_v21/hmm_analysis/weighting")

# Config
CONFIG_YAML = Path(__file__).resolve().parent / "config.yaml"
