import os
from pathlib import Path

class Config:
    PROJECT_ROOT = Path(__file__).parent.parent
    DATA_PATH = PROJECT_ROOT / "data" / "healthcare-dataset-stroke-data.csv"
    MODELS_DIR = PROJECT_ROOT / "models"
    REPORTS_DIR = PROJECT_ROOT / "reports"
    PLOTS_DIR = PROJECT_ROOT / "plots"
    
    RANDOM_SEED = 42
    target_col = "stroke"
    
    # Ratios to evaluate (train_size)
    TRAIN_RATIOS = [0.9, 0.8, 0.7, 0.6, 0.5]
    
    # Model Artifacts
    MODEL_ARTIFACT_NAME = "best_model.joblib"
    SCALER_ARTIFACT_NAME = "scaler.pkl"
    ENCODER_ARTIFACT_NAME = "encoders.pkl" # If separate
    
    # Categorical Columns for encoding
    CATEGORICAL_COLS = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
    # Numerical Columns for scaling (including binary medical history)
    NUMERICAL_COLS = ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease"] 
    # Columns to drop
    DROP_COLS = ["id"]

    # Ensure directories exist
    @classmethod
    def setup_dirs(cls):
        cls.MODELS_DIR.mkdir(exist_ok=True, parents=True)
        cls.REPORTS_DIR.mkdir(exist_ok=True, parents=True)
        cls.PLOTS_DIR.mkdir(exist_ok=True, parents=True)
