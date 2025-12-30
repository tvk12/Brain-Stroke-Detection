import json
import joblib
import pandas as pd
from pathlib import Path
from .config import Config
from .utils import setup_logger

logger = setup_logger(__name__)

def load_model(model_path=None):
    """Loads the trained model pipeline."""
    if model_path is None:
        model_path = Config.MODELS_DIR / Config.MODEL_ARTIFACT_NAME
    
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Please train the model first.")
    
    return joblib.load(model_path)

def load_metadata():
    """Loads model metadata."""
    metadata_path = Config.MODELS_DIR / "model_metadata.json"
    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            return json.load(f)
    return {}

def predict_one(input_dict):
    """
    Predicts stroke probability for a single patient.
    
    Args:
        input_dict: Dictionary with keys matching feature columns
                   (gender, age, hypertension, heart_disease, ever_married, 
                    work_type, Residence_type, avg_glucose_level, bmi, smoking_status)
    
    Returns:
        dict with keys: prediction (0/1), probability (float), model_version, warnings
    """
    warnings = []
    
    try:
        # Load model and metadata
        model = load_model()
        metadata = load_metadata()
        
        # Validate input
        expected_features = metadata.get('feature_columns', [])
        
        # Check for missing fields
        missing = set(expected_features) - set(input_dict.keys())
        if missing:
            warnings.append(f"Missing fields: {missing}")
            # Fill with defaults
            for field in missing:
                if field in Config.NUMERICAL_COLS:
                    input_dict[field] = 0
                else:
                    input_dict[field] = "unknown"
        
        # Create DataFrame
        input_df = pd.DataFrame([input_dict])
        
        # Ensure column order matches
        input_df = input_df[expected_features]
        
        # Predict
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]  # Probability of class 1 (stroke)
        
        return {
            "prediction": int(prediction),
            "probability": float(probability),
            "model_version": metadata.get('version', 'unknown'),
            "model_name": metadata.get('model_name', 'unknown'),
            "warnings": warnings
        }
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return {
            "prediction": None,
            "probability": None,
            "model_version": None,
            "model_name": None,
            "warnings": [str(e)]
        }

def predict_batch(input_df):
    """
    Predicts stroke probability for multiple patients.
    
    Args:
        input_df: DataFrame with feature columns
    
    Returns:
        DataFrame with added columns: prediction, probability
    """
    model = load_model()
    
    predictions = model.predict(input_df)
    probabilities = model.predict_proba(input_df)[:, 1]
    
    result_df = input_df.copy()
    result_df['prediction'] = predictions
    result_df['probability'] = probabilities
    
    return result_df
