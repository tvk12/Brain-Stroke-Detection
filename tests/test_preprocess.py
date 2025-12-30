import pytest
import pandas as pd
import numpy as np
from src.preprocess import get_preprocessor
from src.config import Config

def test_preprocess_pipeline():
    """Test that preprocessor transforms data correctly."""
    # Create dummy data
    data = {
        "gender": ["Male", "Female", "Male"],
        "age": [20, 30, 40],
        "hypertension": [0, 0, 1],
        "heart_disease": [1, 0, 0],
        "ever_married": ["No", "Yes", "Yes"],
        "work_type": ["Private", "Private", "Self-employed"],
        "Residence_type": ["Urban", "Rural", "Urban"],
        "avg_glucose_level": [80.5, 90.0, 100.5],
        "bmi": [25.0, np.nan, 30.0], # Test imputation
        "smoking_status": ["never smoked", "smokes", "unknown"],
        "id": [1, 2, 3],
        "stroke": [0, 0, 1]
    }
    df = pd.DataFrame(data)
    
    preprocessor = get_preprocessor()
    
    # Fit transform
    X_processed = preprocessor.fit_transform(df)
    
    # Check output shape
    # Numerics: 5 (age, glucose, bmi, hyper, heart)
    # Cats: 
    # gender: 2 (M, F) usually
    # ever_married: 2 (Yes, No)
    # work_type: 2 in this sample (Private, Self-emp) -> OHE will create columns based on fit
    # Residence: 2 (Urban, Rural)
    # smoking: 3 (never, smokes, unknown)
    # Total cols depends on the unique values in this small df.
    
    assert X_processed.shape[0] == 3
    assert X_processed.shape[1] > 5 # At least the numerics + some one-hot
    
    # Verify BMI imputation (no NaNs)
    assert not np.isnan(X_processed).any()
    
    print("Preprocessing test passed, shape:", X_processed.shape)
