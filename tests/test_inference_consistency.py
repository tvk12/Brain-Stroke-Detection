import pytest
import sys
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

def test_inference_consistency():
    """Test that predict_one returns consistent results."""
    from src.predict import predict_one
    
    # Sample input
    sample_input = {
        "gender": "Male",
        "age": 67,
        "hypertension": 0,
        "heart_disease": 1,
        "ever_married": "Yes",
        "work_type": "Private",
        "Residence_type": "Urban",
        "avg_glucose_level": 228.69,
        "bmi": 36.6,
        "smoking_status": "formerly smoked"
    }
    
    try:
        result = predict_one(sample_input)
        
        # Check structure
        assert 'prediction' in result
        assert 'probability' in result
        assert 'model_version' in result
        assert 'warnings' in result
        
        # Check types and ranges
        if result['prediction'] is not None:
            assert result['prediction'] in [0, 1]
            assert 0 <= result['probability'] <= 1
            assert isinstance(result['warnings'], list)
            
        print(f"✅ Test passed. Result: {result}")
    except FileNotFoundError:
        # Model not trained yet
        pytest.skip("Model not trained yet. Run training first.")

def test_missing_fields():
    """Test handling of missing input fields."""
    from src.predict import predict_one
    
    incomplete_input = {
        "age": 50,
        "gender": "Female"
    }
    
    try:
        result = predict_one(incomplete_input)
        
        # Should handle gracefully
        assert 'warnings' in result
        print(f"✅ Missing fields handled. Warnings: {result['warnings']}")
    except FileNotFoundError:
        pytest.skip("Model not trained yet. Run training first.")
