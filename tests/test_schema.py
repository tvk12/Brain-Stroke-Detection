import pytest
import pandas as pd
from src.config import Config
from src.data_io import load_data

def test_load_data_schema():
    """Test that data can be loaded and has correct columns."""
    df = load_data()
    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    
    # Check for critical columns
    for col in Config.NUMERICAL_COLS:
        assert col in df.columns
    for col in Config.CATEGORICAL_COLS:
        assert col in df.columns
    assert Config.target_col in df.columns

def test_missing_file():
    """Test error on missing file."""
    # Temporarily clean any path override if we had one
    with pytest.raises(FileNotFoundError):
        load_data(filepath=Config.PROJECT_ROOT / "non_existent.csv")
