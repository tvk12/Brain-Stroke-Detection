import pandas as pd
from .config import Config
from .utils import setup_logger

logger = setup_logger(__name__)

def load_data(filepath=Config.DATA_PATH):
    """Loads the dataset from csv."""
    if not filepath.exists():
        logger.error(f"Dataset not found at {filepath}")
        raise FileNotFoundError(f"Dataset not found at {filepath}")
    
    logger.info(f"Loading data from {filepath}")
    df = pd.read_csv(filepath)
    # Basic schema check
    required = set(Config.CATEGORICAL_COLS + Config.NUMERICAL_COLS + [Config.target_col])
    # Note: 'id' is in DROP_COLS, so it might exist but we allow it
    
    missing = required - set(df.columns)
    if missing:
        logger.error(f"Missing columns: {missing}")
        raise ValueError(f"Dataset missing required columns: {missing}")
        
    return df
