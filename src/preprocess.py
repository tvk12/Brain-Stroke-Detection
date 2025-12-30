from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from .config import Config

def get_preprocessor():
    """
    Returns a sklearn ColumnTransformer for preprocessing.
    - Numerics: SimpleImputer(mean) -> StandardScaler
    - Categoricals: OneHotEncoder(handle_unknown='ignore')
    """
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        # Note: Some categoricals might have missing values too? 
        # The dataset description says BMI has missing, doesn't explicitly mention others.
        # But good to be safe.
        ('imputer', SimpleImputer(strategy='most_frequent')), 
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)) 
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, Config.NUMERICAL_COLS),
            ('cat', categorical_transformer, Config.CATEGORICAL_COLS)
        ],
        remainder='drop' # Drop 'id' and others not listed
    )
    
    return preprocessor
