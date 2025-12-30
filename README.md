# 🧠 Brain Stroke Detection using Machine Learning

A complete, production-ready machine learning pipeline for stroke risk prediction using multiple classification algorithms. This project trains and compares 5 different ML models across various train/test ratios to identify the best performing model for stroke prediction.

## 📋 Overview

- **Objective**: Binary classification to predict stroke risk (0/1) based on healthcare features
- **Dataset**: Healthcare stroke data (5000+ patients, 11 features)
- **Models Evaluated**: 
  - Decision Tree
  - Logistic Regression
  - K-Nearest Neighbors
  - Random Forest
  - Support Vector Machine (SVC)
- **Train/Test Ratios**: 90:10, 80:20, 70:30, 60:40, 50:50
- **Web Interface**: Interactive Streamlit app for predictions

## 🗂️ Project Structure

```
stroke-ml/
├── data/
│   └── healthcare-dataset-stroke-data.csv    # Dataset (gitignored)
├── src/
│   ├── __init__.py
│   ├── config.py                              # Configuration constants
│   ├── utils.py                               # Utility functions (logging, seeding)
│   ├── data_io.py                             # Data loading
│   ├── preprocess.py                          # Preprocessing pipeline
│   ├── train.py                               # Training script ⭐
│   ├── evaluate.py                            # Evaluation metrics
│   └── predict.py                             # Inference logic
├── models/
│   ├── best_model.joblib                      # Saved best model (generated)
│   └── model_metadata.json                    # Model info (generated)
├── reports/
│   ├── metrics_by_ratio.json                  # All metrics (generated)
│   └── leaderboard.csv                        # Results table (generated)
├── plots/
│   └── accuracy_ratio_comparison.png          # Visualization (generated)
├── app/
│   └── app.py                                 # Streamlit web app ⭐
├── tests/
│   ├── test_schema.py                         # Schema validation tests
│   ├── test_preprocess.py                     # Preprocessing tests
│   └── test_inference_consistency.py          # Inference tests
├── requirements.txt                           # Python dependencies
├── .gitignore
└── README.md
```

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone or navigate to project directory
cd stroke-ml

# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate        # On macOS/Linux
# OR
venv\Scripts\activate           # On Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Dataset

The dataset is already included at `data/healthcare-dataset-stroke-data.csv`.

**Dataset Features:**
- `gender`: Male/Female/Other
- `age`: Age of patient
- `hypertension`: 0 (no) or 1 (yes)
- `heart_disease`: 0 (no) or 1 (yes)
- `ever_married`: Yes/No
- `work_type`: Private, Self-employed, Govt_job, children, Never_worked
- `Residence_type`: Urban/Rural
- `avg_glucose_level`: Average glucose level (mg/dL)
- `bmi`: Body Mass Index
- `smoking_status`: formerly smoked, never smoked, smokes, Unknown
- `stroke`: Target variable (0/1)

### 3. Train Models

```bash
# From project root directory
PYTHONPATH=. venv/bin/python -m src.train
```

This will:
- Train all 5 models across all 5 train/test ratios (25 total runs)
- Evaluate each with metrics: accuracy, precision, recall, F1, ROC-AUC
- Select the best model based on ROC-AUC (primary), F1 (secondary), accuracy (tertiary)
- Save the best model to `models/best_model.joblib`
- Generate reports in `reports/` and plots in `plots/`

**Expected Runtime**: 1-2 minutes on a modern laptop

### 4. Run Web Application

```bash
# From project root directory
PYTHONPATH=. venv/bin/streamlit run app/app.py
```

The app will open in your browser at `http://localhost:8501`

### 5. Run Tests

```bash
# From project root directory
PYTHONPATH=. venv/bin/pytest tests/ -v
```

## 📊 Pipeline Details

### Data Preprocessing

1. **Drop Columns**: `id` column removed
2. **Missing Value Imputation**: 
   - Numerical features (age, glucose, BMI, hypertension, heart_disease): Mean imputation
   - Categorical features: Most frequent imputation
3. **Encoding**: OneHotEncoder for categorical features (handles unseen categories)
4. **Scaling**: StandardScaler for numerical features
5. **Pipeline**: All preprocessing bundled with model for consistent train/inference

### Model Training

- Fixed random seed (42) for reproducibility
- Stratified train/test split to preserve class distribution
- Preprocessing fitted on training data only (no data leakage)
- All models support probability estimates for ROC-AUC calculation
- Best model selected across all ratio/model combinations

### Model Selection Criteria

1. **Primary**: ROC-AUC (handles class imbalance well)
2. **Secondary**: F1 Score (balances precision/recall)
3. **Tertiary**: Accuracy (overall correctness)

### Class Imbalance

This dataset has significant class imbalance (~5% stroke cases). The project handles this through:
- Stratified sampling
- ROC-AUC as primary metric
- Probability calibration in SVM

## 🌐 Web Application Features

- **Interactive Input**: Sidebar form for all patient features
- **Real-time Prediction**: Instant stroke risk assessment
- **Risk Visualization**: Color-coded results (green=low risk, red=high risk)
- **Probability Display**: Visual progress bar showing probability
- **Recommendations**: Actionable advice based on prediction
- **Medical Disclaimer**: Clear warning about educational use only
- **Model Info**: Display of model performance metrics

## 🧪 Testing

Three test suites ensure reliability:

1. **Schema Validation** (`test_schema.py`): Verifies dataset structure
2. **Preprocessing** (`test_preprocess.py`): Validates transformation pipeline
3. **Inference Consistency** (`test_inference_consistency.py`): Tests prediction logic

## 📈 Expected Results

After training, you should see:

- **Reports**: 
  - `leaderboard.csv`: All 25 model/ratio combinations ranked
  - `metrics_by_ratio.json`: Detailed metrics in JSON format

- **Plots**:
  - `accuracy_ratio_comparison.png`: Line plot showing how each model's accuracy varies with train/test ratio

- **Model**:
  - `best_model.joblib`: Complete pipeline (preprocessor + classifier)
  - `model_metadata.json`: Model name, metrics, version, features

## 🔧 Advanced Usage

### Batch Predictions

```python
from src.predict import predict_batch
import pandas as pd

# Load new data
new_patients = pd.read_csv("new_patients.csv")

# Predict
results = predict_batch(new_patients)
print(results[['prediction', 'probability']])
```

### Single Prediction (API)

```python
from src.predict import predict_one

patient = {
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

result = predict_one(patient)
print(f"Risk: {result['prediction']}, Probability: {result['probability']:.2%}")
```

## ⚠️ Limitations

- **Not Clinical**: This is an educational project. Do NOT use for actual medical decisions
- **Dataset Bias**: Model reflects patterns in training data which may not generalize
- **Class Imbalance**: ~95% negative cases may bias toward negative predictions
- **Feature Completeness**: Real-world stroke risk involves many more factors
- **Validation**: Model not validated on external clinical datasets

## 📝 Requirements

- Python 3.10+
- pandas >= 2.0.0
- numpy >= 1.24.0
- scikit-learn >= 1.3.0
- joblib >= 1.3.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0
- streamlit >= 1.25.0
- pytest >= 7.4.0

## 🛠️ Troubleshooting

**Issue**: Import errors when running scripts
**Solution**: Always use `PYTHONPATH=. venv/bin/python` or `PYTHONPATH=. venv/bin/streamlit`

**Issue**: Model not found error in app
**Solution**: Run training first: `PYTHONPATH=. venv/bin/python -m src.train`

**Issue**: Test failures
**Solution**: Ensure you're in project root and using `PYTHONPATH=. venv/bin/pytest tests/`

## 📄 License

Educational use only. Not licensed for commercial or medical use.

## 🙏 Acknowledgments

- Dataset: Healthcare Stroke Data (Kaggle)
- Framework: scikit-learn, Streamlit
- Purpose: Machine Learning Education

---

**Built with ❤️ for ML Education**
