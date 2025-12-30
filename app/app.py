import streamlit as st
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.predict import predict_one, load_metadata
from src.config import Config

# Page config
st.set_page_config(
    page_title="Brain Stroke Risk Predictor",
    page_icon="🧠",
    layout="wide"
)

# Custom CSS for premium look
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.75rem 1.5rem;
        border-radius: 10px;
        border: none;
        font-weight: 600;
        font-size: 1.1rem;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(0,0,0,0.2);
    }
    .warning-box {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .result-box {
        padding: 2rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .high-risk {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a6f 100%);
        color: white;
    }
    .low-risk {
        background: linear-gradient(135deg, #51cf66 0%, #37b24d 100%);
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.title("🧠 Brain Stroke Risk Predictor")
st.markdown("### Advanced ML-based Stroke Risk Assessment")

# Disclaimer
st.markdown("""
<div class="warning-box">
    <strong>⚠️ Medical Disclaimer:</strong> This is an educational machine learning project and should NOT be used for actual medical diagnosis or treatment decisions. 
    Always consult qualified healthcare professionals for medical advice.
</div>
""", unsafe_allow_html=True)

# Try to load metadata
try:
    metadata = load_metadata()
    model_info = f"**Model:** {metadata.get('model_name', 'Unknown')} | **Version:** {metadata.get('version', 'Unknown')}"
    st.sidebar.success("✅ Model loaded successfully")
    st.sidebar.markdown(model_info)
except Exception as e:
    st.sidebar.error("⚠️ Model not found. Please train the model first.")
    st.sidebar.code("PYTHONPATH=. venv/bin/python -m src.train")
    st.stop()

# Sidebar - Input Form
st.sidebar.header("Patient Information")

# Demographics
age = st.sidebar.number_input("Age", min_value=0, max_value=120, value=45, step=1)
gender = st.sidebar.selectbox("Gender", ["Male", "Female", "Other"])

# Medical History
st.sidebar.subheader("Medical History")
hypertension = st.sidebar.selectbox("Hypertension", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
heart_disease = st.sidebar.selectbox("Heart Disease", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

# Lifestyle
st.sidebar.subheader("Lifestyle & Background")
ever_married = st.sidebar.selectbox("Ever Married", ["Yes", "No"])
work_type = st.sidebar.selectbox("Work Type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
Residence_type = st.sidebar.selectbox("Residence Type", ["Urban", "Rural"])
smoking_status = st.sidebar.selectbox("Smoking Status", ["formerly smoked", "never smoked", "smokes", "Unknown"])

# Clinical Measurements
st.sidebar.subheader("Clinical Measurements")
avg_glucose_level = st.sidebar.number_input("Average Glucose Level (mg/dL)", min_value=0.0, max_value=300.0, value=100.0, step=0.1)
bmi = st.sidebar.number_input("BMI (Body Mass Index)", min_value=0.0, max_value=60.0, value=25.0, step=0.1)

# Predict button
predict_button = st.sidebar.button("🔮 Predict Risk", type="primary")

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("About This Tool")
    st.markdown("""
    This tool uses machine learning to assess stroke risk based on:
    - **Demographics**: Age, Gender
    - **Medical History**: Hypertension, Heart Disease  
    - **Lifestyle Factors**: Marriage status, Work type, Residence, Smoking
    - **Clinical Metrics**: Glucose levels, BMI
    
    The model was trained on healthcare data comparing 5 different algorithms across multiple train/test splits 
    to select the best performing model.
    """)

with col2:
    st.subheader("Model Performance")
    if metadata:
        metrics = metadata.get('metrics', {})
        st.metric("Accuracy", f"{metrics.get('accuracy', 0):.1%}")
        st.metric("F1 Score", f"{metrics.get('f1', 0):.3f}")
        st.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")

# Prediction
if predict_button:
    # Prepare input
    input_data = {
        "gender": gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "ever_married": ever_married,
        "work_type": work_type,
        "Residence_type": Residence_type,
        "avg_glucose_level": avg_glucose_level,
        "bmi": bmi,
        "smoking_status": smoking_status
    }
    
    # Get prediction
    with st.spinner("Analyzing patient data..."):
        result = predict_one(input_data)
    
    # Display result
    st.markdown("---")
    st.subheader("Prediction Result")
    
    if result['prediction'] is not None:
        prediction = result['prediction']
        probability = result['probability']
        
        # Determine risk level
        risk_class = "high-risk" if prediction == 1 else "low-risk"
        risk_text = "HIGH RISK" if prediction == 1 else "LOW RISK"
        
        # Display result box
        st.markdown(f"""
        <div class="result-box {risk_class}">
            <h2 style="margin: 0;">Stroke Risk: {risk_text}</h2>
            <h3 style="margin: 0.5rem 0;">Probability: {probability:.1%}</h3>
        </div>
        """, unsafe_allow_html=True)
        
        # Progress bar for visual
        st.progress(probability)
        
        # Interpretation
        st.subheader("Interpretation")
        if prediction == 1:
            st.warning(f"""
            **High Risk Detected**: The model predicts a {probability:.1%} probability of stroke risk based on the provided information.
            
            **Recommended Actions:**
            - Schedule an immediate consultation with a healthcare provider
            - Discuss risk factors and prevention strategies
            - Consider lifestyle modifications (diet, exercise, stress management)
            - Regular monitoring of blood pressure and glucose levels
            """)
        else:
            st.success(f"""
            **Low Risk**: The model predicts a {probability:.1%} probability of stroke risk based on the provided information.
            
            **Maintenance Recommendations:**
            - Continue healthy lifestyle habits
            - Regular health check-ups
            - Monitor any changes in health conditions
            - Stay physically active and maintain a balanced diet
            """)
        
        # Warnings
        if result['warnings']:
            st.warning("**Warnings:** " + ", ".join(result['warnings']))
            
    else:
        st.error("❌ Prediction failed. Please check the input and try again.")
        if result['warnings']:
            for warning in result['warnings']:
                st.error(warning)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem;">
    <p>Brain Stroke Detection ML Project | Educational Purpose Only</p>
    <p>Trained on healthcare dataset with 5 ML algorithms (Decision Tree, Logistic Regression, KNN, Random Forest, SVM)</p>
</div>
""", unsafe_allow_html=True)
