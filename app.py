import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler

# Page configuration
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        border: none;
        padding: 0.75rem;
        border-radius: 5px;
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }
    </style>
""", unsafe_allow_html=True)

# Load models and preprocessors with caching
@st.cache_resource
def load_models():
    model = joblib.load('KNN_heart.pkl')
    scaler = joblib.load('scaler.pkl')
    expected_columns = joblib.load('columns.pkl')
    return model, scaler, expected_columns

try:
    model, scaler, expected_columns = load_models()
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    st.info("This app predicts heart disease risk based on clinical features.")
    st.markdown("---")
    st.markdown("**About**")
    st.markdown("Built with ❤️ using Streamlit & scikit-learn")
    st.markdown("Model: K-Nearest Neighbors (KNN)")

    # Risk factor info
    with st.expander("📚 Risk Factors"):
        st.markdown("""
        - **Age**: Risk increases with age
        - **Cholesterol**: High levels increase risk
        - **Blood Pressure**: Hypertension is a risk factor
        - **Chest Pain**: Type indicates heart issues
        - **Max HR**: Lower max heart rate can indicate problems
        - **Exercise Angina**: Chest pain during exercise
        """)

# Main content
st.markdown('<p class="main-header">❤️ Heart Disease Prediction System</p>', unsafe_allow_html=True)
st.markdown("---")

# Create two columns for input and results
col1, col2 = st.columns([1.2, 0.8])

with col1:
    st.subheader("📋 Patient Information")

    # Demographics
    demo_col1, demo_col2 = st.columns(2)
    with demo_col1:
        age = st.slider("Age", 18, 100, 45, help="Patient's age in years")
        sex = st.selectbox("Sex", ['Male', 'Female'], index=0)

    with demo_col2:
        resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120,
                                      help="Resting systolic blood pressure")
        cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 600, 200,
                                      help="Serum cholesterol level")

    st.markdown("---")

    # Clinical features
    clinical_col1, clinical_col2 = st.columns(2)
    with clinical_col1:
        chest_pain = st.selectbox("Chest Pain Type",
                                  ["ATA (Asymptomatic)", "NAP (Non-Anginal Pain)",
                                   "TA (Atypical Angina)", "ASY (Typical Angina)"],
                                  help="Type of chest pain experienced")
        fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL",
                                  ["No", "Yes"],
                                  help="Fasting blood sugar level")

    with clinical_col2:
        resting_ecg = st.selectbox("Resting ECG Results",
                                   ["Normal", "ST-T Wave Abnormality", "LVH (Left Ventricular Hypertrophy)"],
                                   help="Resting electrocardiogram results")
        exercise_angina = st.selectbox("Exercise-Induced Angina",
                                       ["No", "Yes"],
                                       help="Chest pain during exercise")

    st.markdown("---")

    # Exercise and heart rate
    hr_col1, hr_col2 = st.columns(2)
    with hr_col1:
        max_hr = st.slider("Maximum Heart Rate", 60, 220, 150,
                          help="Maximum heart rate achieved during exercise")

    with hr_col2:
        oldpeak = st.slider("ST Depression (Oldpeak)", 0.0, 6.0, 1.0, 0.1,
                           help="ST depression induced by exercise relative to rest")

    st_slope = st.selectbox("ST Slope", ["Up (Upsloping)", "Flat", "Down (Downsloping)"],
                           help="Slope of the peak exercise ST segment")

with col2:
    st.subheader("📊 Prediction Results")

    # Placeholder for results
    result_placeholder = st.empty()
    risk_gauge = st.empty()
    feature_importance = st.empty()

    # Info card
    with st.container():
        st.markdown("""
        <div style='background-color: #f0f2f6; padding: 1.5rem; border-radius: 10px; margin: 1rem 0;'>
            <h4 style='margin-top: 0;'>🔍 How it works</h4>
            <p style='margin-bottom: 0;'>Our KNN model analyzes your clinical features and compares them with similar patient profiles to assess heart disease risk.</p>
        </div>
        """, unsafe_allow_html=True)

# Prediction button
if st.button("🔮 Predict Heart Disease Risk", type="primary"):
    with st.spinner("Analyzing patient data..."):
        # Map inputs to model format
        sex_map = 'M' if sex == 'Male' else 'F'
        chest_pain_map = chest_pain.split()[0]
        resting_ecg_map = {'Normal': 'Normal', 'ST-T Wave Abnormality': 'ST', 'LVH (Left Ventricular Hypertrophy)': 'LVH'}[resting_ecg]
        exercise_angina_map = 'Y' if exercise_angina == 'Yes' else 'N'
        st_slope_map = st_slope.split()[0]
        fasting_bs_map = 1 if fasting_bs == 'Yes' else 0

        # Create input dictionary
        raw_input = {
            'Age': age,
            'RestingBP': resting_bp,
            'Cholesterol': cholesterol,
            'FastingBS': fasting_bs_map,
            'MaxHR': max_hr,
            'Oldpeak': oldpeak,
            'Sex_' + sex_map: 1,
            'ChestPainType_' + chest_pain_map: 1,
            'RestingECG_' + resting_ecg_map: 1,
            'ExerciseAngina_' + exercise_angina_map: 1,
            'ST_Slope_' + st_slope_map: 1
        }

        # Fill missing columns
        for col in expected_columns:
            if col not in raw_input:
                raw_input[col] = 0

        # Create DataFrame
        input_df = pd.DataFrame([raw_input])[expected_columns]

        # Scale and predict
        scaled_input = scaler.transform(input_df)
        prediction = model.predict(scaled_input)[0]
        prediction_proba = model.predict_proba(scaled_input)[0]

        # Display results
        if prediction == 1:
            result_placeholder.error("""
                ### ⚠️ High Risk of Heart Disease

                The model predicts a **high risk** of heart disease based on the provided clinical features.

                **Recommendation:** Please consult with a healthcare professional for further evaluation.
            """)

            # Risk gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=prediction_proba[1] * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Risk Level", 'font': {'size': 24}},
                delta={'reference': 50, 'increasing': {'color': "red"}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1},
                    'bar': {'color': "red"},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 30], 'color': "#e8f5e9"},
                        {'range': [30, 70], 'color': "#fff3e0"},
                        {'range': [70, 100], 'color': "#ffebee"}
                    ],
                }))
            fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
            risk_gauge.plotly_chart(fig, use_container_width=True)
        else:
            result_placeholder.success("""
                ### ✅ Low Risk of Heart Disease

                The model predicts a **low risk** of heart disease based on the provided clinical features.

                **Recommendation:** Continue maintaining a healthy lifestyle and regular check-ups.
            """)

            # Risk gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=prediction_proba[1] * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Risk Level", 'font': {'size': 24}},
                delta={'reference': 50, 'increasing': {'color': "green"}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1},
                    'bar': {'color': "green"},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 30], 'color': "#e8f5e9"},
                        {'range': [30, 70], 'color': "#fff3e0"},
                        {'range': [70, 100], 'color': "#ffebee"}
                    ],
                }))
            fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
            risk_gauge.plotly_chart(fig, use_container_width=True)

        # Feature analysis
        with feature_importance:
            st.markdown("#### 📈 Feature Values")

            # Create feature summary
            feature_data = {
                'Feature': ['Age', 'Resting BP', 'Cholesterol', 'Max HR', 'Oldpeak'],
                'Value': [age, resting_bp, cholesterol, max_hr, oldpeak],
                'Risk Impact': ['Medium' if age > 50 else 'Low',
                               'High' if resting_bp > 140 else 'Medium' if resting_bp > 120 else 'Low',
                               'High' if cholesterol > 240 else 'Medium' if cholesterol > 200 else 'Low',
                               'Low' if max_hr > 140 else 'Medium',
                               'High' if oldpeak > 2 else 'Medium' if oldpeak > 1 else 'Low']
            }
            feature_df = pd.DataFrame(feature_data)

            fig = px.bar(feature_df, x='Feature', y='Value', color='Risk Impact',
                        color_discrete_map={'Low': '#4caf50', 'Medium': '#ff9800', 'High': '#f44336'},
                        title="Clinical Features Overview")
            fig.update_layout(showlegend=True, height=300)
            st.plotly_chart(fig, use_container_width=True)

# Additional section for batch predictions
st.markdown("---")
st.subheader("📁 Batch Prediction (CSV Upload)")

uploaded_file = st.file_uploader("Upload a CSV file with patient data", type=['csv'])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.write(f"Uploaded {len(df)} records")

        if st.button("Run Batch Prediction"):
            try:
                # Expected raw columns in the CSV
                required_cols = ['Age', 'RestingBP', 'Cholesterol', 'FastingBS',
                                 'MaxHR', 'Oldpeak', 'Sex', 'ChestPainType',
                                 'RestingECG', 'ExerciseAngina', 'ST_Slope']
                missing = [c for c in required_cols if c not in df.columns]
                if missing:
                    st.error(f"CSV is missing required columns: {', '.join(missing)}")
                else:
                    # One-hot encode the same way training did
                    encoded = pd.get_dummies(
                        df[required_cols],
                        columns=['Sex', 'ChestPainType', 'RestingECG',
                                 'ExerciseAngina', 'ST_Slope']
                    )
                    # Fill missing one-hot columns with 0, match column order
                    for col in expected_columns:
                        if col not in encoded.columns:
                            encoded[col] = 0
                    encoded = encoded[expected_columns]

                    # Scale and predict
                    scaled = scaler.transform(encoded)
                    df['Prediction'] = model.predict(scaled)
                    df['Risk Probability (%)'] = (model.predict_proba(scaled)[:, 1] * 100).round(1)
                    df['Risk'] = df['Prediction'].map({1: 'High Risk', 0: 'Low Risk'})

                    st.success(f"Batch prediction completed for {len(df)} patients!")
                    st.dataframe(df, use_container_width=True)

                    # Summary chart
                    risk_counts = df['Risk'].value_counts().reset_index()
                    risk_counts.columns = ['Risk', 'Count']
                    fig = px.pie(risk_counts, names='Risk', values='Count',
                                 title="Risk Distribution", hole=0.4,
                                 color='Risk',
                                 color_discrete_map={'High Risk': '#f44336', 'Low Risk': '#4caf50'})
                    st.plotly_chart(fig, use_container_width=True)

                    # Download button
                    csv_out = df.to_csv(index=False).encode('utf-8')
                    st.download_button("Download Results as CSV", csv_out,
                                       "heart_disease_predictions.csv", "text/csv")
            except Exception as e:
                st.error(f"Prediction error: {e}")
    except Exception as e:
        st.error(f"Error processing file: {e}")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p><strong>Disclaimer:</strong> This tool is for educational purposes only. Always consult healthcare professionals for medical advice.</p>
    <p>Built with ❤️ by vigrah | Powered by Streamlit & scikit-learn</p>
</div>
""", unsafe_allow_html=True)
