import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import re
import io
from sklearn.preprocessing import StandardScaler

# Optional PDF support (graceful if not installed)
try:
    import pdfplumber
    HAS_PDF = True
except Exception:
    HAS_PDF = False

# ---------------------------------------------------------------------------
# Medical report parsing — auto-detects format, no required parameter names
# ---------------------------------------------------------------------------

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from a PDF file-like buffer."""
    text = ""
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def parse_pdf_to_dataframe(text: str) -> pd.DataFrame:
    """
    Best-effort parse of PDF-extracted text into a DataFrame with
    Category/Parameter/Value/Unit columns. Falls back to raw lines if no
    table-like structure is detected.
    """
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Try to split into tokens that look like a table row
        parts = re.split(r'\s{2,}|\t|\|', line)
        parts = [p.strip() for p in parts if p.strip()]
        if len(parts) >= 2:
            rows.append(parts)

    if not rows:
        return pd.DataFrame()

    max_cols = max(len(r) for r in rows)
    normalized = [r + [""] * (max_cols - len(r)) for r in rows]
    col_names = ["Category", "Parameter", "Value", "Unit", "Notes"][:max_cols]
    if len(col_names) < max_cols:
        col_names += [f"Col{i}" for i in range(len(col_names), max_cols)]
    df = pd.DataFrame(normalized, columns=col_names[:max_cols])
    return df


def parse_medical_report(df: pd.DataFrame):
    """
    Parses a 'Long Format' medical report into a 'Wide Format' patient record.
    Auto-scans for parameters — no hardcoded column names required beyond
    the long-format structure (Category/Parameter/Value).
    """
    # Detect long-format CSV: needs at least a parameter column and a value column
    param_col = None
    value_col = None
    for c in df.columns:
        if c.lower() in ("parameter", "param", "test", "name", "item"):
            param_col = c
        if c.lower() in ("value", "val", "result", "reading"):
            value_col = c

    if param_col is None or value_col is None:
        return None

    features = {}

    def get_val(param_name):
        mask = df[param_col].astype(str).str.contains(param_name, case=False, na=False)
        match = df[mask]
        if not match.empty:
            return str(match.iloc[0][value_col])
        return None

    # Extract Age (e.g., "91Y 2M 3D" -> 91)
    age_str = get_val("Age")
    if age_str:
        age_match = re.search(r"(\d+)", age_str)
        if age_match:
            features["Age"] = int(age_match.group(1))

    # Extract Sex (Male -> M)
    gender_str = get_val("Gender") or get_val("Sex")
    if gender_str:
        features["Sex"] = "M" if "male" in gender_str.lower() and "female" not in gender_str.lower() else "F"

    # Extract RestingBP (e.g., "110/70" -> 110)
    bp_str = get_val("Blood Pressure")
    if bp_str:
        bp_match = re.search(r"(\d+)", bp_str)
        if bp_match:
            features["RestingBP"] = int(bp_match.group(1))

    # Extract Cholesterol
    chol_str = get_val("Cholesterol") or get_val("Total Cholesterol")
    if chol_str:
        features["Cholesterol"] = float(re.sub(r"[^0-9.]", "", chol_str))

    # Extract MaxHR
    hr_str = get_val("Heart Rate") or get_val("Ventricular Rate")
    if hr_str:
        features["MaxHR"] = int(float(re.sub(r"[^0-9.]", "", hr_str)))

    # Extract FastingBS (Approximate from HbA1c if needed)
    hba1c_str = get_val("HB A1C") or get_val("HbA1c") or get_val("A1C")
    if hba1c_str:
        try:
            features["FastingBS"] = 1 if float(re.sub(r"[^0-9.]", "", hba1c_str)) > 6.5 else 0
        except Exception:
            features["FastingBS"] = 0

    # Defaults for fields that are harder to find in reports
    features.setdefault("Oldpeak", 1.0)
    features.setdefault("ChestPainType", "ASY")
    features.setdefault("RestingECG", "Normal")
    features.setdefault("ExerciseAngina", "N")
    features.setdefault("ST_Slope", "Flat")
    features.setdefault("FastingBS", features.get("FastingBS", 0))

    return pd.DataFrame([features])


def auto_map_columns(df: pd.DataFrame):
    """
    For wide-format CSVs, auto-map common column-name aliases to the
    10 features the model needs. Returns (mapped_df, missing_columns).
    """
    alias_map = {
        "Age": ["age", "patient_age", "age_years"],
        "Sex": ["sex", "gender"],
        "RestingBP": ["restingbp", "resting_bp", "resting_blood_pressure", "blood_pressure", "bp"],
        "Cholesterol": ["cholesterol", "chol", "total_cholesterol"],
        "MaxHR": ["maxhr", "max_hr", "max_heart_rate", "maximum_heart_rate"],
        "Oldpeak": ["oldpeak", "st_depression", "st_depression_exercise"],
        "ChestPainType": ["chestpaintype", "chest_pain_type", "cp"],
        "RestingECG": ["restingecg", "resting_ecg", "ecg"],
        "ExerciseAngina": ["exerciseangina", "exercise_angina"],
        "ST_Slope": ["st_slope", "stslope"],
    }

    # Lowercase column lookup
    lower_to_col = {str(c).lower().strip(): c for c in df.columns}

    mapped = {}
    missing = []
    for target, aliases in alias_map.items():
        found = None
        for alias in aliases:
            if alias in lower_to_col:
                found = lower_to_col[alias]
                break
        if found is not None:
            mapped[target] = df[found]
        else:
            missing.append(target)

    if mapped:
        mapped_df = pd.DataFrame(mapped)
    else:
        mapped_df = df.copy()

    return mapped_df, missing


def read_uploaded_file(uploaded_file) -> pd.DataFrame:
    """
    Auto-detect file type (CSV or PDF) and return a DataFrame.
    For PDFs, extracts text and attempts table-like parsing.
    """
    name = uploaded_file.name.lower()
    file_bytes = uploaded_file.read()

    if name.endswith(".pdf"):
        if not HAS_PDF:
            raise ValueError("PDF support requires the `pdfplumber` package. Please install it.")
        text = extract_text_from_pdf(file_bytes)
        return parse_pdf_to_dataframe(text)

    # Default: treat as CSV
    # Try common separators and encodings
    for sep in [",", ";", "\t", "|"]:
        try:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, sep=sep)
            if df.shape[1] > 1:
                return df
        except Exception:
            continue
    # Last resort: default comma
    uploaded_file.seek(0)
    return pd.read_csv(uploaded_file)


def build_features_from_upload(df: pd.DataFrame):
    """
    Given an uploaded DataFrame, auto-detect its format and return a
    single-row DataFrame with the 10 features the model expects.
    Returns (features_df, error_message_or_None, notes).
    """
    notes = []

    # Detect long-format medical report (Category/Parameter/Value style)
    has_param_value = any(
        c.lower() in ("parameter", "param", "test", "name", "item")
        for c in df.columns
    ) and any(
        c.lower() in ("value", "val", "result", "reading")
        for c in df.columns
    )

    if has_param_value:
        notes.append("Detected long-format medical report (Category/Parameter/Value).")
        wide = parse_medical_report(df)
        if wide is None:
            return None, "Could not parse the long-format report. Make sure it has Parameter and Value columns.", notes
        return wide, None, notes

    # Otherwise: wide format — auto-map columns
    mapped, missing = auto_map_columns(df)
    if missing:
        return None, f"CSV is missing required columns: {', '.join(missing)}", notes

    # Take the first row as the patient record
    row = mapped.iloc[0:1].copy()

    # Normalize types
    try:
        row["Age"] = pd.to_numeric(row["Age"], errors="coerce").fillna(0).astype(int)
    except Exception:
        pass
    try:
        row["RestingBP"] = pd.to_numeric(row["RestingBP"], errors="coerce").fillna(0).astype(int)
    except Exception:
        pass
    try:
        row["Cholesterol"] = pd.to_numeric(row["Cholesterol"], errors="coerce").fillna(0).astype(float)
    except Exception:
        pass
    try:
        row["MaxHR"] = pd.to_numeric(row["MaxHR"], errors="coerce").fillna(0).astype(int)
    except Exception:
        pass
    try:
        row["Oldpeak"] = pd.to_numeric(row["Oldpeak"], errors="coerce").fillna(1.0).astype(float)
    except Exception:
        pass

    # Normalize categorical values
    if "Sex" in row.columns:
        s = str(row["Sex"].iloc[0]).strip().lower()
        row["Sex"] = "M" if s.startswith("m") else ("F" if s.startswith("f") else "M")
    if "ChestPainType" in row.columns:
        row["ChestPainType"] = str(row["ChestPainType"].iloc[0]).strip().upper()
    if "RestingECG" in row.columns:
        row["RestingECG"] = str(row["RestingECG"].iloc[0]).strip()
    if "ExerciseAngina" in row.columns:
        ea = str(row["ExerciseAngina"].iloc[0]).strip().lower()
        row["ExerciseAngina"] = "Y" if ea.startswith("y") else "N"
    if "ST_Slope" in row.columns:
        row["ST_Slope"] = str(row["ST_Slope"].iloc[0]).strip()

    # FastingBS: ensure 0/1
    if "FastingBS" in row.columns:
        try:
            row["FastingBS"] = int(float(row["FastingBS"].iloc[0]))
        except Exception:
            row["FastingBS"] = 0

    return row, None, notes


# ---------------------------------------------------------------------------
# App UI
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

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
    model = joblib.load("KNN_heart.pkl")
    scaler = joblib.load("scaler.pkl")
    expected_columns = joblib.load("columns.pkl")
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
    st.markdown("---")
    st.markdown("**File upload**")
    st.markdown("- CSV: any column naming — auto-detected")
    st.markdown("- PDF: text extraction (requires `pdfplumber`)")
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
        sex = st.selectbox("Sex", ["Male", "Female"], index=0)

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
        sex_map = "M" if sex == "Male" else "F"
        chest_pain_map = chest_pain.split()[0]
        resting_ecg_map = {"Normal": "Normal", "ST-T Wave Abnormality": "ST", "LVH (Left Ventricular Hypertrophy)": "LVH"}[resting_ecg]
        exercise_angina_map = "Y" if exercise_angina == "Yes" else "N"
        st_slope_map = st_slope.split()[0]
        fasting_bs_map = 1 if fasting_bs == "Yes" else 0

        # Create input dictionary
        raw_input = {
            "Age": age,
            "RestingBP": resting_bp,
            "Cholesterol": cholesterol,
            "FastingBS": fasting_bs_map,
            "MaxHR": max_hr,
            "Oldpeak": oldpeak,
            "Sex_" + sex_map: 1,
            "ChestPainType_" + chest_pain_map: 1,
            "RestingECG_" + resting_ecg_map: 1,
            "ExerciseAngina_" + exercise_angina_map: 1,
            "ST_Slope_" + st_slope_map: 1,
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
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Risk Level", "font": {"size": 24}},
                delta={"reference": 50, "increasing": {"color": "red"}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": "red"},
                    "bgcolor": "white",
                    "borderwidth": 2,
                    "bordercolor": "gray",
                    "steps": [
                        {"range": [0, 30], "color": "#e8f5e9"},
                        {"range": [30, 70], "color": "#fff3e0"},
                        {"range": [70, 100], "color": "#ffebee"}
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
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Risk Level", "font": {"size": 24}},
                delta={"reference": 50, "increasing": {"color": "green"}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": "green"},
                    "bgcolor": "white",
                    "borderwidth": 2,
                    "bordercolor": "gray",
                    "steps": [
                        {"range": [0, 30], "color": "#e8f5e9"},
                        {"range": [30, 70], "color": "#fff3e0"},
                        {"range": [70, 100], "color": "#ffebee"}
                    ],
                }))
            fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
            risk_gauge.plotly_chart(fig, use_container_width=True)

        # Feature analysis
        with feature_importance:
            st.markdown("#### 📈 Feature Values")

            # Create feature summary
            feature_data = {
                "Feature": ["Age", "Resting BP", "Cholesterol", "Max HR", "Oldpeak"],
                "Value": [age, resting_bp, cholesterol, max_hr, oldpeak],
                "Risk Impact": ["Medium" if age > 50 else "Low",
                               "High" if resting_bp > 140 else "Medium" if resting_bp > 120 else "Low",
                               "High" if cholesterol > 240 else "Medium" if cholesterol > 200 else "Low",
                               "Low" if max_hr > 140 else "Medium",
                               "High" if oldpeak > 2 else "Medium" if oldpeak > 1 else "Low"]
            }
            feature_df = pd.DataFrame(feature_data)

            fig = px.bar(feature_df, x="Feature", y="Value", color="Risk Impact",
                        color_discrete_map={"Low": "#4caf50", "Medium": "#ff9800", "High": "#f44336"},
                        title="Clinical Features Overview")
            fig.update_layout(showlegend=True, height=300)
            st.plotly_chart(fig, use_container_width=True)

# Additional section for batch predictions
st.markdown("---")
st.subheader("📁 Batch Prediction (File Upload)")

uploaded_file = st.file_uploader("Upload a CSV or PDF patient report", type=["csv", "pdf"])

if uploaded_file is not None:
    try:
        df = read_uploaded_file(uploaded_file)
        st.write(f"Uploaded file: {df.shape[0]} rows × {df.shape[1]} columns")
        with st.expander("Preview uploaded data"):
            st.dataframe(df.head(20), use_container_width=True)

        if st.button("Run Batch Prediction"):
            try:
                features_df, err, notes = build_features_from_upload(df)
                if err:
                    st.error(err)
                else:
                    if notes:
                        for n in notes:
                            st.info(n)

                    # One-hot encode the same way training did
                    required_cols = ["Age", "RestingBP", "Cholesterol", "FastingBS",
                                     "MaxHR", "Oldpeak", "Sex", "ChestPainType",
                                     "RestingECG", "ExerciseAngina", "ST_Slope"]

                    encoded = pd.get_dummies(
                        features_df[required_cols],
                        columns=["Sex", "ChestPainType", "RestingECG",
                                 "ExerciseAngina", "ST_Slope"]
                    )
                    # Fill missing one-hot columns with 0, match column order
                    for col in expected_columns:
                        if col not in encoded.columns:
                            encoded[col] = 0
                    encoded = encoded[expected_columns]

                    # Scale and predict
                    scaled = scaler.transform(encoded)
                    prediction = model.predict(scaled)[0]
                    prediction_proba = model.predict_proba(scaled)[0]

                    if prediction == 1:
                        st.error(f"### ⚠️ High Risk of Heart Disease (probability: {prediction_proba[1]*100:.1f}%)")
                    else:
                        st.success(f"### ✅ Low Risk of Heart Disease (probability: {prediction_proba[1]*100:.1f}%)")

                    # Show extracted features
                    st.markdown("#### 📋 Extracted Features")
                    st.dataframe(features_df, use_container_width=True)

                    # Download button
                    csv_out = features_df.to_csv(index=False).encode("utf-8")
                    st.download_button("Download Extracted Features as CSV", csv_out,
                                       "extracted_features.csv", "text/csv")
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
