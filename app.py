import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import re
import io

# ---------------------------------------------------------------------------
# Optional libraries (app degrades gracefully if missing)
# ---------------------------------------------------------------------------
try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except Exception:
    HAS_PDFPLUMBER = False

try:
    from pypdf import PdfReader
    HAS_PYPDF = True
except Exception:
    try:
        from PyPDF2 import PdfReader
        HAS_PYPDF = True
    except Exception:
        HAS_PYPDF = False

try:
    import pytesseract
    from PIL import Image
    HAS_OCR = True
    try:
        pytesseract.get_tesseract_version()
        HAS_TESSERACT_BIN = True
    except Exception:
        HAS_TESSERACT_BIN = False
except Exception:
    HAS_OCR = False
    HAS_TESSERACT_BIN = False

try:
    from pdf2image import convert_from_path, convert_from_bytes
    HAS_PDF2IMAGE = True
except Exception:
    HAS_PDF2IMAGE = False


DEFAULTS = {
    "Age": 0, "RestingBP": 0, "Cholesterol": 0.0, "FastingBS": 0,
    "MaxHR": 0, "Oldpeak": 1.0, "Sex": "M", "ChestPainType": "ASY",
    "RestingECG": "Normal", "ExerciseAngina": "N", "ST_Slope": "Flat",
}

REQUIRED_COLS = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak",
                 "Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]

INSTALL_HELP = (
    "**To read scanned PDFs, you need the OCR engine (tesseract) installed.**\n\n"
    "- **Windows:** download the installer from "
    "[UB-Mannheim tesseract](https://github.com/UB-Mannheim/tesseract/wiki) and install it "
    "(accept the default path `C:\\Program Files\\Tesseract-OCR`).\n"
    "- **Then** make sure `pytesseract` can find it: run\n"
    "  `python -c \"import pytesseract; print(pytesseract.get_tesseract_version())\"`\n"
    "  in the same terminal you use to run `streamlit run app.py`.\n"
    "- **Streamlit Cloud:** include a `packages.txt` file with `tesseract-ocr` in your repo root "
    "(Streamlit Cloud installs OS-level dependencies from it).\n\n"
    "CSV files never need OCR and work today."
)


# ---------------------------------------------------------------------------
# PDF reading (multi-strategy)
# ---------------------------------------------------------------------------

def _table_to_df(tbl):
    if not tbl:
        return pd.DataFrame()
    header = [str(c).strip() if c is not None else "" for c in tbl[0]]
    rows = [r for r in tbl[1:] if any(str(c).strip() for c in r if c is not None)]
    if not rows:
        return pd.DataFrame()
    maxc = max(len(r) for r in rows)
    if len(header) < maxc:
        header = header + [f"Col{i}" for i in range(len(header), maxc)]
    norm = [list(r) + [None] * (maxc - len(r)) for r in rows]
    return pd.DataFrame(norm, columns=header[:maxc])


def extract_pdf_text(file_bytes):
    text = ""
    if HAS_PDFPLUMBER:
        try:
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                for page in pdf.pages:
                    t = page.extract_text()
                    if t:
                        text += t + "\n"
        except Exception:
            pass
    if not text.strip() and HAS_PYPDF:
        try:
            reader = PdfReader(io.BytesIO(file_bytes))
            for page in reader.pages:
                t = page.extract_text() or ""
                text += t + "\n"
        except Exception:
            pass
    return text


def extract_pdf_tables(file_bytes):
    tables = []
    if not HAS_PDFPLUMBER:
        return tables
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                for tbl in page.extract_tables():
                    df = _table_to_df(tbl)
                    if not df.empty and df.shape[1] >= 2 and df.shape[0] >= 1:
                        tables.append(df)
    except Exception:
        pass
    return tables


def _render_pages_to_images(file_bytes, dpi=200):
    """Return a list of PIL Images for each page of the PDF."""
    images = []
    if HAS_PDFPLUMBER:
        try:
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                for page in pdf.pages:
                    try:
                        images.append(page.to_image(resolution=dpi).original)
                        continue
                    except Exception:
                        pass
                    try:
                        from pdf2image import convert_from_bytes
                        # per-page conversion via first_page/last_page
                        img = convert_from_bytes(
                            file_bytes, first_page=page.page_number,
                            last_page=page.page_number, dpi=dpi
                        )[0]
                        images.append(img)
                    except Exception:
                        pass
        except Exception:
            pass
    if not images and HAS_PDF2IMAGE:
        try:
            images = convert_from_bytes(file_bytes, dpi=dpi)
        except Exception:
            pass
    return images


def ocr_pdf(file_bytes):
    """OCR every page. Returns extracted text and a status string."""
    if not (HAS_OCR and HAS_TESSERACT_BIN):
        return "", "OCR not configured (pytesseract or tesseract binary missing)."
    images = _render_pages_to_images(file_bytes)
    if not images:
        return "", "Could not rasterize PDF pages (poppler/pdf2image missing)."
    parts = []
    for img in images:
        try:
            parts.append(pytesseract.image_to_string(img))
        except Exception:
            pass
    return "\n".join(parts), "OCR complete."


def _first_number(s):
    if s is None:
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", str(s))
    return float(m.group(0)) if m else None


def _find_line(lines, keys, must_contain=None):
    for key in keys:
        k = key.lower()
        for ln in lines:
            if k in ln.lower():
                if must_contain is None or all(m.lower() in ln.lower() for m in must_contain):
                    return ln
    return None


def extract_features_from_text(text):
    features = dict(DEFAULTS)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None, {}

    found = {}

    line = _find_line(lines, ["age (yrs)", "patient age", "age"])
    if line:
        nums = re.findall(r"\d{1,3}", line)
        if nums:
            val = int(nums[0])
            if 0 < val <= 130:
                features["Age"] = val
                found["Age"] = line.strip()

    line = _find_line(lines, ["gender", "sex"])
    if line:
        low = line.lower()
        if "male" in low and "female" not in low:
            features["Sex"] = "M"
        elif "female" in low:
            features["Sex"] = "F"
        elif "m" == low.strip()[:1] or "m " in low[:5]:
            features["Sex"] = "M"
        elif "f" == low.strip()[:1] or "f " in low[:5]:
            features["Sex"] = "F"
        found["Sex"] = line.strip()

    line = _find_line(lines, ["blood pressure", "bp"])
    if line:
        m = re.search(r"(\d{2,3})\s*/\s*(\d{2,3})", line)
        if m:
            features["RestingBP"] = int(m.group(1))
        else:
            n = _first_number(line)
            if n is not None and 60 < n < 300:
                features["RestingBP"] = int(n)
        found["RestingBP"] = line.strip()

    line = _find_line(lines, ["cholesterol, total", "total cholesterol", "serum cholesterol", "cholesterol"])
    if line:
        n = _first_number(line)
        if n is not None and 50 < n < 1000:
            features["Cholesterol"] = n
        found["Cholesterol"] = line.strip()

    line = _find_line(lines, ["max heart rate", "maximum heart rate", "heart rate", "ventricular rate", "maxhr"])
    if line:
        n = _first_number(line)
        if n is not None and 40 < n < 300:
            features["MaxHR"] = int(n)
        found["MaxHR"] = line.strip()

    line = _find_line(lines, ["hba1c", "hba 1c", "glycated hemoglobin", "a1c"])
    if line:
        n = _first_number(line)
        if n is not None and 0 < n < 20:
            features["FastingBS"] = 1 if n > 6.5 else 0
        found["FastingBS"] = line.strip()

    return (features if len(found) >= 3 else None), found


def build_features_from_table(df):
    param_col = None
    value_col = None
    for c in df.columns:
        cl = str(c).lower().strip()
        if cl in ("parameter", "param", "test", "name", "item", "investigation"):
            param_col = c
        if cl in ("value", "val", "result", "reading", "results"):
            value_col = c

    if param_col and value_col:
        feats = dict(DEFAULTS)
        m = df[df[param_col].astype(str).str.contains("age", case=False, na=False, regex=False)]
        if not m.empty:
            mm = re.search(r"\d+", str(m.iloc[0][value_col]))
            if mm:
                feats["Age"] = int(mm.group(0))
        m = df[df[param_col].astype(str).str.contains("gender|sex", case=False, na=False, regex=True)]
        if not m.empty:
            low = str(m.iloc[0][value_col]).lower()
            feats["Sex"] = "M" if "male" in low and "female" not in low else ("F" if "female" in low else "M")
        m = df[df[param_col].astype(str).str.contains("blood pressure", case=False, na=False, regex=False)]
        if not m.empty:
            mm = re.search(r"(\d+)", str(m.iloc[0][value_col]))
            if mm:
                feats["RestingBP"] = int(mm.group(1))
        mask = df[param_col].astype(str).str.contains("cholesterol", case=False, na=False, regex=False)
        m = df[mask]
        if not m.empty:
            total = m[m[param_col].astype(str).str.contains("total", case=False, na=False, regex=False)]
            if not total.empty:
                m = total
            mm = re.search(r"\d+(?:\.\d+)?", str(m.iloc[0][value_col]))
            if mm:
                try:
                    feats["Cholesterol"] = float(mm.group(0))
                except Exception:
                    pass
        mask = df[param_col].astype(str).str.contains("heart rate|ventricular rate|max hr", case=False, na=False, regex=True)
        m = df[mask]
        if not m.empty:
            mm = re.search(r"\d+", str(m.iloc[0][value_col]))
            if mm:
                feats["MaxHR"] = int(mm.group(0))
        mask = df[param_col].astype(str).str.contains("a1c|hba", case=False, na=False, regex=True)
        m = df[mask]
        if not m.empty:
            mm = re.search(r"\d+\.?\d*", str(m.iloc[0][value_col]))
            if mm:
                try:
                    feats["FastingBS"] = 1 if float(mm.group(0)) > 6.5 else 0
                except Exception:
                    pass
        return pd.DataFrame([feats]), "Long-format report (Parameter/Value) detected."

    lower_to_col = {str(c).lower().strip(): c for c in df.columns}
    alias_map = {
        "Age": ["age", "patient_age", "age_years", "age (yrs)"],
        "Sex": ["sex", "gender"],
        "RestingBP": ["restingbp", "resting_bp", "blood_pressure", "bp", "resting blood pressure"],
        "Cholesterol": ["cholesterol", "chol", "total_cholesterol"],
        "MaxHR": ["maxhr", "max_hr", "max_heart_rate", "maximum_heart_rate"],
        "Oldpeak": ["oldpeak", "st_depression"],
        "ChestPainType": ["chestpaintype", "chest_pain_type", "cp"],
        "RestingECG": ["restingecg", "resting_ecg", "ecg"],
        "ExerciseAngina": ["exerciseangina", "exercise_angina", "exang"],
        "ST_Slope": ["st_slope", "stslope", "slope"],
    }
    mapped, missing = {}, []
    for target, aliases in alias_map.items():
        hit = None
        for a in aliases:
            if a in lower_to_col:
                hit = lower_to_col[a]
                break
        if hit is not None:
            mapped[target] = df[hit]
        else:
            missing.append(target)
    if not missing:
        return pd.DataFrame([{k: (v.iloc[0] if hasattr(v, "iloc") else v) for k, v in mapped.items()}]), "Wide-format table detected."
    return None, None


def read_pdf(file_bytes):
    diag = {"pages": 0, "text_chars": 0, "tables_found": 0, "ocr_used": False,
            "text_sample": "", "ocr_note": ""}

    text = extract_pdf_text(file_bytes)
    diag["text_chars"] = len(text.strip())
    diag["text_sample"] = text[:400]

    if HAS_PDFPLUMBER:
        try:
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                diag["pages"] = len(pdf.pages)
        except Exception:
            pass

    tables = extract_pdf_tables(file_bytes)
    diag["tables_found"] = len(tables)

    # If there is no digital text (scanned PDF), try OCR
    if diag["text_chars"] < 200:
        ocr_text, ocr_status = ocr_pdf(file_bytes)
        diag["ocr_note"] = ocr_status
        if ocr_text.strip():
            text = ocr_text
            diag["text_chars"] = len(text.strip())
            diag["ocr_used"] = True
            diag["text_sample"] = text[:400]
        else:
            diag["text_sample"] = (diag["text_sample"] or "") + "\n[OCR: " + ocr_status + "]"

    # 1) Keyword-based extraction from text
    feats, found = extract_features_from_text(text)
    if feats is not None:
        note = "Extracted from PDF text using field matching."
        if diag["ocr_used"]:
            note = "Extracted from PDF via OCR (scanned document) using field matching."
        if found:
            note += " Matched lines: " + "; ".join(f"{k} ← '{v[:60]}'" for k, v in list(found.items())[:6])
        return pd.DataFrame([feats]), note, diag

    # 2) Table-based extraction
    for tbl in tables:
        row, note = build_features_from_table(tbl)
        if row is not None:
            return row, note, diag

    # 3) Plain text lines that look like Parameter/Value pairs
    if text.strip():
        rows = []
        for ln in text.splitlines():
            parts = [p.strip() for p in re.split(r"\s{2,}|\t|\|", ln) if p.strip()]
            if len(parts) >= 2:
                rows.append(parts)
        if rows:
            maxc = max(len(r) for r in rows)
            norm = [r + [""] * (maxc - len(r)) for r in rows]
            header = [f"Col{i}" for i in range(maxc)]
            df = pd.DataFrame(norm, columns=header)
            row, note = build_features_from_table(df)
            if row is not None:
                return row, note, diag

    return pd.DataFrame(), "Could not extract enough data from this PDF. Check the diagnostics below, or use manual entry.", diag


def read_uploaded_file(uploaded_file):
    name = uploaded_file.name.lower()
    file_bytes = uploaded_file.read()

    if name.endswith(".pdf"):
        return read_pdf(file_bytes)

    note = "CSV parsed."
    for sep in [",", ";", "\t", "|"]:
        try:
            uploaded_file.seek(0)
            df = pd.read_csv(io.BytesIO(file_bytes), sep=sep)
            if df.shape[1] > 1:
                return df, note, {}
        except Exception:
            continue
    uploaded_file.seek(0)
    df = pd.read_csv(io.BytesIO(file_bytes))
    return df, note, {}


def normalize_features_row(row):
    row = row.copy()
    # Clean numeric columns — coerce to number, replace NaN with default
    for col in ["Age", "RestingBP", "MaxHR"]:
        val = row[col] if col in row.columns else 0
        try:
            val = pd.to_numeric(val, errors="coerce")
        except Exception:
            val = 0
        if pd.isna(val):
            val = 0
        row[col] = int(val)
    for col in ["Cholesterol", "Oldpeak"]:
        val = row[col] if col in row.columns else 0.0
        try:
            val = pd.to_numeric(val, errors="coerce")
        except Exception:
            val = 0.0
        if pd.isna(val):
            val = 0.0
        row[col] = float(val)
    if "FastingBS" not in row.columns:
        row["FastingBS"] = 0
    try:
        fbs = pd.to_numeric(row["FastingBS"], errors="coerce")
        row["FastingBS"] = int(fbs) if pd.notna(fbs) else 0
    except Exception:
        row["FastingBS"] = 0

    # Clean categorical columns — always strings, never NaN
    if "Sex" in row.columns:
        s = str(row["Sex"]).strip().lower()
        row["Sex"] = "M" if s.startswith("m") else ("F" if s.startswith("f") else "M")
    else:
        row["Sex"] = "M"
    if "ChestPainType" in row.columns:
        row["ChestPainType"] = str(row["ChestPainType"]).strip().upper() or "ASY"
    else:
        row["ChestPainType"] = "ASY"
    if "RestingECG" in row.columns:
        row["RestingECG"] = str(row["RestingECG"]).strip() or "Normal"
    else:
        row["RestingECG"] = "Normal"
    if "ExerciseAngina" in row.columns:
        ea = str(row["ExerciseAngina"]).strip().lower()
        row["ExerciseAngina"] = "Y" if ea.startswith("y") else "N"
    else:
        row["ExerciseAngina"] = "N"
    if "ST_Slope" in row.columns:
        row["ST_Slope"] = str(row["ST_Slope"]).strip() or "Flat"
    else:
        row["ST_Slope"] = "Flat"
    return row


def features_to_model_frame(row):
    row = normalize_features_row(row)
    full = dict(DEFAULTS)
    full.update({k: v for k, v in row.to_dict().items() if pd.notna(v)})
    row = pd.DataFrame([full])[REQUIRED_COLS]

    # Make sure every categorical column is a plain string column
    for c in ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]:
        row[c] = row[c].astype(str)

    encoded = pd.get_dummies(row[REQUIRED_COLS], columns=["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"])
    return encoded, row


def manual_entry_form():
    with st.form("manual_entry"):
        st.subheader("✍️ Manual Entry")
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Age", 0, 120, 45)
            sex = st.selectbox("Sex", ["Male", "Female"])
            resting_bp = st.number_input("Resting BP (mm Hg)", 40, 300, 120)
        with c2:
            cholesterol = st.number_input("Cholesterol (mg/dL)", 0, 1000, 200)
            max_hr = st.number_input("Max Heart Rate", 20, 300, 150)
            oldpeak = st.number_input("Oldpeak (ST depression)", 0.0, 10.0, 1.0, 0.1)
        cp = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
        fb = st.selectbox("Fasting Blood Sugar > 120 mg/dL", ["No", "Yes"])
        ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
        ea = st.selectbox("Exercise Angina", ["No", "Yes"])
        slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])
        submitted = st.form_submit_button("Predict from manual entry")

    if submitted:
        row = pd.DataFrame([{
            "Age": age, "Sex": "M" if sex == "Male" else "F",
            "RestingBP": resting_bp, "Cholesterol": float(cholesterol),
            "MaxHR": int(max_hr), "Oldpeak": float(oldpeak),
            "ChestPainType": cp, "FastingBS": 1 if fb == "Yes" else 0,
            "RestingECG": ecg, "ExerciseAngina": "Y" if ea == "Yes" else "N",
            "ST_Slope": slope,
        }])
        encoded, _ = features_to_model_frame(row)
        scaled = scaler.transform(encoded[expected_columns])
        pred = model.predict(scaled)[0]
        proba = model.predict_proba(scaled)[0]
        if pred == 1:
            st.error(f"### ⚠️ High Risk of Heart Disease (probability: {proba[1]*100:.1f}%)")
        else:
            st.success(f"### ✅ Low Risk of Heart Disease (probability: {proba[1]*100:.1f}%)")
        st.dataframe(row, use_container_width=True)
        csv_out = row.to_csv(index=False).encode("utf-8")
        st.download_button("Download Features as CSV", csv_out, "extracted_features.csv", "text/csv")


# ---------------------------------------------------------------------------
# App UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
    <style>
    .main-header { font-size: 2.5rem; font-weight: bold; color: #1f77b4; text-align: center; margin-bottom: 1rem; }
    .stButton>button { width: 100%; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; font-weight: bold; border: none; padding: 0.75rem; border-radius: 5px; }
    .stButton>button:hover { background: linear-gradient(135deg, #764ba2 0%, #667eea 100%); }
    </style>
""", unsafe_allow_html=True)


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


with st.sidebar:
    st.header("⚙️ Settings")
    st.info("This app predicts heart disease risk based on clinical features.")
    st.markdown("---")
    st.markdown("**About**")
    st.markdown("Built with ❤️ using Streamlit & scikit-learn")
    st.markdown("Model: K-Nearest Neighbors (KNN)")
    st.markdown("---")
    st.markdown("**File upload**")
    st.markdown("- CSV: auto-detects columns (works today)")
    st.markdown("- PDF: text/table/keyword extraction, then OCR for scanned pages")
    if not HAS_OCR:
        st.warning("OCR not configured — scanned PDFs need manual entry.")
    elif not HAS_TESSERACT_BIN:
        st.warning("pytesseract installed but the tesseract binary is missing.")
    with st.expander("📚 Risk Factors"):
        st.markdown("""
        - **Age**: Risk increases with age
        - **Cholesterol**: High levels increase risk
        - **Blood Pressure**: Hypertension is a risk factor
        - **Chest Pain**: Type indicates heart issues
        - **Max HR**: Lower max heart rate can indicate problems
        - **Exercise Angina**: Chest pain during exercise
        """)


st.markdown('<p class="main-header">❤️ Heart Disease Prediction System</p>', unsafe_allow_html=True)
st.markdown("---")

col1, col2 = st.columns([1.2, 0.8])

with col1:
    st.subheader("📋 Patient Information")
    demo_col1, demo_col2 = st.columns(2)
    with demo_col1:
        age = st.slider("Age", 18, 100, 45, help="Patient's age in years")
        sex = st.selectbox("Sex", ["Male", "Female"], index=0)
    with demo_col2:
        resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120, help="Resting systolic blood pressure")
        cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 600, 200, help="Serum cholesterol level")

    st.markdown("---")
    clinical_col1, clinical_col2 = st.columns(2)
    with clinical_col1:
        chest_pain = st.selectbox("Chest Pain Type", ["ATA (Asymptomatic)", "NAP (Non-Anginal Pain)", "TA (Atypical Angina)", "ASY (Typical Angina)"], help="Type of chest pain experienced")
        fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", ["No", "Yes"], help="Fasting blood sugar level")
    with clinical_col2:
        resting_ecg = st.selectbox("Resting ECG Results", ["Normal", "ST-T Wave Abnormality", "LVH (Left Ventricular Hypertrophy)"], help="Resting electrocardiogram results")
        exercise_angina = st.selectbox("Exercise-Induced Angina", ["No", "Yes"], help="Chest pain during exercise")

    st.markdown("---")
    hr_col1, hr_col2 = st.columns(2)
    with hr_col1:
        max_hr = st.slider("Maximum Heart Rate", 60, 220, 150, help="Maximum heart rate achieved during exercise")
    with hr_col2:
        oldpeak = st.slider("ST Depression (Oldpeak)", 0.0, 6.0, 1.0, 0.1, help="ST depression induced by exercise relative to rest")
    st_slope = st.selectbox("ST Slope", ["Up (Upsloping)", "Flat", "Down (Downsloping)"], help="Slope of the peak exercise ST segment")

with col2:
    st.subheader("📊 Prediction Results")
    result_placeholder = st.empty()
    risk_gauge = st.empty()
    feature_importance = st.empty()
    with st.container():
        st.markdown("""
        <div style='background-color: #f0f2f6; padding: 1.5rem; border-radius: 10px; margin: 1rem 0;'>
            <h4 style='margin-top: 0;'>🔍 How it works</h4>
            <p style='margin-bottom: 0;'>Our KNN model analyzes your clinical features and compares them with similar patient profiles to assess heart disease risk.</p>
        </div>
        """, unsafe_allow_html=True)


def run_prediction(row, label="Prediction"):
    encoded, _ = features_to_model_frame(row)
    scaled = scaler.transform(encoded[expected_columns])
    pred = model.predict(scaled)[0]
    proba = model.predict_proba(scaled)[0]
    if pred == 1:
        st.error(f"### ⚠️ High Risk of Heart Disease (probability: {proba[1]*100:.1f}%)")
    else:
        st.success(f"### ✅ Low Risk of Heart Disease (probability: {proba[1]*100:.1f}%)")
    st.dataframe(row, use_container_width=True)
    csv_out = row.to_csv(index=False).encode("utf-8")
    st.download_button("Download Features as CSV", csv_out, "extracted_features.csv", "text/csv")
    return pred, proba


if st.button("🔮 Predict Heart Disease Risk", type="primary"):
    with st.spinner("Analyzing patient data..."):
        row = pd.DataFrame([{
            "Age": age, "Sex": "M" if sex == "Male" else "F",
            "RestingBP": resting_bp, "Cholesterol": float(cholesterol),
            "MaxHR": int(max_hr), "Oldpeak": float(oldpeak),
            "ChestPainType": chest_pain.split()[0], "FastingBS": 1 if fasting_bs == "Yes" else 0,
            "RestingECG": {"Normal": "Normal", "ST-T Wave Abnormality": "ST", "LVH (Left Ventricular Hypertrophy)": "LVH"}[resting_ecg],
            "ExerciseAngina": "Y" if exercise_angina == "Yes" else "N",
            "ST_Slope": st_slope.split()[0],
        }])
        run_prediction(row)


st.markdown("---")
st.subheader("📁 Batch Prediction (File Upload)")

uploaded_file = st.file_uploader("Upload a CSV or PDF patient report", type=["csv", "pdf"])

if uploaded_file is not None:
    try:
        df, note, diag = read_uploaded_file(uploaded_file)
        st.write(f"Uploaded file: {df.shape[0]} rows × {df.shape[1]} columns")
        if note:
            st.info(note)

        if diag:
            with st.expander("🔎 PDF extraction diagnostics"):
                st.write(f"Pages: {diag.get('pages', 0)} | Text chars: {diag.get('text_chars', 0)} | "
                         f"Tables found: {diag.get('tables_found', 0)} | OCR used: {diag.get('ocr_used', False)}")
                if diag.get("ocr_note"):
                    st.write(f"OCR status: {diag['ocr_note']}")
                if diag.get("text_sample"):
                    st.caption("First 400 characters of extracted text:")
                    st.text(diag["text_sample"])

        with st.expander("Preview uploaded data"):
            if df.empty:
                st.warning("No data rows could be extracted from this file.")
            else:
                st.dataframe(df.head(20), use_container_width=True)

        if st.button("Run Batch Prediction"):
            try:
                if df.empty:
                    st.error("Nothing to predict — the file produced no readable rows.")
                else:
                    if all(c in df.columns for c in REQUIRED_COLS) and df.shape[0] == 1:
                        run_prediction(df.iloc[0:1])
                    else:
                        row, parse_note = build_features_from_table(df)
                        if row is not None:
                            st.info(parse_note)
                            run_prediction(row)
                        else:
                            st.error("Could not map this file to the required columns (Age, Sex, RestingBP, Cholesterol, MaxHR, Oldpeak, ChestPainType, RestingECG, ExerciseAngina, ST_Slope). Use the manual entry form below.")
            except Exception as e:
                st.error(f"Prediction error: {e}")
    except Exception as e:
        st.error(f"Error processing file: {e}")

st.markdown("---")
with st.expander("🛠️ Can't read your file? Enter values manually"):
    manual_entry_form()

if not HAS_OCR or not HAS_TESSERACT_BIN:
    with st.expander("📖 How to enable PDF (scanned) reading"):
        st.markdown(INSTALL_HELP)


st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p><strong>Disclaimer:</strong> This tool is for educational purposes only. Always consult healthcare professionals for medical advice.</p>
    <p>Built with ❤️ by vigrah | Powered by Streamlit & scikit-learn</p>
</div>
""", unsafe_allow_html=True)
