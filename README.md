# 🫀 HeartGuard AI — Heart Disease Risk Predictor

> **Know your risk in seconds.** Upload a patient report or enter a few vitals, and HeartGuard AI estimates heart disease risk with a KNN model — no spreadsheets, no manual column mapping.

**One-liner:** Upload a CSV or PDF (or type values by hand) → get an instant High/Low risk prediction with probability, built with Streamlit + scikit-learn.

## 🔗 Try it live

_Add your Streamlit Cloud URL here once deployed, e.g._
`https://heartguard-ai.streamlit.app`

## ✨ What makes HeartGuard AI different

- **Automatic feature extraction** — point it at a real patient report and it pulls Age, Sex, Blood Pressure, Cholesterol, Heart Rate, HbA1c, etc. You don't fill in 11 columns by hand.
- **Format-agnostic input** — works with long-format reports (`Category / Parameter / Value`), wide-format tables (`Age, Sex, ...`), and plain-text lab sheets.
- **Scanned PDF support (OCR)** — if the PDF is image-only, it runs Tesseract OCR automatically and still tries to match fields.
- **Diagnostics you can actually read** — an expander shows pages, text chars, tables found, OCR status, and a text preview, so "why didn't it work?" is answered, not guessed.
- **Manual fallback** — a form for when a file simply won't parse.
- **Exportable results** — download the extracted features as CSV for your records.

## 🚀 Quick start

### Local

```bash
pip install -r requirements.txt
streamlit run app.py
```

Windows scanned-PDF setup (optional):
- Install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki)
- Install [Poppler](https://github.com/oschwartz10612/poppler-windows/releases) and add its `bin` folder to PATH

### Deploy on Streamlit Cloud (zero installs)

1. Push all files below to a GitHub repo.
2. Open [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Repo = your repo, branch = `main`, main file = `app.py`.
4. Click **Deploy**.

Streamlit Cloud installs `requirements.txt` (Python) and `packages.txt` (Tesseract + Poppler) automatically.

## 🧠 How the prediction works

1. **Extract** — pull the 10 clinical features from your input (manual UI, CSV, or PDF).
2. **Encode** — one-hot encode the categorical fields, keep numerics numeric.
3. **Scale** — apply the pre-fitted `StandardScaler`.
4. **Predict** — KNN classifier returns a class + probability.
5. **Present** — risk verdict, confidence gauge, feature chart, and a downloadable CSV.

### Features used

| Group | Fields |
|-------|--------|
| Demographics | Age, Sex |
| Vitals | Resting Blood Pressure, Max Heart Rate |
| Labs | Cholesterol, Fasting Blood Sugar (>120 mg/dL) |
| ECG / stress test | Oldpeak (ST depression), ST Slope |
| Clinical flags | Chest Pain Type, Resting ECG, Exercise Angina |

### Models & files

- `KNN_heart.pkl` — trained K-Nearest Neighbors classifier (scikit-learn)
- `scaler.pkl` — feature scaler (fitted on training data)
- `columns.pkl` — exact model column order

If your `.pkl` filenames differ, update the three `joblib.load(...)` calls in `app.py`.

## 📂 Repository structure

```
.
├── app.py              # Streamlit app (main entry)
├── requirements.txt    # Python dependencies
├── packages.txt        # OS deps for Streamlit Cloud (Tesseract, Poppler)
├── README.md
├── KNN_heart.pkl       # Model
├── scaler.pkl          # Scaler
└── columns.pkl         # Model column order
```

## 📖 Usage

**Manual:** adjust sliders/selects → click **Predict Heart Disease Risk**.

**CSV/PDF:** upload → the app shows what it parsed → click **Run Batch Prediction**.
- Long-format report: look for `Parameter`/`Value` columns.
- Wide-format: it maps common aliases (`age`, `gender`, `bp`, `chol`, `maxhr`, `cp`, `exang`, `st_slope`, ...).

If parsing fails, open **Can't read your file? Enter values manually** and predict from the form.

## 🔧 Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| PDF shows 0 rows × 0 columns | Scanned PDF with no text layer — needs OCR. Install Tesseract + Poppler locally, or ensure `packages.txt` is at repo root on Streamlit Cloud. |
| "OCR unavailable" warning | Tesseract binary not found. Locally: install Tesseract and restart the terminal. On Streamlit Cloud: check `packages.txt` exists and redeploy. |
| "Missing required columns" | File parsed but couldn't map to the 10 features. Use the manual form, or rename columns to match (Age, Sex, RestingBP, Cholesterol, MaxHR, Oldpeak, FastingBS, ChestPainType, RestingECG, ExerciseAngina, ST_Slope). |
| Model load error | `KNN_heart.pkl`, `scaler.pkl`, `columns.pkl` not in the app folder, or renamed. Fix paths in `app.py`. |

## ⚠️ Disclaimer

For **educational purposes only**. This is not a medical device and must not be used for diagnosis or treatment decisions. Always consult a qualified healthcare professional.

## 🙌 Credits

Built with ❤️ using Streamlit & scikit-learn. Model: K-Nearest Neighbors (KNN).

---

## 🏷️ Hashtags

`#HeartGuardAI #HeartDisease #CardioHealth #MachineLearning #HealthTech #HealthTechStartup #MedicalAI #ClinicalAI #PredictiveAnalytics #KNN #ScikitLearn #Streamlit #Python #DataScience #HealthcareAI #PreventiveMedicine #EarlyDetection #AIForHealth #OpenSourceAI #MedicalTech #HealthAnalytics #MachineLearningForHealth #Cardiovascular #RemotePatientMonitoring #TechForGood`
