# ❤️ Heart Disease Prediction

A Streamlit web app that predicts heart disease risk using a KNN machine learning model.

Enter details like age, sex, chest pain type, blood pressure, cholesterol, ECG results, and exercise indicators — the app returns a Low Risk or High Risk prediction instantly.

## Tech Stack
- **Python** + **Streamlit** (web UI)
- **scikit-learn** (KNN model)
- **joblib** (model persistence)

## Project Files
| File | Purpose |
|------|---------|
| `app.py` | Streamlit application |
| `KNN_heart.pkl` | Trained KNN model |
| `scaler.pkl` | Feature scaler |
| `columns.pkl` | Expected column order after encoding |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Live demo
https://heartdiseaseprediction-lcdtijokibqskyz5knhpax.streamlit.app/



---

Made by vigrah
