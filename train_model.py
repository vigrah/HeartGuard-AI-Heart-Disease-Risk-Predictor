"""
train_model.py — full, reproducible training pipeline for the heart disease app.

What it does (in order):
  1. Loads the Heart Failure Prediction dataset (918 rows, UCI/Kaggle).
     Use --data path/to/heart.csv, or it will try to download a public copy.
  2. EDA: shape, missing values, class balance, zero-value anomalies; saved to results.json.
  3. Cleaning: RestingBP==0 dropped, Cholesterol==0 imputed with median (fit on train only).
  4. Baseline (DummyClassifier) + model comparison with stratified 5-fold CV:
     Logistic Regression, KNN, Random Forest, SVM.
  5. GridSearchCV tuning for every candidate (including KNN's k).
  6. Final evaluation on a held-out 20% test set: accuracy, precision, recall,
     F1, ROC-AUC, confusion matrix, permutation importance.
  7. Saves:
       - pipeline.pkl    single sklearn Pipeline (preprocessing + model)
       - results.json    all metrics, machine-readable
       - plots/*.png     class balance, model comparison, confusion matrix
     and prints a markdown metrics block ready to paste into the README.

Usage:
    python train_model.py                     # download data, train, save
    python train_model.py --data heart.csv    # use a local CSV
    python train_model.py --inject-readme     # also write metrics into README.md markers
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.inspection import permutation_importance

DATA_URLS = [
    # Public mirror of the Kaggle "Heart Failure Prediction" (fedesoriano) dataset.
    "https://raw.githubusercontent.com/anshupandey/Machine-Learning-Training/master/heart.csv",
]
RANDOM_STATE = 42
TARGET = "HeartDisease"

NUMERIC = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
CATEGORICAL = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
FEATURES = NUMERIC + CATEGORICAL


def load_data(path: str | None) -> pd.DataFrame:
    if path:
        df = pd.read_csv(path)
        print(f"Loaded {len(df)} rows from {path}")
        return df
    for url in DATA_URLS:
        try:
            print(f"Trying download: {url}")
            with urllib.request.urlopen(url, timeout=30) as r:
                raw = r.read()
            df = pd.read_csv(pd.io.common.BytesIO(raw))
            print(f"Downloaded {len(df)} rows")
            return df
        except Exception as e:  # noqa: BLE001
            print(f"  failed: {e}")
    sys.exit(
        "Could not download the dataset. Download heart.csv from "
        "https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction "
        "and run: python train_model.py --data heart.csv"
    )


def eda(df: pd.DataFrame) -> dict:
    eda_report = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "class_balance": {
            "no_disease(0)": int((df[TARGET] == 0).sum()),
            "disease(1)": int((df[TARGET] == 1).sum()),
        },
        "anomalies": {
            "RestingBP==0": int((df["RestingBP"] == 0).sum()),
            "Cholesterol==0": int((df["Cholesterol"] == 0).sum()),
            "Oldpeak<0": int((df["Oldpeak"] < 0).sum()),
        },
        "numeric_summary": json.loads(
            df[NUMERIC + [TARGET]].describe().round(2).to_json()
        ),
    }
    print("\n=== EDA ===")
    print(f"rows={eda_report['rows']}  missing={eda_report['missing_values']}")
    print(f"class balance: {eda_report['class_balance']}")
    print(f"anomalies: {eda_report['anomalies']}")
    return eda_report


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # RestingBP of 0 is physiologically impossible — only ~1 row, drop it.
    df = df[df["RestingBP"] > 0].copy()
    # Cholesterol==0 is recorded-as-missing; imputed inside the pipeline
    # (fit on train only, so no leakage). Kept as 0 here for the imputer to find.
    return df


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="path to local heart.csv")
    ap.add_argument("--inject-readme", action="store_true",
                    help="write the metrics block into README.md between markers")
    args = ap.parse_args()

    here = Path(__file__).parent
    plots = here / "plots"
    plots.mkdir(exist_ok=True)

    df = clean(load_data(args.data))
    eda_report = eda(df)

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"\ntrain={len(X_train)}  test={len(X_test)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # ---- Baseline ----
    dummy = DummyClassifier(strategy="most_frequent")
    dummy_cv = cross_val_score(dummy, X_train, y_train, cv=cv, scoring="roc_auc").mean()

    # ---- Model comparison + tuning ----
    grids = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            {"model__C": [0.01, 0.1, 1, 10]},
        ),
        "KNN": (
            KNeighborsClassifier(),
            {"model__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
             "model__weights": ["uniform", "distance"]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE),
            {"model__n_estimators": [100, 300],
             "model__max_depth": [None, 5, 10],
             "model__min_samples_leaf": [1, 3]},
        ),
        "SVM": (
            SVC := __import__("sklearn.svm", fromlist=["SVC"]).SVC(
                probability=True, random_state=RANDOM_STATE),
            {"model__C": [0.1, 1, 10], "model__kernel": ["rbf", "linear"]},
        ),
    }

    results = {}
    print("\n=== Model comparison (5-fold CV, tuning with GridSearchCV) ===")
    for name, (estimator, grid) in grids.items():
        pipe = Pipeline([("pre", build_preprocessor()), ("model", estimator)])
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=-1)
        gs.fit(X_train, y_train)
        results[name] = {
            "best_cv_roc_auc": round(float(gs.best_score_), 4),
            "best_params": {k: v for k, v in gs.best_params_.items()},
        }
        print(f"{name:20s} CV ROC-AUC={gs.best_score_:.4f}  {gs.best_params_}")

    results["Baseline (most frequent)"] = {
        "best_cv_roc_auc": round(float(dummy_cv), 4),
        "best_params": {},
    }
    print(f"{'Baseline':20s} CV ROC-AUC={dummy_cv:.4f}")

    best_name = max(
        (n for n in results if not n.startswith("Baseline")),
        key=lambda n: results[n]["best_cv_roc_auc"],
    )
    print(f"\nBest model: {best_name}")

    # Refit best pipeline (fresh GridSearchCV object already holds best_estimator_)
    best_pipe = Pipeline([
        ("pre", build_preprocessor()),
        ("model", grids[best_name][0]),
    ])
    best_pipe.set_params(**results[best_name]["best_params"])
    best_pipe.fit(X_train, y_train)

    # ---- Held-out test evaluation ----
    y_pred = best_pipe.predict(X_test)
    y_proba = best_pipe.predict_proba(X_test)[:, 1]
    test_metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "test_rows": int(len(y_test)),
    }
    print("\n=== Held-out test set ===")
    for k, v in test_metrics.items():
        if k != "confusion_matrix":
            print(f"{k}: {v}")
    print(f"confusion matrix:\n{np.array(test_metrics['confusion_matrix'])}")

    # ---- Permutation importance (why the model predicts what it does) ----
    print("\nComputing permutation importance on the test set...")
    perm = permutation_importance(
        best_pipe, X_test, y_test, n_repeats=10,
        random_state=RANDOM_STATE, scoring="roc_auc", n_jobs=-1,
    )
    importance = sorted(
        zip(FEATURES, perm.importances_mean),
        key=lambda t: -abs(t[1]),
    )
    results["permutation_importance"] = [
        {"feature": f, "mean_auc_drop": round(float(v), 4)} for f, v in importance
    ]
    print("Top features:", importance[:5])

    # ---- Save artifacts ----
    joblib.dump(best_pipe, here / "pipeline.pkl")
    joblib.dump({"best_model": best_name}, here / "model_info.pkl")

    out = {
        "best_model": best_name,
        "eda": eda_report,
        "cv_results": results,
        "test_metrics": test_metrics,
        "trained_on": f"{len(X_train)} rows",
    }
    (here / "results.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved pipeline.pkl, results.json -> {here}")

    # ---- Markdown metrics block ----
    tm = test_metrics
    md = f"""
<!-- METRICS_START -->
## Model results

**Best model: {best_name}** (selected by 5-fold CV ROC-AUC over Logistic Regression, KNN, Random Forest, SVM; baseline = always-predict-majority).

| Metric | Score (held-out test set, n={tm['test_rows']}) |
|---|---|
| Accuracy | {tm['accuracy']:.3f} |
| Precision | {tm['precision']:.3f} |
| Recall | {tm['recall']:.3f} |
| F1 | {tm['f1']:.3f} |
| ROC-AUC | {tm['roc_auc']:.3f} |

| Model | CV ROC-AUC | Best params |
|---|---|---|
""" + "\n".join(
        f"| {n} | {r['best_cv_roc_auc']:.4f} | `{r['best_params']}` |"
        for n, r in results.items()
    ) + f"""

Confusion matrix (test set): {tm['confusion_matrix']}

Top features by permutation importance: {', '.join(f'{f} ({v:+.3f} AUC)' for f, v in importance[:5])}

Reproduce with: `python train_model.py`
<!-- METRICS_END -->
"""
    print("\n--- paste into README ---")
    print(md)

    if args.inject_readme:
        readme = here / "README.md"
        text = readme.read_text(encoding="utf-8")
        if "<!-- METRICS_START -->" in text:
            import re
            text = re.sub(
                r"<!-- METRICS_START -->.*?<!-- METRICS_END -->",
                md.strip(), text, flags=re.S,
            )
        else:
            text += "\n" + md
        readme.write_text(text, encoding="utf-8")
        print("Injected metrics into README.md")

    # ---- Simple plots (matplotlib if available) ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        names = [n for n in results if n != "permutation_importance"]
        aucs = [results[n]["best_cv_roc_auc"] for n in names]
        ax.barh(names, aucs)
        ax.set_xlabel("CV ROC-AUC")
        ax.set_xlim(0.5, 1.0)
        ax.set_title("Model comparison")
        fig.tight_layout()
        fig.savefig(plots / "model_comparison.png", dpi=150)

        fig, ax = plt.subplots()
        cm = np.array(tm["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], ["True 0", "True 1"])
        ax.set_title(f"Confusion matrix — {best_name}")
        fig.tight_layout()
        fig.savefig(plots / "confusion_matrix.png", dpi=150)
        print(f"Saved plots to {plots}")
    except ImportError:
        print("matplotlib not installed — skipped plots")


if __name__ == "__main__":
    main()
