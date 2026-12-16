"""Train and compare classifiers for the Student Performance Classification System."""
from pathlib import Path
import json, sys
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "student_exam_performance.csv"
MODEL_DIR = ROOT / "model"
FEATURES = [
    "previous_exam_score", "previous_gpa", "attendance_percentage",
    "assignment_completion_rate", "study_hours_per_day", "self_study_hours",
    "study_consistency", "study_method", "revision_frequency",
    "practice_tests_completed", "sleep_hours", "stress_level", "motivation_level"
]
TARGET = "performance_level"
# Corizo brief requires a Decision Tree or KNN classifier, so only these two can be deployed.
# Random Forest and Logistic Regression are still trained and reported for comparison.
DEPLOYABLE = {"Decision Tree", "K-Nearest Neighbors"}
NUMERIC = [
    "previous_exam_score", "previous_gpa", "attendance_percentage",
    "assignment_completion_rate", "study_hours_per_day", "self_study_hours",
    "practice_tests_completed", "sleep_hours", "stress_level"
]
CATEGORICAL = [c for c in FEATURES if c not in NUMERIC]

def main():
    if not DATA_PATH.exists():
        sys.exit("Dataset not found. Put the 100,000-row CSV at data/student_performance.csv")
    df = pd.read_csv(DATA_PATH)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        sys.exit("Required dataset columns are missing: " + ", ".join(missing))
    df = df[FEATURES + [TARGET]].copy()
    df[TARGET] = df[TARGET].astype("string").str.strip()
    df = df.dropna(subset=[TARGET])
    df = df[df[TARGET] != ""]
    df = df.drop_duplicates()
    if df[TARGET].nunique() < 2:
        sys.exit("The target performance_level must contain at least two classes.")
    counts = df[TARGET].value_counts()
    if counts.min() < 2:
        sys.exit("At least two examples per class are required for stratified train/test splitting.")

    # Keep user-facing category labels as strings; preprocessing encodes them inside the pipeline.
    X = df[FEATURES]
    y = df[TARGET].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    prep = ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL)
    ])
    candidates = {
        "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight="balanced", min_samples_leaf=3),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7, weights="distance"),
        "Random Forest": RandomForestClassifier(n_estimators=160, random_state=42, class_weight="balanced", n_jobs=-1, min_samples_leaf=2),
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced")
    }
    results = []
    fitted = {}
    for name, estimator in candidates.items():
        pipe = Pipeline([("preprocessor", prep), ("classifier", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        p, r, f, _ = precision_recall_fscore_support(y_test, pred, average="weighted", zero_division=0)
        acc = accuracy_score(y_test, pred)
        results.append({"model":name, "accuracy":round(float(acc),4),
                        "precision_weighted":round(float(p),4),
                        "recall_weighted":round(float(r),4), "f1_weighted":round(float(f),4)})
        fitted[name] = pipe
        print(f"{name}: accuracy={acc:.4f}, weighted F1={f:.4f}")

    # Select using weighted F1; this is more informative than accuracy alone if classes are imbalanced.
    # The deployed model is chosen only from the brief's allowed models (Decision Tree / KNN).
    best_overall = max(results, key=lambda x: (x["f1_weighted"], x["accuracy"]))
    best = max((r for r in results if r["model"] in DEPLOYABLE),
               key=lambda x: (x["f1_weighted"], x["accuracy"]))
    best_name = best["model"]
    best_pipe = fitted[best_name]
    predictions = best_pipe.predict(X_test)
    labels = list(best_pipe.named_steps["classifier"].classes_)
    cm = confusion_matrix(y_test, predictions, labels=labels)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best_pipe, MODEL_DIR / "best_model.joblib")
    options = {}
    for col in CATEGORICAL:
        vals = sorted(df[col].dropna().astype(str).unique().tolist())
        options[col] = vals
    metadata = {
        "best_model":best_name, "best_overall_model":best_overall["model"], "target":TARGET, "features":FEATURES,
        "class_labels":labels, "class_distribution":{str(k):int(v) for k,v in counts.items()},
        "dataset_rows_used":int(len(df)), "train_rows":int(len(X_train)), "test_rows":int(len(X_test)),
        "metrics":results, "confusion_matrix":cm.tolist(), "confusion_matrix_labels":labels,
        "classification_report":classification_report(y_test, predictions, output_dict=True, zero_division=0),
        "categorical_options":options, "selection_metric":"weighted F1-score", "deployable_models":sorted(DEPLOYABLE),
        "accuracy":best["accuracy"]
    }
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    pd.DataFrame(results).to_csv(MODEL_DIR / "model_comparison.csv", index=False)
    print("\nSelected for deployment (Decision Tree / KNN only):", best_name)
    print("Best of all four models:", best_overall["model"])
    print("Class distribution:", counts.to_dict())
    print("Saved model and metadata in model/")

if __name__ == "__main__":
    main()
