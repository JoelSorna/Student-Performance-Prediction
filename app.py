import os, json, sqlite3
from datetime import datetime
from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "best_model.joblib"
META_PATH = BASE_DIR / "model" / "model_metadata.json"
DB_PATH = Path(os.environ.get("DATABASE_PATH", BASE_DIR / "predictions.db"))

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-secret-before-public-deployment")

FEATURES = [
    "previous_exam_score", "previous_gpa", "attendance_percentage",
    "assignment_completion_rate", "study_hours_per_day", "self_study_hours",
    "study_consistency", "study_method", "revision_frequency",
    "practice_tests_completed", "sleep_hours", "stress_level", "motivation_level"
]
NUMERIC = {
    "previous_exam_score": (0, 100, "Previous exam score"),
    "previous_gpa": (0, 4, "Previous GPA"),
    "attendance_percentage": (0, 100, "Attendance percentage"),
    "assignment_completion_rate": (0, 100, "Assignment completion rate"),
    "study_hours_per_day": (0, 24, "Study hours per day"),
    "self_study_hours": (0, 24, "Self-study hours"),
    "practice_tests_completed": (0, 1000, "Practice tests completed"),
    "sleep_hours": (0, 24, "Sleep hours"),
    "stress_level": (1, 10, "Stress level (1–10)")
}
LABELS = {
    "previous_exam_score":"Previous exam score",
    "previous_gpa":"Previous GPA",
    "attendance_percentage":"Attendance percentage (%)",
    "assignment_completion_rate":"Assignment completion (%)",
    "study_hours_per_day":"Study hours per day",
    "self_study_hours":"Self-study hours per day",
    "study_consistency":"Study consistency",
    "study_method":"Study method",
    "revision_frequency":"Revision frequency",
    "practice_tests_completed":"Practice tests completed",
    "sleep_hours":"Sleep hours per day",
    "stress_level":"Stress level (1–10)",
    "motivation_level":"Motivation level"
}
DEFAULT_OPTIONS = {
    "study_consistency":["Low","Medium","High"],
    "study_method":["Notes","Flashcards","Practice","Videos","Textbooks"],
    "revision_frequency":["Never","Rarely","Sometimes","Frequently"],
    "motivation_level":["Low","Medium","High"]
}

def connect_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    with connect_db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            input_json TEXT NOT NULL,
            predicted_class TEXT NOT NULL,
            confidence REAL
        )""")

_cache = {"stamp": None, "model": None, "meta": None}

def load_artifacts():
    """Load the model and metadata once and reuse them; reload only if the files change."""
    if not MODEL_PATH.exists() or not META_PATH.exists():
        _cache.update(stamp=None, model=None, meta=None)
        return None, None
    stamp = (MODEL_PATH.stat().st_mtime, META_PATH.stat().st_mtime)
    if _cache["stamp"] != stamp:
        _cache.update(stamp=stamp, model=joblib.load(MODEL_PATH),
                      meta=json.loads(META_PATH.read_text(encoding="utf-8")))
    return _cache["model"], _cache["meta"]

def get_options(meta):
    options = dict(DEFAULT_OPTIONS)
    if meta:
        options.update(meta.get("categorical_options", {}))
    return options

@app.route("/", methods=["GET", "POST"])
def index():
    model, meta = load_artifacts()
    options = get_options(meta)
    form_values = {}
    if request.method == "POST":
        if model is None:
            flash("The model has not been trained yet. Follow the setup instructions in README.md.", "danger")
            return redirect(url_for("index"))
        values = {}
        form_values = request.form.to_dict()
        try:
            for key, (low, high, label) in NUMERIC.items():
                raw = request.form.get(key, "").strip()
                if raw == "":
                    raise ValueError(f"{label} is required.")
                try:
                    value = float(raw)
                except ValueError:
                    raise ValueError(f"{label} must be a number.")
                if not low <= value <= high:
                    raise ValueError(f"{label} must be between {low} and {high}.")
                if key == "practice_tests_completed" and not value.is_integer():
                    raise ValueError("Practice tests completed must be a whole number.")
                values[key] = int(value) if key == "practice_tests_completed" else value
            for key in ["study_consistency", "study_method", "revision_frequency", "motivation_level"]:
                value = request.form.get(key, "")
                if value not in options.get(key, []):
                    raise ValueError(f"Choose a valid value for {LABELS[key]}.")
                values[key] = value

            row = pd.DataFrame([{k: values[k] for k in FEATURES}], columns=FEATURES)
            prediction = str(model.predict(row)[0])
            confidence = None
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(row)[0]
                confidence = round(float(max(probs)) * 100, 1)

            with connect_db() as con:
                cur = con.execute(
                    "INSERT INTO predictions(created_at,input_json,predicted_class,confidence) VALUES(?,?,?,?)",
                    (datetime.now().isoformat(timespec="seconds"), json.dumps(values), prediction, confidence)
                )
                record_id = cur.lastrowid
            return render_template("result.html", prediction=prediction, confidence=confidence,
                                   values=values, labels=LABELS, record_id=record_id)
        except (ValueError, TypeError) as exc:
            flash(str(exc), "danger")
    return render_template("index.html", features=FEATURES, labels=LABELS, numeric=NUMERIC,
                           options=options, model_ready=model is not None, form_values=form_values,
                           model_name=(meta or {}).get("best_model", "Not trained"))

@app.route("/history")
def history():
    with connect_db() as con:
        rows = con.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 100").fetchall()
    return render_template("history.html", rows=rows)

@app.route("/history/<int:record_id>")
def history_detail(record_id):
    with connect_db() as con:
        row = con.execute("SELECT * FROM predictions WHERE id=?", (record_id,)).fetchone()
    if row is None:
        flash("Prediction record not found.", "warning")
        return redirect(url_for("history"))
    return render_template("history_detail.html", row=row, values=json.loads(row["input_json"]), labels=LABELS)

@app.route("/model")
def model_info():
    model, meta = load_artifacts()
    if meta is None:
        flash("The model has not been trained yet. Run train_model.py first.", "warning")
        return redirect(url_for("index"))
    return render_template("model.html", meta=meta)

@app.route("/health")
def health():
    model, meta = load_artifacts()
    return {"status":"ok", "model_ready":model is not None, "model":(meta or {}).get("best_model")}

@app.context_processor
def inject_globals():
    return {"model_is_ready": load_artifacts()[0] is not None}

with app.app_context():
    init_db()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
