# Student Performance Prediction System (Corizo Minor Project)

A Flask-based web application that uses a multiclass machine-learning classifier to estimate a student's `performance_level` as **Low, Medium, or High** (the exact labels are read from the dataset). Users submit student details through a Bootstrap form. The app validates inputs, displays a prediction and model probability when supported, and saves each prediction in SQLite for later viewing.

## Corizo brief coverage

| Corizo minor-project requirement | Implementation |
|---|---|
| Home page and student details form using HTML, CSS, Bootstrap | `templates/index.html`, `static/style.css`, Bootstrap 5 |
| Results page using Jinja2 | `templates/result.html` |
| Inputs: study hours, attendance, previous marks, assignments | Included, plus nine selected features |
| Validate acceptable input ranges | Flask server-side validation in `app.py` |
| Load and inspect dataset with Pandas | `train_model.py` |
| Handle missing/inconsistent values | Median imputation for numeric columns; most-frequent imputation for categories; blank target rows removed |
| Train/test split | Stratified 80/20 split |
| Decision Tree or KNN classifier | Both are trained and compared; Random Forest and Logistic Regression are additional comparisons |
| Accuracy and confusion matrix | Calculated and stored in `model/model_metadata.json` |
| Save model with Joblib | `model/best_model.joblib` |
| Flask routes load model and predict | `/` route in `app.py` |
| Prediction history using SQLite or MongoDB | SQLite database `predictions.db`; history list and detail pages |

## Selected model inputs (13)

1. `previous_exam_score`
2. `previous_gpa`
3. `attendance_percentage`
4. `assignment_completion_rate`
5. `study_hours_per_day`
6. `self_study_hours`
7. `study_consistency`
8. `study_method`
9. `revision_frequency`
10. `practice_tests_completed`
11. `sleep_hours`
12. `stress_level`
13. `motivation_level`

Target: `performance_level`.

The following columns are deliberately not used as inputs: `student_id`, `exam_score`, `performance_grade`, `pass_status`, `questions_attempted`, and `questions_correct`. The score/grade/pass/level columns describe the exam outcome; using outcome-derived fields as predictors could leak the answer. `performance_level` is the label being learned.

## Dataset setup

The ZIP does **not** contain the 24 MB dataset because it was not attached to this chat. Download your dataset from the source you selected and place it here:

`data/student_performance.csv`

Required columns (exact spelling):
`previous_exam_score, previous_gpa, attendance_percentage, assignment_completion_rate, study_hours_per_day, self_study_hours, study_consistency, study_method, revision_frequency, practice_tests_completed, sleep_hours, stress_level, motivation_level, performance_level`

The CSV may contain the other original columns too; training selects only the 13 inputs and target. The category dropdown options are automatically read from the CSV, so the user sees words rather than encoded integers.

## Run on Windows (PowerShell)

Open PowerShell in this project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy the dataset to `data\student_performance.csv`, then train:

```powershell
python train_model.py
```

Training compares Decision Tree, K-Nearest Neighbors, Random Forest, and Logistic Regression. Random Forest and Logistic Regression are for comparison only; the deployed model is whichever of Decision Tree / KNN has the highest weighted F1-score (accuracy is the tie-breaker), as required by the Corizo brief. It writes:
- `model/best_model.joblib`
- `model/model_metadata.json`
- `model/model_comparison.csv`

Start the site:

```powershell
python app.py
```

Open `http://127.0.0.1:5000`.

## Public deployment (Render)

1. Create a GitHub repository and upload this project.
2. Put `student_performance.csv` in `data/` and commit it. GitHub accepts files up to 100 MB; if your CSV is larger, use Git LFS or download it during deployment from a reliable direct source. Do not commit private data.
3. Ensure the generated `model/` files are included in the repository **or** use the Render build command below to train on deployment. Recommended for this project: build-time training.
4. In Render, create **New → Web Service** and connect the GitHub repository.
5. Use:
   - Runtime: Python
   - Build command: `pip install -r requirements.txt && python train_model.py`
   - Start command: `gunicorn app:app --workers 2 --threads 4 --timeout 120`
6. Add environment variable `SECRET_KEY` with a long random value.
7. Deploy. Open the public `onrender.com` URL when the deployment finishes.

### Prediction-history persistence on Render

The default SQLite database is stored in the app directory. Many hosting services use an ephemeral filesystem, so history may reset after redeployment/restart. For persistent history on Render, attach a persistent disk and set `DATABASE_PATH` to a path on that disk (for example `/var/data/predictions.db`). Alternatively, replace SQLite with MongoDB Atlas if your deployment brief requires a managed database. Never publish database credentials in GitHub.

### Important deployment note

The free hosting tier and its availability/limits can change. A free instance may sleep when idle and take time to wake. Model training on deployment can take several minutes. If the build times out or exceeds memory, train locally and commit the generated `model/` artifacts (remove their ignore rules) before deploying.

## Pages and routes

- `/` — prediction form and result
- `/history` — latest 100 saved predictions
- `/history/<id>` — individual saved prediction
- `/model` — model comparison table, accuracy and confusion matrix
- `/health` — deployment/model status JSON

## Evaluation

The training script records accuracy, weighted precision, weighted recall, weighted F1, class distribution, and confusion matrix. Weighted metrics account for class frequencies. The selected model is based on weighted F1, not a hard-coded assumption that one algorithm is best.

## Technology stack

- Python — application and training language
- Pandas — CSV loading and data preparation
- NumPy — numerical data support
- Scikit-learn — preprocessing, train/test split, classifiers and evaluation
- Joblib — model serialization
- Flask — web server and prediction routes
- HTML, CSS, Bootstrap 5 — interface
- Jinja2 — dynamic page rendering
- SQLite — prediction-history storage
- Gunicorn — production WSGI server
- Render — suggested public hosting platform

## Project limitations

This is an educational practice project. A predicted category is an estimate based on patterns in the supplied dataset, not a guaranteed academic outcome. Model confidence is a probability estimate, not a guarantee. Use only appropriately permissioned data.

## Troubleshooting

- `Dataset not found`: verify the file is exactly `data/student_performance.csv`.
- `Required dataset columns are missing`: check the exact column spellings in the dataset.
- Only one target class: the dataset needs at least two `performance_level` categories.
- Category dropdown appears too long: the model metadata derives all unique category values; clean inconsistent spellings in the source CSV if needed.
- Model not trained: run `python train_model.py` before launching Flask.
