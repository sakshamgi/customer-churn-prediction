from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
from sklearn.model_selection import train_test_split

from src.pipeline import build_pipeline, get_models

DATA_PATH = Path("data/customer_churn.csv")
MODEL_PATH = Path("models/churn_model.pkl")

if not DATA_PATH.exists():
    raise FileNotFoundError("Run python generate_data.py first.")

df = pd.read_csv(DATA_PATH)
X = df.drop(columns=["churn"])
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

best_name = None
best_model = None
best_auc = -1

for name, model in get_models().items():
    pipeline = build_pipeline(model)
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probs)
    print(f"\n{name}")
    print("Accuracy:", round(accuracy_score(y_test, preds), 3))
    print("F1-score:", round(f1_score(y_test, preds), 3))
    print("ROC-AUC:", round(auc, 3))
    print(classification_report(y_test, preds))
    if auc > best_auc:
        best_auc = auc
        best_name = name
        best_model = pipeline

MODEL_PATH.parent.mkdir(exist_ok=True)
joblib.dump(best_model, MODEL_PATH)
print(f"\nSaved best model: {best_name} -> {MODEL_PATH}")
