
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix
)

DATA_PATH = "data/processed/brfss2021_clean.csv"
MODEL_PATH = "models/logistic_regression.joblib"

df = pd.read_csv(DATA_PATH)

features = [
    "age_group",
    "sex",
    "bmi",
    "high_blood_pressure",
    "cholesterol_check",
    "smoking",
    "exercise",
    "general_health",
    "physical_health_days",
    "mental_health_days"
]

X = df[features]
y = df["diabetes"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = joblib.load(MODEL_PATH)

probabilities = model.predict_proba(X_test)[:, 1]

results = []

for threshold in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
    predictions = (probabilities >= threshold).astype(int)

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0)
    })

result_df = pd.DataFrame(results)

print("\nTHRESHOLD COMPARISON")
print(result_df.round(4).to_string(index=False))

result_df.to_csv(
    "reports/threshold_comparison.csv",
    index=False
)

print("\nSaved: reports/threshold_comparison.csv")
