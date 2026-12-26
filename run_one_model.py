
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "diabetes.csv"

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# =====================================================
# 2. SELECT ONE ALGORITHM
# =====================================================

# Change this name to run another algorithm.

MODEL_NAME = input(
    "Model (Logistic Regression / Decision Tree / Random Forest / SVM / KNN):"
).strip()

# Available:
# Logistic Regression
# Decision Tree
# Random Forest
# SVM
# KNN

# =====================================================
# 3. FEATURES
# =====================================================

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

MISSING_ZERO_COLUMNS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

# =====================================================
# 4. LOAD DATASET
# =====================================================

print("\n===================================")
print(" DIABETES MACHINE LEARNING PROJECT")
print("===================================")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

data = pd.read_csv(DATA_PATH)

required_columns = FEATURES + ["Outcome"]

missing = [
    col for col in required_columns
    if col not in data.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )

data = data[required_columns].copy()

for col in required_columns:
    data[col] = pd.to_numeric(
        data[col], errors="coerce"
    )

data = data.replace(
    [np.inf, -np.inf], np.nan
)

data = data.dropna(subset=["Outcome"])

data = data[
    data["Outcome"].isin([0, 1])
]

for col in MISSING_ZERO_COLUMNS:
    data.loc[data[col] == 0, col] = np.nan

if data["Outcome"].nunique() != 2:
    raise ValueError(
        "Dataset must contain Outcome 0 and 1."
    )

print("Dataset loaded successfully!")
print("Total rows:", len(data))

# =====================================================
# 5. SPLIT DATASET
# =====================================================

X = data[FEATURES]
y = data["Outcome"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# =====================================================
# 6. BUILD ALGORITHMS
# =====================================================

models = {

    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42,
            min_samples_leaf=2
        ))
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            min_samples_leaf=2
        ))
    ]),

    "SVM": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "KNN": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(
            n_neighbors=5
        ))
    ])

}

# =====================================================
# 7. SELECT MODEL
# =====================================================

if MODEL_NAME not in models:
    raise ValueError(
        f"Unknown model: {MODEL_NAME}"
    )

model = models[MODEL_NAME]

print("\nSelected Algorithm:", MODEL_NAME)

# =====================================================
# 8. TRAIN MODEL
# =====================================================

print("\nTraining model...")

model.fit(X_train, y_train)

print("Training completed successfully!")

# =====================================================
# 9. PREDICTION
# =====================================================

y_pred = model.predict(X_test)

y_probability = model.predict_proba(
    X_test
)[:, 1]

# =====================================================
# 10. EVALUATION
# =====================================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

auc = roc_auc_score(
    y_test, y_probability
)

print("\n===================================")
print(" INDIVIDUAL MODEL RESULTS")
print("===================================")

print("Algorithm:", MODEL_NAME)

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1 Score:  {f1 * 100:.2f}%")
print(f"ROC-AUC:   {auc:.4f}")

# =====================================================
# 11. CONFUSION MATRIX
# =====================================================

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )
)

# =====================================================
# 12. CLASSIFICATION REPORT
# =====================================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# =====================================================
# 13. SAVE MODEL
# =====================================================

file_name = (
    MODEL_NAME.lower()
    .replace(" ", "_")
    + "_model.pkl"
)

save_path = MODEL_DIR / file_name

joblib.dump(model, save_path)

print("\nModel saved successfully!")
print("Saved location:", save_path)

# =====================================================
# 14. SAVE RESULTS
# =====================================================

result = pd.DataFrame([{
    "Algorithm": MODEL_NAME,
    "Accuracy (%)": accuracy * 100,
    "Precision (%)": precision * 100,
    "Recall (%)": recall * 100,
    "F1 Score (%)": f1 * 100,
    "ROC-AUC": auc
}])

result_path = MODEL_DIR / (
    MODEL_NAME.lower().replace(" ", "_")
    + "_results.csv"
)

result.to_csv(result_path, index=False)

print("Results saved:", result_path)

print("\n===================================")
print(" MODEL EXECUTION COMPLETED")
print("===================================")
