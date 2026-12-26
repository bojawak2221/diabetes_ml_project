
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

file = Path(
    "data/processed/"
    "ethiopia_diabetes_synthetic_2023_2025_750k.csv"
)

df = pd.read_csv(file)

print("=" * 60)
print("ETHIOPIA DIABETES ML MODEL TRAINING")
print("=" * 60)

print("Dataset shape:", df.shape)

# Check required columns
required_columns = ["diabetes", "data_type"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

# Synthetic dataset verification
if not (df["data_type"] == "Synthetic").all():
    raise ValueError("Dataset contains unexpected data types.")

# ==========================================
# 2. FEATURES AND TARGET
# ==========================================

X = df.drop(columns=["diabetes", "data_type"])
y = df["diabetes"].astype(int)

print("\nTarget distribution:")
print(y.value_counts())

# ==========================================
# 3. COLUMN TYPES
# ==========================================

categorical = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

numerical = X.select_dtypes(
    include=["number"]
).columns.tolist()

print("\nCategorical columns:", categorical)
print("Numerical columns:", numerical)

# ==========================================
# 4. PREPROCESSING
# ==========================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numerical),
    ("cat", categorical_pipeline, categorical)
])

# ==========================================
# 5. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# ==========================================
# 6. DEFINE MODELS
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        max_depth=15,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=12,
        class_weight="balanced",
        random_state=42
    )
}

# ==========================================
# 7. MODEL TRAINING AND EVALUATION
# ==========================================

results = []

output_dir = Path("reports/model_results")
output_dir.mkdir(parents=True, exist_ok=True)

for name, model in models.items():

    print("\n" + "=" * 60)
    print("Training:", name)
    print("=" * 60)

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Predictions
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    auc = roc_auc_score(y_test, probabilities)

    # Store results
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": auc
    })

    # Print metrics
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(y_test, predictions)

    print("Confusion Matrix:")
    print(cm)

    cm_df = pd.DataFrame(
        cm,
        index=["Actual_0", "Actual_1"],
        columns=["Predicted_0", "Predicted_1"]
    )

    cm_df.to_csv(
        output_dir /
        f"{name.replace(' ', '_')}_confusion_matrix.csv"
    )

    # Save trained pipeline
    model_filename = name.replace(" ", "_") + ".joblib"

    joblib.dump(
        pipeline,
        output_dir / model_filename
    )

    print("Saved model:", model_filename)

# ==========================================
# 8. MODEL COMPARISON
# ==========================================

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="F1",
    ascending=False
)

comparison.to_csv(
    output_dir / "model_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(comparison.to_string(index=False))

# ==========================================
# 9. SAVE BEST MODEL
# ==========================================

best_model_name = comparison.iloc[0]["Model"]

best_model = joblib.load(
    output_dir /
    (best_model_name.replace(" ", "_") + ".joblib")
)

joblib.dump(
    best_model,
    output_dir / "best_ethiopia_diabetes_model.joblib"
)

print("\nBest model:", best_model_name)

# ==========================================
# 10. COMPLETION
# ==========================================

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY")

print("Results directory:", output_dir)
print("Comparison file:", output_dir / "model_comparison.csv")
print("Best model saved successfully.")
