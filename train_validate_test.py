
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# -------------------------------------------------
# 1. CONFIGURATION
# -------------------------------------------------

DATA_PATH = "data/processed/brfss2021_clean.csv"

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

RANDOM_STATE = 42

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

categorical_features = [
    "age_group",
    "sex",
    "high_blood_pressure",
    "cholesterol_check",
    "smoking",
    "exercise",
    "general_health"
]

numeric_features = [
    "bmi",
    "physical_health_days",
    "mental_health_days"
]

# -------------------------------------------------
# 2. LOAD DATA
# -------------------------------------------------

print("\nLoading BRFSS dataset...")

df = pd.read_csv(DATA_PATH)

X = df[features].copy()
y = df["diabetes"].copy()

print("Dataset shape:", df.shape)
print("\nTarget distribution:")
print(y.value_counts())

# -------------------------------------------------
# 3. SPLIT DATA: 60 / 20 / 20
# -------------------------------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=RANDOM_STATE,
    stratify=y
)

X_validation, X_test, y_validation, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

print("\nDATA SPLIT")
print("Training:", len(X_train))
print("Validation:", len(X_validation))
print("Testing:", len(X_test))

# -------------------------------------------------
# 4. PREPROCESSING
# -------------------------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# -------------------------------------------------
# 5. MODELS
# -------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}

# -------------------------------------------------
# 6. TRAIN AND VALIDATE
# -------------------------------------------------

validation_results = []
trained_models = {}

for name, classifier in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    val_probabilities = pipeline.predict_proba(
        X_validation
    )[:, 1]

    # Select threshold using validation F1
    best_threshold = 0.50
    best_f1 = -1

    for threshold in np.arange(0.20, 0.81, 0.01):

        val_predictions = (
            val_probabilities >= threshold
        ).astype(int)

        current_f1 = f1_score(
            y_validation,
            val_predictions,
            zero_division=0
        )

        if current_f1 > best_f1:
            best_f1 = current_f1
            best_threshold = float(threshold)

    trained_models[name] = pipeline

    validation_results.append({
        "Model": name,
        "Best_Threshold": best_threshold,
        "Validation_F1": best_f1,
        "Validation_Precision": precision_score(
            y_validation,
            (val_probabilities >= best_threshold).astype(int),
            zero_division=0
        ),
        "Validation_Recall": recall_score(
            y_validation,
            (val_probabilities >= best_threshold).astype(int),
            zero_division=0
        )
    })

    print("Best validation threshold:", best_threshold)
    print("Validation F1:", round(best_f1, 4))

# -------------------------------------------------
# 7. SELECT MODEL USING VALIDATION F1
# -------------------------------------------------

validation_df = pd.DataFrame(validation_results)

validation_df.to_csv(
    "reports/validation_results.csv",
    index=False
)

best_row = validation_df.loc[
    validation_df["Validation_F1"].idxmax()
]

best_model_name = best_row["Model"]
best_threshold = float(best_row["Best_Threshold"])

best_model = trained_models[best_model_name]

print("\nSELECTED MODEL:", best_model_name)
print("SELECTED THRESHOLD:", best_threshold)

# -------------------------------------------------
# 8. FINAL TEST EVALUATION
# -------------------------------------------------

test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

accuracy = accuracy_score(y_test, test_predictions)
precision = precision_score(
    y_test, test_predictions, zero_division=0
)
recall = recall_score(
    y_test, test_predictions, zero_division=0
)
f1 = f1_score(
    y_test, test_predictions, zero_division=0
)
roc_auc = roc_auc_score(y_test, test_probabilities)
pr_auc = average_precision_score(y_test, test_probabilities)

print("\nFINAL TEST RESULTS")
print("Model:", best_model_name)
print("Threshold:", best_threshold)
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-score:", round(f1, 4))
print("ROC-AUC:", round(roc_auc, 4))
print("PR-AUC:", round(pr_auc, 4))

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    test_predictions,
    zero_division=0
))

cm = confusion_matrix(y_test, test_predictions)

print("\nCONFUSION MATRIX")
print(cm)

# -------------------------------------------------
# 9. SAVE RESULTS AND MODEL
# -------------------------------------------------

results = pd.DataFrame([{
    "Selected_Model": best_model_name,
    "Threshold": best_threshold,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "ROC_AUC": roc_auc,
    "PR_AUC": pr_auc
}])

results.to_csv(
    "reports/final_test_results.csv",
    index=False
)

pd.DataFrame(
    cm,
    index=["Actual_0", "Actual_1"],
    columns=["Predicted_0", "Predicted_1"]
).to_csv("reports/final_confusion_matrix.csv")

joblib.dump(
    best_model,
    "models/final_brfss_model.joblib"
)

joblib.dump(
    best_threshold,
    "models/final_threshold.joblib"
)

print("\nSaved successfully:")
print("models/final_brfss_model.joblib")
print("models/final_threshold.joblib")
print("reports/validation_results.csv")
print("reports/final_test_results.csv")
print("reports/final_confusion_matrix.csv")
