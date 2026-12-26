
"""
Diabetes Risk Prediction
Model Training Script

Models:
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (Linear SVM)
5. K-Nearest Neighbors

Academic research use only.
"""

from pathlib import Path
import warnings
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "diabetes.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Outcome"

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

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset hin argamne: {DATA_PATH}\n"
            "diabetes.csv faayila data folder keessa kaa'i."
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = FEATURES + [TARGET]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Columns armaan gadii dataset keessatti hin argamne: {missing}"
        )

    # Keep only required model columns
    df = df[required_columns].copy()

    # Convert values to numeric
    for col in required_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[TARGET])

    # Remove invalid target labels
    df = df[df[TARGET].isin([0, 1])]

    # In common Pima-style datasets, zero in these
    # measurements represents a missing value.
    zero_missing_columns = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI"
    ]

    for col in zero_missing_columns:
        df.loc[df[col] == 0, col] = np.nan

    if df.empty:
        raise ValueError("Dataset keessatti records sirrii hin jiru.")

    if df[TARGET].nunique() < 2:
        raise ValueError(
            "Target column Outcome keessatti class 0 fi 1 lamaan isaanii barbaachisu."
        )

    print("\nDataset loaded successfully.")
    print("Dataset shape:", df.shape)
    print("\nOutcome distribution:")
    print(df[TARGET].value_counts())

    return df


# --------------------------------------------------
# 3. DEFINE MODELS
# --------------------------------------------------

def get_models():

    models = {

        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1000,
                random_state=42
            ))
        ]),

        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DecisionTreeClassifier(
                max_depth=10,
                min_samples_split=10,
                random_state=42
            ))
        ]),

        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=100,
                max_depth=20,
                min_samples_split=5,
                n_jobs=-1,
                random_state=42
            ))
        ]),

        "SVM": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", CalibratedClassifierCV(
                estimator=LinearSVC(
                    max_iter=3000,
                    random_state=42
                ),
                cv=3
            ))
        ]),

        "KNN": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(
                n_neighbors=5,
                n_jobs=-1
            ))
        ])
    }

    return models


# --------------------------------------------------
# 4. EVALUATE MODEL
# --------------------------------------------------

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    results = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    }

    return results, predictions, probabilities


# --------------------------------------------------
# 5. TRAIN ONE MODEL
# --------------------------------------------------

def train_one_model(
    model_name,
    model,
    X_train,
    X_test,
    y_train,
    y_test
):

    print("\n" + "=" * 55)
    print("Training:", model_name)
    print("=" * 55)

    model.fit(X_train, y_train)

    results, predictions, probabilities = evaluate_model(
        model,
        X_test,
        y_test
    )

    # Save trained model
    safe_name = (
        model_name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    model_path = MODEL_DIR / f"{safe_name}.pkl"

    joblib.dump(model, model_path)

    print("\nPerformance:")
    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nModel saved:", model_path)

    return {
        "Model": model_name,
        **results,
        "Model_Path": str(model_path)
    }


# --------------------------------------------------
# 6. TRAIN ALL MODELS
# --------------------------------------------------

def train_all_models():

    print("\n")
    print("=" * 60)
    print("DIABETES RISK PREDICTION - MODEL TRAINING")
    print("=" * 60)

    df = load_dataset()

    X = df[FEATURES]
    y = df[TARGET].astype(int)

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    models = get_models()

    all_results = []

    for model_name, model in models.items():

        result = train_one_model(
            model_name,
            model,
            X_train,
            X_test,
            y_train,
            y_test
        )

        all_results.append(result)

    # Create comparison table
    results_df = pd.DataFrame(all_results)

    results_df = results_df.sort_values(
        by="F1 Score",
        ascending=False
    )

    results_path = REPORT_DIR / "model_comparison.csv"

    results_df.to_csv(
        results_path,
        index=False
    )

    # Save all trained models
    all_models = {
        name: model
        for name, model in models.items()
    }

    joblib.dump(
        all_models,
        MODEL_DIR / "all_models.pkl"
    )

    # Save test data for later evaluation
    test_data = X_test.copy()
    test_data[TARGET] = y_test.values

    test_data.to_csv(
        REPORT_DIR / "test_dataset.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(
        results_df[
            [
                "Model",
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "ROC-AUC"
            ]
        ].to_string(index=False)
    )

    print("\nComparison saved:", results_path)
    print("All models saved:", MODEL_DIR / "all_models.pkl")

    print("\nTraining completed successfully!")

    return results_df


# --------------------------------------------------
# 7. RUN SCRIPT
# --------------------------------------------------

if __name__ == "__main__":

    try:
        train_all_models()

    except Exception as error:
        print("\nERROR:", error)
