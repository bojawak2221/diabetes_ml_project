
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import shap

from pathlib import Path
from io import BytesIO
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    roc_auc_score
)

from sklearn.inspection import permutation_importance

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


# =========================================================
# 1. PAGE CONFIGURATION AND PROJECT PATHS
# =========================================================

st.set_page_config(
    page_title="Predicting Diabetes Risk Using Machine Learning",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "ethiopian_diabetes.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Outcome"
REGION_COLUMN = "Region"

NUMERIC_FEATURES = [
    "Age",
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction"
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Year_EC"
]

# Region is used for filtering, not as a model input.
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# 8 numeric + Gender + Region + Year_EC = 11 dataset predictors.
TOTAL_DATASET_FEATURES = 11

MODEL_NAMES = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "Support Vector Machine (SVM)",
    "K-Nearest Neighbors (KNN)",
    "Artificial Neural Network (ANN)"
]

MISSING_ZERO_COLUMNS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]


# =========================================================
# 2. CUSTOM STYLE
# =========================================================

st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}

.main-title {
    color: #12345a;
    font-size: 34px;
    font-weight: 800;
}

.subtitle {
    color: #64748b;
    font-size: 16px;
}

[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #e2e8f0;
    padding: 18px;
    border-radius: 12px;
}

section[data-testid="stSidebar"] {
    background-color: #eaf1f8;
}

div.stButton > button {
    border-radius: 9px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD ETHIOPIAN DATASET
# =========================================================

@st.cache_data
def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. "
            "Create ethiopian_diabetes.csv inside the data folder."
        )

    data = pd.read_csv(DATA_PATH)

    required_columns = (
        MODEL_FEATURES + [REGION_COLUMN, TARGET]
    )

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    data = data[required_columns].copy()

    for col in NUMERIC_FEATURES + [TARGET]:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    data = data.replace(
        [np.inf, -np.inf], np.nan
    )

    data = data.dropna(
        subset=[TARGET, REGION_COLUMN]
    )

    data = data[
        data[TARGET].isin([0, 1])
    ].copy()

    for col in CATEGORICAL_FEATURES + [REGION_COLUMN]:
        data[col] = (
            data[col]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
        )

    # Zero is treated as missing only for these measurements.
    for col in MISSING_ZERO_COLUMNS:
        data.loc[data[col] <= 0, col] = np.nan

    if data.empty:
        raise ValueError(
            "Dataset contains no usable records."
        )

    if data[TARGET].nunique() != 2:
        raise ValueError(
            "Outcome must contain both 0 and 1."
        )

    return data


# =========================================================
# 4. REGION-SPECIFIC TRAIN / TEST SPLIT
# =========================================================

@st.cache_data
def prepare_data(data, selected_region):

    region_data = data[
        data[REGION_COLUMN] == selected_region
    ].copy()

    if region_data.empty:
        raise ValueError(
            "No records found for selected region."
        )

    X = region_data[MODEL_FEATURES].copy()
    y = region_data[TARGET].astype(int)

    if y.nunique() != 2:
        raise ValueError(
            "Selected region must contain Outcome 0 and Outcome 1."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return (
        region_data,
        X_train,
        X_test,
        y_train,
        y_test
    )


# =========================================================
# 5. PREPROCESSING
# =========================================================

def create_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    return ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ])


# =========================================================
# 6. BUILD FIVE MACHINE LEARNING MODELS
# =========================================================

def build_models():

    models = {

        "Logistic Regression": Pipeline([
            ("preprocessor", create_preprocessor()),
            ("classifier", LogisticRegression(
                max_iter=1500,
                class_weight="balanced",
                random_state=42
            ))
        ]),

        "Decision Tree": Pipeline([
            ("preprocessor", create_preprocessor()),
            ("classifier", DecisionTreeClassifier(
                max_depth=15,
                min_samples_split=10,
                class_weight="balanced",
                random_state=42
            ))
        ]),

        "Random Forest": Pipeline([
            ("preprocessor", create_preprocessor()),
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                max_depth=20,
                min_samples_split=5,
                class_weight="balanced",
                n_jobs=-1,
                random_state=42
            ))
        ]),

        "Support Vector Machine (SVM)": Pipeline([
            ("preprocessor", create_preprocessor()),
            ("classifier", CalibratedClassifierCV(
                estimator=LinearSVC(
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=42
                ),
                cv=3
            ))
        ]),

        "K-Nearest Neighbors (KNN)": Pipeline([
            ("preprocessor", create_preprocessor()),
            ("classifier", KNeighborsClassifier(
                n_neighbors=5,
                weights="distance",
                n_jobs=-1
            ))
        ]),

        "Artificial Neural Network (ANN)": Pipeline([
            ("preprocessor", create_preprocessor()),
            ("classifier", MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                alpha=0.0001,
                batch_size=256,
                learning_rate_init=0.001,
                max_iter=100,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=10,
                random_state=42
            ))
        ])
    }

    return models


# =========================================================
# 7. MODEL TRAINING
# =========================================================

def train_model(model_name, model, X_train, y_train):

    # KNN and ANN use a bounded sample to reduce memory use
    # on the large synthetic dataset.
    if model_name in [
        "K-Nearest Neighbors (KNN)",
        "Artificial Neural Network (ANN)"
    ]:

        sample_size = min(20000, len(X_train))

        X_fit = X_train.sample(
            n=sample_size,
            random_state=42
        )

        y_fit = y_train.loc[X_fit.index]

        st.info(
            f"KNN training uses {sample_size:,} sampled records."
        )

    else:
        X_fit = X_train
        y_fit = y_train

    model.fit(X_fit, y_fit)

    return model, len(X_fit)


# =========================================================
# 8. EVALUATION
# =========================================================

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy (%)": accuracy_score(
            y_test, predictions
        ) * 100,

        "Precision (%)": precision_score(
            y_test, predictions, zero_division=0
        ) * 100,

        "Recall (%)": recall_score(
            y_test, predictions, zero_division=0
        ) * 100,

        "F1 Score (%)": f1_score(
            y_test, predictions, zero_division=0
        ) * 100,

        "ROC-AUC": roc_auc_score(
            y_test, probabilities
        )
    }

    return predictions, probabilities, metrics


# =========================================================
# 9. SESSION STATE
# =========================================================

if "selected_result" not in st.session_state:
    st.session_state.selected_result = None

if "comparison" not in st.session_state:
    st.session_state.comparison = None

if "trained_models" not in st.session_state:
    st.session_state.trained_models = {}

# Stores ROC coordinates for all five models after comparison.
if "roc_results" not in st.session_state:
    st.session_state.roc_results = {}

if "active_region" not in st.session_state:
    st.session_state.active_region = None


# =========================================================
# 10. APPLICATION HEADER
# =========================================================

st.markdown(
    '<div class="main-title">'
    '🩺 Predicting Diabetes Risk Using Machine Learning'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning Based Diabetes Research Application'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "Academic research application only. "
    "This system uses synthetic Ethiopian data, "
    "not real patient records. It is not a medical diagnosis tool."
)


# =========================================================
# 11. LOAD DATA
# =========================================================

try:

    df = load_dataset()

except Exception as error:

    st.error(f"Dataset error: {error}")
    st.stop()


# =========================================================
# 12. SIDEBAR CONTROLS
# =========================================================

st.sidebar.title("⚙️ Model Control")

st.sidebar.write(
    "Select an Ethiopian region and one machine learning "
    "algorithm to train independently."
)

regions = sorted(
    df[REGION_COLUMN].unique().tolist()
)

selected_region = st.sidebar.selectbox(
    "🌍 Select Ethiopian Region",
    regions
)

selected_name = st.sidebar.selectbox(
    "Choose Algorithm",
    MODEL_NAMES
)

run_selected = st.sidebar.button(
    "🚀 Run Selected Model",
    use_container_width=True
)

compare_all = st.sidebar.button(
    "📊 Compare All Models",
    use_container_width=True
)

st.sidebar.divider()

st.sidebar.write("### Available Algorithms")

for name in MODEL_NAMES:
    st.sidebar.write("• " + name)

st.sidebar.divider()

st.sidebar.write("### Dataset")
st.sidebar.write("Country: Ethiopia")
st.sidebar.write("Records: 720,000 synthetic")
st.sidebar.write("Regions: 14")
st.sidebar.write("Years: 2015–2018 E.C.")


# =========================================================
# 13. PREPARE SELECTED REGION DATA
# =========================================================

try:

    (
        region_df,
        X_train,
        X_test,
        y_train,
        y_test
    ) = prepare_data(df, selected_region)

except Exception as error:

    st.error(f"Data preparation error: {error}")
    st.stop()


# Clear old results when region changes.
if st.session_state.active_region != selected_region:

    st.session_state.selected_result = None
    st.session_state.comparison = None
    st.session_state.trained_models = {}
    st.session_state.roc_results = {}

    st.session_state.active_region = selected_region


# =========================================================
# 14. RUN SELECTED MODEL
# =========================================================

if run_selected:

    st.session_state.comparison = None
    st.session_state.trained_models = {}
    st.session_state.roc_results = {}

    with st.spinner(
        f"Training {selected_name} for {selected_region}..."
    ):

        try:

            model = build_models()[selected_name]

            model, actual_training_size = train_model(
                selected_name,
                model,
                X_train,
                y_train
            )

            predictions, probabilities, metrics = evaluate_model(
                model,
                X_test,
                y_test
            )

            st.session_state.selected_result = {
                "name": selected_name,
                "region": selected_region,
                "model": model,
                "predictions": predictions,
                "probabilities": probabilities,
                "metrics": metrics,
                "training_size": actual_training_size
            }

            safe_region = (
                selected_region.lower()
                .replace(" ", "_")
                .replace("-", "_")
            )

            safe_model = (
                selected_name.lower()
                .replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
            )

            model_folder = MODEL_DIR / safe_region
            model_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            model_path = (
                model_folder / f"{safe_model}.pkl"
            )

            joblib.dump(model, model_path)

            st.success(
                f"{selected_name} trained successfully "
                f"for {selected_region}!"
            )

            st.caption(f"Saved model: {model_path}")

        except Exception as error:

            st.error(
                f"Selected model training error: {error}"
            )


# =========================================================
# 15. COMPARE ALL FIVE MODELS
# =========================================================

if compare_all:

    result_rows = []
    all_trained_models = {}
    all_roc_results = {}

    progress = st.progress(0)

    try:

        models = build_models()

        for index, (name, model) in enumerate(models.items()):

            with st.spinner(f"Training {name}..."):

                model, actual_training_size = train_model(
                    name,
                    model,
                    X_train,
                    y_train
                )

                predictions, probabilities, metrics = (
                    evaluate_model(
                        model,
                        X_test,
                        y_test
                    )
                )

                # Calculate ROC coordinates for this model.
                model_fpr, model_tpr, _ = roc_curve(
                    y_test,
                    probabilities
                )

                all_roc_results[name] = {
                    "fpr": model_fpr,
                    "tpr": model_tpr,
                    "auc": roc_auc_score(y_test, probabilities)
                }

                row = {
                    "Region": selected_region,
                    "Algorithm": name,
                    "Training Records": actual_training_size
                }

                row.update(metrics)

                result_rows.append(row)
                all_trained_models[name] = model

                progress.progress(
                    (index + 1) / len(models)
                )

                safe_region = (
                    selected_region.lower()
                    .replace(" ", "_")
                    .replace("-", "_")
                )

                safe_model = (
                    name.lower()
                    .replace(" ", "_")
                    .replace("(", "")
                    .replace(")", "")
                )

                model_folder = MODEL_DIR / safe_region
                model_folder.mkdir(
                    parents=True,
                    exist_ok=True
                )

                joblib.dump(
                    model,
                    model_folder / f"{safe_model}.pkl"
                )

        comparison = pd.DataFrame(result_rows)

        comparison = comparison.sort_values(
            "F1 Score (%)",
            ascending=False
        ).reset_index(drop=True)

        st.session_state.comparison = comparison
        st.session_state.trained_models = all_trained_models
        st.session_state.roc_results = all_roc_results

        selected_model = all_trained_models[selected_name]

        predictions, probabilities, metrics = evaluate_model(
            selected_model,
            X_test,
            y_test
        )

        st.session_state.selected_result = {
            "name": selected_name,
            "region": selected_region,
            "model": selected_model,
            "predictions": predictions,
            "probabilities": probabilities,
            "metrics": metrics,
            "training_size": len(X_train)
        }

        # Save all models and comparison.
        all_models_path = (
            MODEL_DIR /
            f"{selected_region.lower().replace(' ', '_')}_all_models.pkl"
        )

        joblib.dump(
            all_trained_models,
            all_models_path
        )

        report_folder = REPORT_DIR / selected_region.lower().replace(" ", "_")
        report_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        comparison.to_csv(
            report_folder / "model_comparison.csv",
            index=False
        )

        st.success(
            "All five models trained and compared successfully!"
        )

    except Exception as error:

        st.error(
            f"Model comparison error: {error}"
        )


# =========================================================
# 16. DATASET INFORMATION
# =========================================================

st.divider()

st.subheader("📁 Dataset Information")

d1, d2, d3, d4 = st.columns(4)

d1.metric(
    "Total Records",
    f"{len(df):,}"
)

d2.metric(
    "Total Features",
    f"{TOTAL_DATASET_FEATURES}"
)

d3.metric(
    "Training Records",
    f"{len(X_train):,}"
)

d4.metric(
    "Testing Records",
    f"{len(X_test):,}"
)

st.caption(
    "Dataset: Ethiopian Synthetic Diabetes Dataset | "
    "Country: Ethiopia | Regions: 14 | "
    "Year: 2015–2018 E.C. | "
    "Test size: 20% | Random state: 42"
)

st.write(
    f"**Selected Region:** {selected_region} "
    f"| **Region Records:** {len(region_df):,}"
)

st.caption(
    "Total Features counts the 11 dataset predictors. "
    "Outcome is the target column and is not included."
)


# =========================================================
# 17. REGION DISTRIBUTION
# =========================================================

with st.expander("🌍 View Ethiopian Region Distribution"):

    region_counts = (
        df[REGION_COLUMN]
        .value_counts()
        .sort_values(ascending=False)
    )

    st.bar_chart(region_counts)

    st.dataframe(
        region_counts.rename("Records").reset_index(),
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# 18. YEAR DISTRIBUTION
# =========================================================

with st.expander("📅 View Dataset Year Distribution"):

    year_counts = (
        df["Year_EC"]
        .value_counts()
        .sort_index()
    )

    st.bar_chart(year_counts)


# =========================================================
# 19. SHOW MODEL COMPARISON
# =========================================================

if st.session_state.comparison is not None:

    st.divider()

    st.subheader(
        f"📊 Model Comparison - {selected_region}"
    )

    comparison = st.session_state.comparison

    st.dataframe(
        comparison.round(3),
        use_container_width=True,
        hide_index=True
    )

    best_name = comparison.iloc[0]["Algorithm"]

    st.success(
        f"Highest F1 score in this comparison: {best_name}"
    )

    chart1, chart2 = st.columns(2)

    with chart1:

        st.write("### Accuracy Comparison")

        st.bar_chart(
            comparison.set_index("Algorithm")["Accuracy (%)"]
        )

    with chart2:

        st.write("### F1 Score Comparison")

        st.bar_chart(
            comparison.set_index("Algorithm")["F1 Score (%)"]
        )

    chart3, chart4 = st.columns(2)

    with chart3:

        st.write("### Precision Comparison")

        st.bar_chart(
            comparison.set_index("Algorithm")["Precision (%)"]
        )

    with chart4:

        st.write("### Recall Comparison")

        st.bar_chart(
            comparison.set_index("Algorithm")["Recall (%)"]
        )

    st.write("### ROC-AUC Comparison")

    st.bar_chart(
        comparison.set_index("Algorithm")["ROC-AUC"]
    )

    # ROC curves for all five models on the same held-out test set.
    st.divider()
    st.subheader("📈 ROC Curve Comparison - All Five Models")

    if st.session_state.roc_results:
        fig_all_roc, ax_all_roc = plt.subplots(figsize=(10, 7))

        for model_name, roc_data in st.session_state.roc_results.items():
            ax_all_roc.plot(
                roc_data["fpr"],
                roc_data["tpr"],
                linewidth=2,
                label=f"{model_name} (AUC = {roc_data['auc']:.3f})"
            )

        ax_all_roc.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            linewidth=2,
            label="Random classifier (AUC = 0.500)"
        )

        ax_all_roc.set_xlim(0, 1)
        ax_all_roc.set_ylim(0, 1.02)
        ax_all_roc.set_xlabel("False Positive Rate")
        ax_all_roc.set_ylabel("True Positive Rate")
        ax_all_roc.set_title(
            f"ROC Curve Comparison - {selected_region}"
        )
        ax_all_roc.legend(loc="lower right")
        ax_all_roc.grid(alpha=0.3)

        fig_all_roc.tight_layout()
        st.pyplot(fig_all_roc)
        plt.close(fig_all_roc)

        st.caption(
            "All five ROC curves use the same held-out test records "
            "for the selected region. AUC values summarize discrimination "
            "in this experimental synthetic dataset."
        )
    else:
        st.info(
            "Click 'Compare All Models' to generate ROC curves "
            "for all five algorithms."
        )


# =========================================================
# 20. SELECTED MODEL RESULTS
# =========================================================

result = st.session_state.selected_result

if result is None:

    st.warning(
        "Select a region and algorithm from the sidebar, "
        "then click Run Selected Model."
    )

    st.stop()


if (
    result["name"] != selected_name
    or result["region"] != selected_region
):

    st.warning(
        "The current result does not match your selected "
        "region and algorithm. Click Run Selected Model."
    )

    st.stop()


model = result["model"]
best_name = result["name"]
y_pred = result["predictions"]
y_probability = result["probabilities"]
metrics = result["metrics"]

st.divider()

st.subheader(
    f"📊 Performance: {best_name}"
)

st.write(f"**Region:** {selected_region}")

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric(
    "Accuracy",
    f"{metrics['Accuracy (%)']:.2f}%"
)

c2.metric(
    "Precision",
    f"{metrics['Precision (%)']:.2f}%"
)

c3.metric(
    "Recall",
    f"{metrics['Recall (%)']:.2f}%"
)

c4.metric(
    "F1 Score",
    f"{metrics['F1 Score (%)']:.2f}%"
)

c5.metric(
    "ROC-AUC",
    f"{metrics['ROC-AUC']:.4f}"
)

st.caption(
    "Experimental metrics from a held-out test split. "
    "They are not measures of clinical accuracy."
)


# =========================================================
# 21. CONFUSION MATRIX
# =========================================================

st.divider()

st.subheader("📌 Confusion Matrix")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

cm_df = pd.DataFrame(
    cm,
    index=["Actual 0", "Actual 1"],
    columns=["Predicted 0", "Predicted 1"]
)

st.dataframe(
    cm_df,
    use_container_width=True
)

fig_cm, ax_cm = plt.subplots(figsize=(6, 4))

image_plot = ax_cm.imshow(
    cm,
    interpolation="nearest"
)

ax_cm.set_title(
    f"Confusion Matrix - {best_name}"
)

ax_cm.set_xlabel("Predicted Class")
ax_cm.set_ylabel("Actual Class")

ax_cm.set_xticks([0, 1])
ax_cm.set_yticks([0, 1])

ax_cm.set_xticklabels(["Outcome 0", "Outcome 1"])
ax_cm.set_yticklabels(["Outcome 0", "Outcome 1"])

for row in range(2):
    for col in range(2):
        ax_cm.text(
            col,
            row,
            str(cm[row, col]),
            ha="center",
            va="center",
            fontsize=13
        )

fig_cm.colorbar(image_plot, ax=ax_cm)
fig_cm.tight_layout()

st.pyplot(fig_cm)
plt.close(fig_cm)


# =========================================================
# 22. ROC CURVE
# =========================================================

st.divider()

st.subheader("📈 ROC Curve and AUC")

fpr, tpr, _ = roc_curve(
    y_test,
    y_probability
)

fig_roc, ax_roc = plt.subplots(figsize=(7, 4))

ax_roc.plot(
    fpr,
    tpr,
    label=f"{best_name} (AUC = {metrics['ROC-AUC']:.3f})"
)

ax_roc.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random classifier"
)

ax_roc.set_xlabel("False Positive Rate")
ax_roc.set_ylabel("True Positive Rate")
ax_roc.set_title("Receiver Operating Characteristic")

ax_roc.legend()
ax_roc.grid(alpha=0.3)

fig_roc.tight_layout()

st.pyplot(fig_roc)
plt.close(fig_roc)


# =========================================================
# 23. PERMUTATION FEATURE IMPORTANCE
# =========================================================

st.divider()

st.subheader("🎯 Feature Importance")

try:

    importance_sample_size = min(1000, len(X_test))

    X_importance = X_test.sample(
        n=importance_sample_size,
        random_state=42
    )

    y_importance = y_test.loc[X_importance.index]

    importance_result = permutation_importance(
        model,
        X_importance,
        y_importance,
        n_repeats=3,
        random_state=42,
        scoring="f1",
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "Feature": MODEL_FEATURES,
        "Importance": importance_result.importances_mean
    }).sort_values(
        "Importance",
        ascending=False
    )

    st.dataframe(
        importance_df.round(4),
        use_container_width=True,
        hide_index=True
    )

    fig_imp, ax_imp = plt.subplots(figsize=(8, 5))

    ax_imp.barh(
        importance_df["Feature"],
        importance_df["Importance"]
    )

    ax_imp.set_xlabel("Permutation Importance (F1)")
    ax_imp.set_title(
        f"Feature Importance - {best_name}"
    )

    ax_imp.invert_yaxis()
    fig_imp.tight_layout()

    st.pyplot(fig_imp)
    plt.close(fig_imp)

except Exception as error:

    st.warning(
        f"Feature importance unavailable: {error}"
    )


# =========================================================
# 24. INPUT FORM FOR RESEARCH PREDICTION
# =========================================================

st.divider()

st.subheader("📋 Enter Input Information")

available_genders = sorted(
    df["Gender"].dropna().astype(str).unique().tolist()
)

available_years = sorted(
    df["Year_EC"].dropna().astype(str).unique().tolist()
)

with st.form("prediction_form"):

    st.write(
        f"Selected region: **{selected_region}**"
    )

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=28
        )

        pregnancies = st.number_input(
            "Pregnancies",
            min_value=0,
            max_value=20,
            value=2
        )

        glucose = st.number_input(
            "Glucose",
            min_value=0.0,
            max_value=300.0,
            value=100.0
        )

        blood_pressure = st.number_input(
            "Blood Pressure",
            min_value=0.0,
            max_value=200.0,
            value=70.0
        )

        skin_thickness = st.number_input(
            "Skin Thickness",
            min_value=0.0,
            max_value=100.0,
            value=20.0
        )

    with col2:

        insulin = st.number_input(
            "Insulin",
            min_value=0.0,
            max_value=1000.0,
            value=80.0
        )

        bmi = st.number_input(
            "BMI",
            min_value=0.0,
            max_value=80.0,
            value=25.0
        )

        dpf = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            max_value=3.0,
            value=0.5
        )

        gender = st.selectbox(
            "Gender",
            available_genders
        )

        year_ec = st.selectbox(
            "Year (E.C.)",
            available_years
        )

    submitted = st.form_submit_button(
        "🔍 Run Research Prediction",
        use_container_width=True
    )


# =========================================================
# 25. PREDICTION, SHAP AND PDF REPORT
# =========================================================

if submitted:

    input_data = pd.DataFrame([{
        "Age": age,
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Gender": gender,
        "Year_EC": year_ec
    }], columns=MODEL_FEATURES)

    for col in MISSING_ZERO_COLUMNS:
        if input_data.loc[0, col] <= 0:
            input_data.loc[0, col] = np.nan

    try:

        prediction = int(
            model.predict(input_data)[0]
        )

        probability = float(
            model.predict_proba(input_data)[0, 1]
        )

        st.divider()

        st.subheader("🔍 Research Model Output")

        if prediction == 0:
            st.success(
                "Model Classification: Outcome 0"
            )
        else:
            st.warning(
                "Model Classification: Outcome 1"
            )

        st.metric(
            "Model-estimated Outcome 1 probability",
            f"{probability * 100:.2f}%"
        )

        st.info(
            "This is an experimental classification from synthetic "
            "research data. It is not a medical diagnosis or a "
            "validated estimate of an individual's health risk."
        )

        # -------------------------------------------------
        # SHAP EXPLAINABILITY
        # -------------------------------------------------

        st.divider()

        st.subheader("🤖 SHAP Explainability")

        st.write(
            "SHAP estimates how input features contribute to "
            "the selected model output. It does not establish "
            "medical causation."
        )

        try:

            background = X_train.sample(
                n=min(20, len(X_train)),
                random_state=42
            ).copy()

            explainer = shap.KernelExplainer(
                lambda values: model.predict_proba(
                    pd.DataFrame(
                        values,
                        columns=MODEL_FEATURES
                    )
                )[:, 1],
                background
            )

            shap_values = explainer.shap_values(
                input_data,
                nsamples=50
            )

            shap_values = np.asarray(
                shap_values
            ).reshape(-1)

            if len(shap_values) == len(MODEL_FEATURES):

                shap_df = pd.DataFrame({
                    "Feature": MODEL_FEATURES,
                    "SHAP value": shap_values
                })

                shap_df["Absolute SHAP"] = (
                    shap_df["SHAP value"].abs()
                )

                shap_df = shap_df.sort_values(
                    "Absolute SHAP",
                    ascending=True
                )

                fig_shap, ax_shap = plt.subplots(
                    figsize=(8, 5)
                )

                ax_shap.barh(
                    shap_df["Feature"],
                    shap_df["SHAP value"]
                )

                ax_shap.axvline(0, linewidth=1)

                ax_shap.set_xlabel(
                    "SHAP contribution to Outcome 1 probability"
                )

                ax_shap.set_title(
                    "SHAP Feature Contributions"
                )

                fig_shap.tight_layout()

                st.pyplot(fig_shap)
                plt.close(fig_shap)

                st.dataframe(
                    shap_df[
                        ["Feature", "SHAP value"]
                    ].round(5),
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.warning(
                    "SHAP returned an unexpected shape."
                )

        except Exception as shap_error:

            st.warning(
                f"SHAP explanation unavailable: {shap_error}"
            )

        # -------------------------------------------------
        # PDF REPORT
        # -------------------------------------------------

        st.divider()

        st.subheader("📄 Download Research Report")

        pdf_buffer = BytesIO()

        pdf = canvas.Canvas(
            pdf_buffer,
            pagesize=A4
        )

        pdf.setTitle(
            "Ethiopian Diabetes Research Report"
        )

        pdf.setFont("Helvetica-Bold", 17)

        pdf.drawString(
            45, 800,
            "Ethiopian Diabetes Research Report"
        )

        pdf.setFont("Helvetica", 10)

        pdf.drawString(
            45, 778,
            f"Country: Ethiopia"
        )

        pdf.drawString(
            45, 760,
            f"Region: {selected_region}"
        )

        pdf.drawString(
            45, 742,
            f"Year (E.C.): {year_ec}"
        )

        pdf.drawString(
            45, 724,
            f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        )

        pdf.drawString(
            45, 706,
            f"Selected model: {best_name}"
        )

        pdf.drawString(
            45, 688,
            f"Model classification: Outcome {prediction}"
        )

        pdf.drawString(
            45, 670,
            f"Estimated Outcome 1 probability: {probability:.4f}"
        )

        pdf.setFont("Helvetica-Bold", 11)

        pdf.drawString(
            45, 638,
            "Input Features"
        )

        pdf.setFont("Helvetica", 10)

        y_position = 618

        for feature in MODEL_FEATURES:

            value = input_data.iloc[0][feature]

            value_text = (
                "Missing (imputed by model)"
                if pd.isna(value)
                else str(value)
            )

            pdf.drawString(
                55,
                y_position,
                f"{feature}: {value_text}"
            )

            y_position -= 18

        y_position -= 10

        pdf.setFont("Helvetica-Bold", 11)

        pdf.drawString(
            45,
            y_position,
            "Selected Model Test Metrics"
        )

        y_position -= 20

        pdf.setFont("Helvetica", 10)

        for label, value in [
            ("Accuracy", metrics["Accuracy (%)"] / 100),
            ("Precision", metrics["Precision (%)"] / 100),
            ("Recall", metrics["Recall (%)"] / 100),
            ("F1 Score", metrics["F1 Score (%)"] / 100),
            ("ROC-AUC", metrics["ROC-AUC"])
        ]:

            pdf.drawString(
                55,
                y_position,
                f"{label}: {value:.4f}"
            )

            y_position -= 18

        y_position -= 10

        pdf.setFont("Helvetica-Bold", 10)

        pdf.drawString(
            45,
            y_position,
            "Important Notice"
        )

        pdf.setFont("Helvetica", 9)

        pdf.drawString(
            45,
            y_position - 18,
            "This project uses synthetic academic research data."
        )

        pdf.drawString(
            45,
            y_position - 33,
            "It is not real patient data or a medical diagnosis."
        )

        pdf.save()

        pdf_buffer.seek(0)

        st.download_button(
            label="📥 Download PDF Report",
            data=pdf_buffer,
            file_name="ethiopian_diabetes_research_report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

    except Exception as error:

        st.error(
            f"Research prediction error: {error}"
        )


# =========================================================
# 26. ABOUT PROJECT
# =========================================================

st.divider()

st.subheader("🤖 About This Project")

st.markdown("""
This project applies supervised machine learning algorithms
to a synthetic Ethiopian diabetes research dataset.

**Dataset Information:**

- Country: Ethiopia
- Dataset size: 720,000 synthetic records
- Regions: 14
- Years: 2015–2018 E.C.
- Data type: Synthetic academic research data

**Algorithms studied:**

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- Artificial Neural Network (ANN)

**Main technologies:**

- Python 3.12
- Pandas and NumPy
- Scikit-learn
- Streamlit
- SHAP
- Matplotlib
- ReportLab

**Research components:**

- Region-based individual model training
- Five-algorithm comparison
- Accuracy, Precision, Recall and F1
- Confusion Matrix
- ROC Curve and AUC
- Permutation Feature Importance
- SHAP Explainability
- PDF Research Report
""")

st.caption(
    "Developed as a Machine Learning Academic Research Project. "
    "The dataset is synthetic and must not be interpreted as "
    "real Ethiopian patient data or clinical evidence."
)
