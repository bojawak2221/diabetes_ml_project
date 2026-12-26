
import os
import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

# Folders
os.makedirs("reports/shap", exist_ok=True)

# Load dataset and final model
df = pd.read_csv("data/processed/brfss2021_clean.csv")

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

model = joblib.load("models/final_brfss_model.joblib")

# Reproduce the same training split
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_validation, X_test, y_validation, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# Use representative samples to control memory
background = X_train.sample(
    n=min(200, len(X_train)),
    random_state=42
)

explain_data = X_test.sample(
    n=min(500, len(X_test)),
    random_state=42
)

# Transform using the fitted preprocessing pipeline
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

background_transformed = preprocessor.transform(background)
explain_transformed = preprocessor.transform(explain_data)

# Convert sparse matrices to dense arrays for SHAP
if hasattr(background_transformed, "toarray"):
    background_transformed = background_transformed.toarray()

if hasattr(explain_transformed, "toarray"):
    explain_transformed = explain_transformed.toarray()

# Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

# Explain Logistic Regression
explainer = shap.LinearExplainer(
    classifier,
    background_transformed
)

shap_values = explainer.shap_values(
    explain_transformed
)

# Handle binary classifier output
if isinstance(shap_values, list):
    shap_values = shap_values[-1]

# Summary plot
plt.figure()
shap.summary_plot(
    shap_values,
    explain_transformed,
    feature_names=feature_names,
    show=False,
    max_display=15
)
plt.tight_layout()
plt.savefig(
    "reports/shap/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# Global feature importance
importance = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Absolute_SHAP": abs(shap_values).mean(axis=0)
})

importance = importance.sort_values(
    "Mean_Absolute_SHAP",
    ascending=False
)

importance.to_csv(
    "reports/shap/shap_feature_importance.csv",
    index=False
)

plt.figure(figsize=(10, 7))
plt.barh(
    importance["Feature"].head(15)[::-1],
    importance["Mean_Absolute_SHAP"].head(15)[::-1]
)
plt.xlabel("Mean Absolute SHAP Value")
plt.title("Global Feature Importance - Logistic Regression")
plt.tight_layout()
plt.savefig(
    "reports/shap/shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("\nSHAP analysis completed successfully!")
print("\nTop 15 important features:")
print(importance.head(15).to_string(index=False))

print("\nSaved files:")
print("reports/shap/shap_summary.png")
print("reports/shap/shap_feature_importance.png")
print("reports/shap/shap_feature_importance.csv")
