import pandas as pd
import numpy as np
import shap
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

# Load dataset
data_file = (
    "data/processed/"
    "ethiopia_diabetes_synthetic_2023_2025_750k.csv"
)

df = pd.read_csv(data_file)

X = df.drop(columns=["diabetes", "data_type"])

# Load best model
model_file = (
    "reports/model_results/"
    "best_ethiopia_diabetes_model.joblib"
)

pipeline = joblib.load(model_file)

# Select Random Forest and fitted preprocessing
preprocessor = pipeline.named_steps["preprocessing"]
rf_model = pipeline.named_steps["model"]

# Use a reproducible sample for SHAP
sample = X.sample(n=1000, random_state=42)

X_transformed = preprocessor.transform(sample)

feature_names = preprocessor.get_feature_names_out()

# Convert sparse output if necessary
if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

X_transformed = pd.DataFrame(
    X_transformed,
    columns=feature_names
)

# SHAP analysis
explainer = shap.TreeExplainer(rf_model)

shap_values = explainer.shap_values(X_transformed)

# Handle binary classification output
if isinstance(shap_values, list):
    positive_shap = shap_values[1]
elif len(shap_values.shape) == 3:
    positive_shap = shap_values[:, :, 1]
else:
    positive_shap = shap_values

# Output folder
output_dir = Path("reports/shap_ethiopia")
output_dir.mkdir(parents=True, exist_ok=True)

# Feature importance
importance = np.abs(positive_shap).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Absolute_SHAP": importance
}).sort_values(
    "Mean_Absolute_SHAP",
    ascending=False
)

importance_df.to_csv(
    output_dir / "shap_feature_importance.csv",
    index=False
)

# SHAP summary plot
shap.summary_plot(
    positive_shap,
    X_transformed,
    show=False
)

plt.tight_layout()

plt.savefig(
    output_dir / "shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# SHAP bar plot
shap.summary_plot(
    positive_shap,
    X_transformed,
    plot_type="bar",
    show=False
)

plt.tight_layout()

plt.savefig(
    output_dir / "shap_bar.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nSHAP ANALYSIS COMPLETED")
print("\nTop 10 Features:")
print(importance_df.head(10).to_string(index=False))

print("\nFiles saved in:", output_dir)