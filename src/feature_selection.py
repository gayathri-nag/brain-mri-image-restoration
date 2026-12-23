
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler

# Input and output paths
INPUT_PATH = "results/features/mri_extracted_features.csv"
OUTPUT_PATH = "results/feature_selection"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# Load extracted features
df = pd.read_csv(INPUT_PATH)

print("Original Dataset Shape:", df.shape)

# Select numerical features only
X = df.select_dtypes(include=[np.number])

print("Numerical Features Shape:", X.shape)

# Step 1: Remove constant features
variance_selector = VarianceThreshold(threshold=0.0)

X_variance = variance_selector.fit_transform(X)

variance_features = X.columns[
    variance_selector.get_support()
].tolist()

X_variance = pd.DataFrame(
    X_variance,
    columns=variance_features
)

print("\nFeatures after variance selection:")
print(variance_features)

# Step 2: Correlation analysis
correlation_matrix = X_variance.corr().abs()

# Upper triangular correlation matrix
upper_triangle = correlation_matrix.where(
    np.triu(
        np.ones(correlation_matrix.shape),
        k=1
    ).astype(bool)
)

# Identify highly correlated features
correlation_threshold = 0.95

features_to_drop = [
    column
    for column in upper_triangle.columns
    if any(
        upper_triangle[column] > correlation_threshold
    )
]

# Remove redundant features
X_selected = X_variance.drop(
    columns=features_to_drop
)

selected_features = X_selected.columns.tolist()

print("\nHighly correlated features removed:")
print(features_to_drop)

print("\nSelected Features:")
print(selected_features)

print("\nNumber of selected features:", len(selected_features))

# Step 3: Standardization
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X_selected)

scaled_df = pd.DataFrame(
    X_scaled,
    columns=selected_features
)

# Save selected feature dataset
scaled_df.to_csv(
    f"{OUTPUT_PATH}/selected_features_scaled.csv",
    index=False
)

# Save feature names
pd.DataFrame({
    "Selected_Feature": selected_features
}).to_csv(
    f"{OUTPUT_PATH}/selected_feature_names.csv",
    index=False
)

# Save correlation matrix
correlation_matrix.to_csv(
    f"{OUTPUT_PATH}/feature_correlation_matrix.csv"
)

# Step 4: Correlation visualization
plt.figure(figsize=(12, 9))

plt.imshow(
    correlation_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Absolute Correlation")

plt.xticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns,
    rotation=90
)

plt.yticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns
)

plt.title("MRI Feature Correlation Matrix")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_PATH}/feature_correlation.png",
    dpi=150
)

plt.close()

# Final summary
print("\nFEATURE SELECTION COMPLETED!")
print("Original numerical features:", X.shape[1])
print("Selected features:", len(selected_features))
print("Removed features:", len(features_to_drop))
print("Final dataset shape:", scaled_df.shape)

print("\nResults saved inside:", OUTPUT_PATH)
