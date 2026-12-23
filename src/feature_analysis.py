
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

INPUT_PATH = "results/feature_selection/selected_features_scaled.csv"
OUTPUT_PATH = "results/feature_analysis"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# Load selected features
df = pd.read_csv(INPUT_PATH)

print("Feature Analysis Started!")
print("Dataset Shape:", df.shape)

# 1. Statistical analysis
statistics = df.describe().T
statistics.to_csv(f"{OUTPUT_PATH}/feature_statistics.csv")

print("\nFeature Statistics:")
print(statistics)

# 2. Feature distribution
df.hist(figsize=(16, 12), bins=30)
plt.suptitle("Distribution of Selected MRI Features")
plt.tight_layout()
plt.savefig(
    f"{OUTPUT_PATH}/feature_distributions.png",
    dpi=150
)
plt.close()

# 3. Feature correlation analysis
correlation = df.corr()

correlation.to_csv(
    f"{OUTPUT_PATH}/feature_analysis_correlation.csv"
)

plt.figure(figsize=(12, 9))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Between Selected MRI Features")
plt.tight_layout()
plt.savefig(
    f"{OUTPUT_PATH}/feature_correlation_heatmap.png",
    dpi=150
)
plt.close()

# 4. Feature comparison
plt.figure(figsize=(14, 6))
df.boxplot(rot=45)
plt.title("MRI Feature Comparison")
plt.ylabel("Standardized Feature Values")
plt.tight_layout()
plt.savefig(
    f"{OUTPUT_PATH}/feature_comparison.png",
    dpi=150
)
plt.close()

print("\nFEATURE ANALYSIS COMPLETED!")
print("Total Features Analyzed:", df.shape[1])
print("Total Images Analyzed:", df.shape[0])
print("Results saved inside:", OUTPUT_PATH)
