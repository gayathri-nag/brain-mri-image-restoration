
import os
import pandas as pd
from sklearn.model_selection import train_test_split

# Dataset paths
LQ_PATH = "Brain-MRI-Super-Resolution/dataset/dataset_LQ"
HQ_PATH = "Brain-MRI-Super-Resolution/dataset/dataset_HQ"

OUTPUT_PATH = "results/restoration_dataset"
os.makedirs(OUTPUT_PATH, exist_ok=True)

# Collect image filenames
lq_files = {
    name.replace("_LQ_", "_")
    for name in os.listdir(LQ_PATH)
    if name.lower().endswith((".jpg", ".jpeg", ".png"))
}

hq_files = {
    name.replace("_HQ_", "_")
    for name in os.listdir(HQ_PATH)
    if name.lower().endswith((".jpg", ".jpeg", ".png"))
}

# Find matching pairs
common_ids = sorted(lq_files.intersection(hq_files))

pairs = []

for pair_id in common_ids:
    lq_name = pair_id.replace("_", "_LQ_", 1)
    hq_name = pair_id.replace("_", "_HQ_", 1)

    lq_file = os.path.join(LQ_PATH, lq_name)
    hq_file = os.path.join(HQ_PATH, hq_name)

    if os.path.exists(lq_file) and os.path.exists(hq_file):
        pairs.append({
            "LQ_Image": lq_file,
            "HQ_Image": hq_file,
            "Pair_ID": pair_id
        })

df = pd.DataFrame(pairs)

print("Total Matched Image Pairs:", len(df))

# 70% training, 30% remaining
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    shuffle=True
)

# Split remaining into validation and test
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    shuffle=True
)

# Save split files
train_df.to_csv(f"{OUTPUT_PATH}/train_pairs.csv", index=False)
val_df.to_csv(f"{OUTPUT_PATH}/validation_pairs.csv", index=False)
test_df.to_csv(f"{OUTPUT_PATH}/test_pairs.csv", index=False)

print("\nDataset Split Completed!")
print("Training pairs:", len(train_df))
print("Validation pairs:", len(val_df))
print("Testing pairs:", len(test_df))

print("\nAll split files saved inside:", OUTPUT_PATH)
