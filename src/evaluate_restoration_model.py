
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity
)

ROOT = Path(__file__).resolve().parents[1]
TEST_CSV = ROOT / "results/restoration_dataset/test_pairs.csv"
MODEL_PATH = ROOT / "results/restoration_model/best_mri_restoration.keras"
OUTPUT_DIR = ROOT / "results/restoration_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
test_df = pd.read_csv(TEST_CSV)

print("CNN Model Loaded!")
print("Test pairs:", len(test_df))

def load_image(path):
    full_path = ROOT / str(path).replace("\\", "/")
    img = cv2.imread(str(full_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(full_path)
    return img.astype(np.float32) / 255.0

# Load test images
lq_images = []
hq_images = []

for i, row in test_df.iterrows():
    lq_images.append(load_image(row["LQ_Image"]))
    hq_images.append(load_image(row["HQ_Image"]))

    if (i + 1) % 200 == 0:
        print(f"Loaded {i + 1}/870 images")

lq_array = np.array(lq_images)[..., np.newaxis]
hq_array = np.array(hq_images)

print("All test images loaded!")

# Batch prediction: faster than calling predict for every image
predictions = []
total_time = 0
batch_size = 32

for start in range(0, len(lq_array), batch_size):
    end = min(start + batch_size, len(lq_array))
    batch = tf.convert_to_tensor(lq_array[start:end])

    t0 = time.perf_counter()
    output = model(batch, training=False).numpy()
    total_time += time.perf_counter() - t0

    predictions.append(output[..., 0])

    print(f"Predicted {end}/{len(lq_array)} images")

restored_array = np.clip(np.concatenate(predictions), 0, 1)

# Evaluate all test images
results = []

for i in range(len(lq_array)):
    lq = lq_array[i, :, :, 0]
    hq = hq_array[i]
    restored = restored_array[i]

    results.append({
        "Pair_ID": test_df.iloc[i]["Pair_ID"],
        "LQ_MSE": mean_squared_error(hq, lq),
        "LQ_PSNR": peak_signal_noise_ratio(hq, lq, data_range=1.0),
        "LQ_SSIM": structural_similarity(hq, lq, data_range=1.0),
        "CNN_MSE": mean_squared_error(hq, restored),
        "CNN_PSNR": peak_signal_noise_ratio(hq, restored, data_range=1.0),
        "CNN_SSIM": structural_similarity(hq, restored, data_range=1.0)
    })

    if (i + 1) % 200 == 0:
        print(f"Metrics calculated: {i + 1}/870")

results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT_DIR / "test_metrics.csv", index=False)

summary = pd.DataFrame({
    "Metric": ["MSE", "PSNR", "SSIM"],
    "Original_LQ": [
        results_df["LQ_MSE"].mean(),
        results_df["LQ_PSNR"].mean(),
        results_df["LQ_SSIM"].mean()
    ],
    "CNN_Restored": [
        results_df["CNN_MSE"].mean(),
        results_df["CNN_PSNR"].mean(),
        results_df["CNN_SSIM"].mean()
    ]
})

summary.to_csv(OUTPUT_DIR / "evaluation_summary.csv", index=False)

print("\nFINAL TEST SET EVALUATION")
print(summary.to_string(index=False))
print("\nTest pairs:", len(results_df))
print("Average model inference time per image:",
      round(total_time / len(lq_array), 5), "seconds")

# Save visual comparison
fig, axes = plt.subplots(5, 3, figsize=(10, 15))

for i in range(5):
    images = [lq_array[i, :, :, 0], restored_array[i], hq_array[i]]
    titles = ["Original LQ", "CNN Restored", "Reference HQ"]

    for j in range(3):
        axes[i, j].imshow(images[j], cmap="gray", vmin=0, vmax=1)
        axes[i, j].set_title(titles[j])
        axes[i, j].axis("off")

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "restoration_comparison.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

print("\nEVALUATION COMPLETED!")
print("Results saved in:", OUTPUT_DIR)