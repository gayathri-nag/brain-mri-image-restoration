
import os
import cv2
import pandas as pd
from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity
)

# Dataset paths
LQ_PATH = "Brain-MRI-Super-Resolution/dataset/dataset_LQ"
HQ_PATH = "Brain-MRI-Super-Resolution/dataset/dataset_HQ"

OUTPUT_PATH = "results/preprocessing"
os.makedirs(OUTPUT_PATH, exist_ok=True)

results = []

# Select first 5 matched image pairs
lq_files = sorted([
    f for f in os.listdir(LQ_PATH)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])[:5]

# CLAHE configuration
clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

# Sharpening kernel
kernel = cv2.getStructuringElement(
    cv2.MORPH_CROSS, (3, 3)
)
sharpen_kernel = (
    cv2.getGaussianKernel(3, 0) @
    cv2.getGaussianKernel(3, 0).T
)
sharpen_kernel = -sharpen_kernel
sharpen_kernel[1, 1] += 2

for lq_file in lq_files:

    hq_file = lq_file.replace("_LQ_", "_HQ_")

    lq_path = os.path.join(LQ_PATH, lq_file)
    hq_path = os.path.join(HQ_PATH, hq_file)

    if not os.path.exists(hq_path):
        print("HQ image missing:", hq_file)
        continue

    lq = cv2.imread(lq_path, cv2.IMREAD_GRAYSCALE)
    hq = cv2.imread(hq_path, cv2.IMREAD_GRAYSCALE)

    if lq is None or hq is None:
        print("Image loading failed:", lq_file)
        continue

    if lq.shape != hq.shape:
        print("Dimension mismatch:", lq_file)
        continue

    # Apply enhancement methods
    hist_eq = cv2.equalizeHist(lq)
    clahe_img = clahe.apply(lq)
    gaussian = cv2.GaussianBlur(lq, (5, 5), 0)
    median = cv2.medianBlur(lq, 5)
    bilateral = cv2.bilateralFilter(lq, 9, 75, 75)

    sharpen_kernel = (
        cv2.getGaussianKernel(3, 0) @
        cv2.getGaussianKernel(3, 0).T
    )
    sharpen_kernel = -sharpen_kernel
    sharpen_kernel[1, 1] += 2

    sharpened = cv2.filter2D(
        clahe_img, -1, sharpen_kernel
    )

    methods = {
        "Original LQ": lq,
        "Histogram Equalization": hist_eq,
        "CLAHE": clahe_img,
        "Gaussian Filter": gaussian,
        "Median Filter": median,
        "Bilateral Filter": bilateral,
        "Sharpening": sharpened
    }

    for method_name, enhanced in methods.items():

        mse = mean_squared_error(hq, enhanced)

        psnr = peak_signal_noise_ratio(
            hq, enhanced, data_range=255
        )

        ssim = structural_similarity(
            hq, enhanced, data_range=255
        )

        results.append({
            "Image": lq_file,
            "Method": method_name,
            "MSE": round(mse, 4),
            "PSNR": round(psnr, 4),
            "SSIM": round(ssim, 4)
        })

# Create evaluation table
df = pd.DataFrame(results)

print("\nPREPROCESSING EVALUATION RESULTS")
print(df.to_string(index=False))

# Average performance of each method
summary = df.groupby("Method")[
    ["MSE", "PSNR", "SSIM"]
].mean().round(4)

print("\nAVERAGE PERFORMANCE")
print(summary.sort_values("SSIM", ascending=False))

# Save results
df.to_csv(
    f"{OUTPUT_PATH}/preprocessing_metrics.csv",
    index=False
)

summary.to_csv(
    f"{OUTPUT_PATH}/preprocessing_summary.csv"
)

print("\nEvaluation completed successfully!")
print("Results saved inside:", OUTPUT_PATH)

