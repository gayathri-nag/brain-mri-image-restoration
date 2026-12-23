
import os
import re
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity
)

LQ_PATH = "Brain-MRI-Super-Resolution/dataset/dataset_LQ"
HQ_PATH = "Brain-MRI-Super-Resolution/dataset/dataset_HQ"
RESULT_PATH = "results"

os.makedirs(RESULT_PATH, exist_ok=True)

def get_pairs():
    lq_files = os.listdir(LQ_PATH)
    hq_files = os.listdir(HQ_PATH)

    lq_dict = {
        f.replace("_LQ_", "_"): f
        for f in lq_files if "_LQ_" in f
    }

    hq_dict = {
        f.replace("_HQ_", "_"): f
        for f in hq_files if "_HQ_" in f
    }

    common = sorted(set(lq_dict) & set(hq_dict))

    return [
        (lq_dict[key], hq_dict[key])
        for key in common
    ]

pairs = get_pairs()

print("Total paired images:", len(pairs))

# Select first five image pairs
for index, (lq_file, hq_file) in enumerate(pairs[:5]):

    lq = cv2.imread(
        os.path.join(LQ_PATH, lq_file),
        cv2.IMREAD_GRAYSCALE
    )

    hq = cv2.imread(
        os.path.join(HQ_PATH, hq_file),
        cv2.IMREAD_GRAYSCALE
    )

    mse = mean_squared_error(hq, lq)
    psnr = peak_signal_noise_ratio(
        hq, lq, data_range=255
    )
    ssim = structural_similarity(
        hq, lq, data_range=255
    )

    print(f"\nImage Pair {index + 1}")
    print("LQ:", lq_file)
    print("HQ:", hq_file)
    print("MSE:", round(mse, 4))
    print("PSNR:", round(psnr, 4))
    print("SSIM:", round(ssim, 4))

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    axes[0, 0].imshow(lq, cmap="gray")
    axes[0, 0].set_title("Low Quality MRI")

    axes[0, 1].imshow(hq, cmap="gray")
    axes[0, 1].set_title("High Quality MRI")

    difference = cv2.absdiff(hq, lq)

    axes[1, 0].imshow(difference, cmap="hot")
    axes[1, 0].set_title("Absolute Difference")

    axes[1, 1].hist(
        lq.ravel(), bins=50, alpha=0.6, label="LQ"
    )
    axes[1, 1].hist(
        hq.ravel(), bins=50, alpha=0.6, label="HQ"
    )
    axes[1, 1].set_title("Pixel Intensity Distribution")
    axes[1, 1].legend()

    for ax in axes.flat:
        if ax != axes[1, 1]:
            ax.axis("off")

    plt.tight_layout()

    output = os.path.join(
        RESULT_PATH,
        f"image_pair_{index + 1}.png"
    )

    plt.savefig(output, dpi=150)
    plt.close()

print("\nMRI visualization completed!")
print("Results saved inside:", RESULT_PATH)
