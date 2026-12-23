
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Dataset paths
LQ_PATH = "Brain-MRI-Super-Resolution/dataset/dataset_LQ"
HQ_PATH = "Brain-MRI-Super-Resolution/dataset/dataset_HQ"

# Output folder
RESULT_PATH = "results/preprocessing"
os.makedirs(RESULT_PATH, exist_ok=True)

# Match LQ and HQ images
lq_files = sorted([
    f for f in os.listdir(LQ_PATH)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

# Process first 5 image pairs
for index, lq_file in enumerate(lq_files[:5], start=1):

    hq_file = lq_file.replace("_LQ_", "_HQ_")

    lq_file_path = os.path.join(LQ_PATH, lq_file)
    hq_file_path = os.path.join(HQ_PATH, hq_file)

    if not os.path.exists(hq_file_path):
        print("Matching HQ image not found:", hq_file)
        continue

    # Read grayscale image
    image = cv2.imread(lq_file_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        print("Unable to read:", lq_file)
        continue

    # 1. Histogram Equalization
    hist_eq = cv2.equalizeHist(image)

    # 2. CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    clahe_image = clahe.apply(image)

    # 3. Gaussian Filtering
    gaussian = cv2.GaussianBlur(
        image, (5, 5), 0
    )

    # 4. Median Filtering
    median = cv2.medianBlur(image, 5)

    # 5. Bilateral Filtering
    bilateral = cv2.bilateralFilter(
        image, 9, 75, 75
    )

    # 6. Sharpening
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])

    sharpened = cv2.filter2D(
        clahe_image, -1, kernel
    )

    # Save enhanced images
    cv2.imwrite(
        f"{RESULT_PATH}/pair_{index}_clahe.png",
        clahe_image
    )

    cv2.imwrite(
        f"{RESULT_PATH}/pair_{index}_bilateral.png",
        bilateral
    )

    cv2.imwrite(
        f"{RESULT_PATH}/pair_{index}_sharpened.png",
        sharpened
    )

    # Visualization
    images = [
        image,
        hist_eq,
        clahe_image,
        gaussian,
        median,
        bilateral,
        sharpened
    ]

    titles = [
        "Original LQ",
        "Histogram Equalization",
        "CLAHE",
        "Gaussian Filter",
        "Median Filter",
        "Bilateral Filter",
        "Sharpened Image"
    ]

    plt.figure(figsize=(15, 10))

    for i, (img, title) in enumerate(
        zip(images, titles), start=1
    ):
        plt.subplot(2, 4, i)
        plt.imshow(img, cmap="gray")
        plt.title(title)
        plt.axis("off")

    plt.suptitle(
        f"MRI Image Preprocessing - Pair {index}"
    )

    plt.tight_layout()

    plt.savefig(
        f"{RESULT_PATH}/preprocessing_pair_{index}.png",
        dpi=150
    )

    plt.close()

    print(f"Preprocessing completed for Pair {index}: {lq_file}")

print("\nAll preprocessing operations completed!")
print("Results saved inside:", RESULT_PATH)
