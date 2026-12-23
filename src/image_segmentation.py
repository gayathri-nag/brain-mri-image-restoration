
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

LQ_PATH = "Brain-MRI-Super-Resolution/dataset/dataset_LQ"
RESULT_PATH = "results/segmentation"

os.makedirs(RESULT_PATH, exist_ok=True)

lq_files = sorted([
    f for f in os.listdir(LQ_PATH)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

for index, filename in enumerate(lq_files[:5], start=1):

    image_path = os.path.join(LQ_PATH, filename)

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        continue

    # 1. Binary Thresholding
    _, binary = cv2.threshold(
        image, 127, 255, cv2.THRESH_BINARY
    )

    # 2. Adaptive Thresholding
    adaptive = cv2.adaptiveThreshold(
        image, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 2
    )

    # 3. Otsu Thresholding
    _, otsu = cv2.threshold(
        image, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # 4. Canny Edge Detection
    canny = cv2.Canny(image, 50, 150)

    # 5. Sobel Edge Detection
    sobel_x = cv2.Sobel(
        image, cv2.CV_64F, 1, 0, ksize=3
    )

    sobel_y = cv2.Sobel(
        image, cv2.CV_64F, 0, 1, ksize=3
    )

    sobel = cv2.magnitude(sobel_x, sobel_y)

    sobel = cv2.normalize(
        sobel, None, 0, 255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    # 6. Morphological Operations
    kernel = np.ones((3, 3), np.uint8)

    erosion = cv2.erode(
        otsu, kernel, iterations=1
    )

    dilation = cv2.dilate(
        otsu, kernel, iterations=1
    )

    opening = cv2.morphologyEx(
        otsu, cv2.MORPH_OPEN, kernel
    )

    closing = cv2.morphologyEx(
        otsu, cv2.MORPH_CLOSE, kernel
    )

    # Visualization
    images = [
        image, binary, adaptive, otsu,
        canny, sobel, erosion, dilation,
        opening, closing
    ]

    titles = [
        "Original MRI",
        "Binary Threshold",
        "Adaptive Threshold",
        "Otsu Threshold",
        "Canny Edges",
        "Sobel Edges",
        "Erosion",
        "Dilation",
        "Opening",
        "Closing"
    ]

    plt.figure(figsize=(15, 12))

    for i, (img, title) in enumerate(
        zip(images, titles), start=1
    ):
        plt.subplot(2, 5, i)
        plt.imshow(img, cmap="gray")
        plt.title(title)
        plt.axis("off")

    plt.suptitle(
        f"MRI Image Segmentation - Pair {index}"
    )

    plt.tight_layout()

    plt.savefig(
        f"{RESULT_PATH}/segmentation_pair_{index}.png",
        dpi=150
    )

    plt.close()

    print("Segmentation completed:", filename)

print("\nAll segmentation operations completed!")
print("Results saved inside:", RESULT_PATH)
