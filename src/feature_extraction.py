
import os
import cv2
import numpy as np
import pandas as pd

from skimage.feature import graycomatrix, graycoprops
from skimage.measure import shannon_entropy

# Dataset path
LQ_PATH = "Brain-MRI-Super-Resolution/dataset/dataset_LQ"

# Output folder
RESULT_PATH = "results/features"
os.makedirs(RESULT_PATH, exist_ok=True)

# Get all LQ images
image_files = sorted([
    f for f in os.listdir(LQ_PATH)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

feature_list = []

print("Total images found:", len(image_files))

for index, filename in enumerate(image_files, start=1):

    image_path = os.path.join(LQ_PATH, filename)

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        continue

    # 1. Intensity Features
    mean_value = np.mean(image)
    std_value = np.std(image)
    variance = np.var(image)
    min_value = np.min(image)
    max_value = np.max(image)
    entropy = shannon_entropy(image)

    # 2. Texture Features using GLCM
    # Convert image into 8 gray levels
    quantized = (image // 32).astype(np.uint8)

    glcm = graycomatrix(
        quantized,
        distances=[1],
        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        levels=8,
        symmetric=True,
        normed=True
    )

    contrast = graycoprops(glcm, "contrast").mean()
    correlation = graycoprops(glcm, "correlation").mean()
    energy = graycoprops(glcm, "energy").mean()
    homogeneity = graycoprops(glcm, "homogeneity").mean()

    # 3. Shape Features using Otsu Thresholding
    _, binary = cv2.threshold(
        image, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if contours:
        largest = max(contours, key=cv2.contourArea)

        area = cv2.contourArea(largest)
        perimeter = cv2.arcLength(largest, True)

        x, y, w, h = cv2.boundingRect(largest)

        aspect_ratio = w / h if h != 0 else 0
        extent = area / (w * h) if w * h != 0 else 0

    else:
        area = 0
        perimeter = 0
        aspect_ratio = 0
        extent = 0

    # 4. Edge Density
    edges = cv2.Canny(image, 50, 150)
    edge_density = np.count_nonzero(edges) / edges.size

    # Extract class name from filename
    label = filename.split("_LQ_")[0]

    feature_list.append({
        "Image": filename,
        "Label": label,
        "Mean": mean_value,
        "Standard_Deviation": std_value,
        "Variance": variance,
        "Minimum": min_value,
        "Maximum": max_value,
        "Entropy": entropy,
        "GLCM_Contrast": contrast,
        "GLCM_Correlation": correlation,
        "GLCM_Energy": energy,
        "GLCM_Homogeneity": homogeneity,
        "Shape_Area": area,
        "Shape_Perimeter": perimeter,
        "Aspect_Ratio": aspect_ratio,
        "Extent": extent,
        "Edge_Density": edge_density
    })

    if index % 500 == 0:
        print("Processed images:", index)

# Create DataFrame
df = pd.DataFrame(feature_list)

# Save feature dataset
output_file = os.path.join(
    RESULT_PATH,
    "mri_extracted_features.csv"
)

df.to_csv(output_file, index=False)

print("\nFeature Extraction Completed!")
print("Total extracted images:", len(df))
print("Feature dataset shape:", df.shape)

print("\nFeature Preview:")
print(df.head())

print("\nClass Distribution:")
print(df["Label"].value_counts())

print("\nSaved file:", output_file)
