
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

LQ_PATH = "Brain-MRI-Super-Resolution/dataset/dataset_LQ"
RESULT_PATH = "results/frequency_analysis"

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

    # Step 1: Apply 2D Fourier Transform
    dft = cv2.dft(
        np.float32(image),
        flags=cv2.DFT_COMPLEX_OUTPUT
    )

    # Step 2: Shift zero frequency to center
    dft_shift = np.fft.fftshift(dft)

    # Step 3: Calculate magnitude spectrum
    magnitude = cv2.magnitude(
        dft_shift[:, :, 0],
        dft_shift[:, :, 1]
    )

    spectrum = 20 * np.log(magnitude + 1)

    rows, cols = image.shape
    crow, ccol = rows // 2, cols // 2

    # Step 4: Create Low Pass Filter
    mask_low = np.zeros((rows, cols, 2), np.uint8)

    radius = 20

    cv2.circle(
        mask_low,
        (ccol, crow),
        radius,
        (1, 1),
        -1
    )

    # Step 5: Create High Pass Filter
    mask_high = 1 - mask_low

    # Step 6: Apply Low Pass Filter
    low_freq = dft_shift * mask_low

    # Step 7: Apply High Pass Filter
    high_freq = dft_shift * mask_high

    # Step 8: Inverse Fourier Transform
    low_ishift = np.fft.ifftshift(low_freq)

    low_image = cv2.idft(
        low_ishift,
        flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT
    )

    high_ishift = np.fft.ifftshift(high_freq)

    high_image = cv2.idft(
        high_ishift,
        flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT
    )

    # Normalize outputs for visualization
    low_image = cv2.normalize(
        low_image, None, 0, 255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    high_image = cv2.normalize(
        np.abs(high_image), None, 0, 255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    # Save output images
    cv2.imwrite(
        f"{RESULT_PATH}/pair_{index}_low_pass.png",
        low_image
    )

    cv2.imwrite(
        f"{RESULT_PATH}/pair_{index}_high_pass.png",
        high_image
    )

    # Visualization
    images = [
        image,
        spectrum,
        low_image,
        high_image
    ]

    titles = [
        "Original MRI",
        "Fourier Magnitude Spectrum",
        "Low Pass Filter",
        "High Pass Filter"
    ]

    plt.figure(figsize=(12, 8))

    for i, (img, title) in enumerate(
        zip(images, titles), start=1
    ):
        plt.subplot(2, 2, i)
        plt.imshow(img, cmap="gray")
        plt.title(title)
        plt.axis("off")

    plt.suptitle(
        f"Frequency Domain Analysis - Pair {index}"
    )

    plt.tight_layout()

    plt.savefig(
        f"{RESULT_PATH}/frequency_pair_{index}.png",
        dpi=150
    )

    plt.close()

    print("Frequency analysis completed:", filename)

print("\nFrequency Domain Analysis Completed!")
print("Results saved inside:", RESULT_PATH)
