
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "results" / "restoration_model" / "best_mri_restoration.keras"

st.set_page_config(
    page_title="AI-Based MRI Image Processing System",
    page_icon="🧠",
    layout="wide"
)


st.markdown("""
<style>

/* Main background */
.stApp {
    background: #101827;
    color: #E5EDF7;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Headings */
h1, h2, h3 {
    color: #67D5FF !important;
    font-weight: 700;
}

/* Normal text */
p, label, .stMarkdown {
    color: #E5EDF7;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #080F1C;
}

[data-testid="stSidebar"] * {
    color: #E5EDF7 !important;
}

/* Cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #1C293B;
    border: 1px solid #30445E;
    border-radius: 14px;
    padding: 12px;
}

/* Buttons */
.stButton > button {
    background: #087EA4;
    color: white;
    border: 1px solid #29B6E6;
    border-radius: 9px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #09658A;
    color: white;
}

/* Upload area */
[data-testid="stFileUploader"] {
    background: #1C293B;
    border: 1px solid #30445E;
    border-radius: 12px;
    padding: 12px;
}

/* Select boxes */
.stSelectbox div[data-baseweb="select"] > div {
    background: #1C293B;
    color: white;
}

/* Dividers */
hr {
    border-color: #30445E;
}

/* Metric values */
[data-testid="stMetricValue"] {
    color: #67D5FF;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    background: #1C293B;
}

</style>
""", unsafe_allow_html=True)


st.title("AI-Based Intelligent Image Processing and Analysis System")
st.caption("DSC4019 - Digital Image Processing | Brain MRI Image Enhancement and Restoration")

st.divider()
st.header("Sample MRI Image Gallery")
st.write("Explore sample Low-Quality (LQ) and High-Quality (HQ) MRI image pairs.")

sample_pairs = [
    ("Sample 1", "sample_1_LQ.jpg", "sample_1_HQ.jpg"),
    ("Sample 2", "sample_2_LQ.jpg", "sample_2_HQ.jpg"),
    ("Sample 3", "sample_3_LQ.jpg", "sample_3_HQ.jpg"),
    ("Sample 4", "sample_4_LQ.jpg", "sample_4_HQ.jpg"),
    ("Sample 5", "sample_5_LQ.jpg", "sample_5_HQ.jpg"),
]

for title, lq_file, hq_file in sample_pairs:
    st.subheader(title)

    col1, col2 = st.columns(2)

    with col1:
        st.image(str(ROOT / "sample_images" / lq_file),
                 caption="Low-Quality MRI (LQ)",
                 use_container_width=True)

    with col2:
        st.image(str(ROOT / "sample_images" / hq_file),
                 caption="High-Quality MRI (HQ)",
                 use_container_width=True)

st.divider()

@st.cache_resource
def load_cnn():
    if MODEL_PATH.exists():
        return tf.keras.models.load_model(MODEL_PATH, compile=False)
    return None

uploaded_file = st.file_uploader(
    "Upload a Brain MRI Image",
    type=["png", "jpg", "jpeg", "bmp"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("L")
    original = np.array(image)

    st.subheader("1. Image Acquisition")
    col1, col2 = st.columns(2)
    with col1:
        st.image(original, caption="Original MRI Image", clamp=True)
    with col2:
        st.write("Image dimensions:", original.shape)
        st.write("Image channels: Grayscale")
        st.write("Pixel intensity range:",
                 f"{original.min()} - {original.max()}")

    st.divider()
    st.subheader("2. Image Enhancement and Filtering")

    method = st.selectbox(
        "Select processing method",
        [
            "Original Image",
            "Histogram Equalization",
            "CLAHE",
            "Gaussian Filtering",
            "Median Filtering",
            "Bilateral Filtering",
            "Sharpening"
        ]
    )

    if method == "Histogram Equalization":
        processed = cv2.equalizeHist(original)
    elif method == "CLAHE":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        processed = clahe.apply(original)
    elif method == "Gaussian Filtering":
        processed = cv2.GaussianBlur(original, (5, 5), 0)
    elif method == "Median Filtering":
        processed = cv2.medianBlur(original, 5)
    elif method == "Bilateral Filtering":
        processed = cv2.bilateralFilter(original, 9, 75, 75)
    elif method == "Sharpening":
        blurred = cv2.GaussianBlur(original, (0, 0), 2)
        processed = cv2.addWeighted(original, 1.5, blurred, -0.5, 0)
    else:
        processed = original.copy()

    c1, c2 = st.columns(2)
    with c1:
        st.image(original, caption="Original", clamp=True)
    with c2:
        st.image(processed, caption=method, clamp=True)

    st.download_button(
        "Download Enhanced Image",
        data=cv2.imencode(".png", processed)[1].tobytes(),
        file_name="enhanced_mri.png",
        mime="image/png"
    )

    st.divider()
    st.subheader("3. Histogram Analysis")

    fig, ax = plt.subplots()
    ax.hist(original.ravel(), bins=256, range=(0, 256))
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Frequency")
    ax.set_title("Original Image Histogram")
    st.pyplot(fig)
    plt.close(fig)

    st.divider()
    st.subheader("4. Frequency Domain Analysis")
    spectrum = np.fft.fftshift(np.fft.fft2(original))

    magnitude = 20 * np.log(np.abs(spectrum) + 1)

    # Normalize magnitude spectrum to 0-255
    magnitude = cv2.normalize(
        magnitude, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    f1, f2 = st.columns(2)

    with f1:
        st.image(
            magnitude,
            caption="Fourier Magnitude Spectrum",
            clamp=True
        )

    with f2:
        edges = cv2.Canny(original, 50, 150)
        st.image(edges, caption="Canny Edge Detection")

    st.divider()
    st.subheader("5. Segmentation and Morphology")

    threshold_value = st.slider("Threshold value", 0, 255, 100)
    _, threshold = cv2.threshold(
        original, threshold_value, 255, cv2.THRESH_BINARY
    )

    otsu_value, otsu = cv2.threshold(
        original, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    kernel = np.ones((3, 3), np.uint8)
    morph = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(threshold, caption="Binary Threshold")
    with c2:
        st.image(otsu, caption=f"Otsu Threshold: {otsu_value:.0f}")
    with c3:
        st.image(morph, caption="Morphological Opening")

    st.caption(
        "These are classical image-processing outputs, "
        "not validated medical tissue or tumour segmentation."
    )

    st.divider()
    st.subheader("6. Feature Extraction")

    img_float = original.astype(np.float32)
    mean = float(np.mean(img_float))
    std = float(np.std(img_float))
    variance = float(np.var(img_float))
    entropy_hist = cv2.calcHist([original], [0], None, [256], [0, 256])
    probabilities = entropy_hist.ravel() / original.size
    probabilities = probabilities[probabilities > 0]
    entropy = float(-np.sum(probabilities * np.log2(probabilities)))

    feature_df = pd.DataFrame({
        "Feature": ["Mean", "Standard Deviation", "Variance", "Entropy",
                    "Minimum", "Maximum", "Edge Density"],
        "Value": [
            mean, std, variance, entropy,
            int(original.min()), int(original.max()),
            float(np.mean(edges > 0))
        ]
    })

    st.dataframe(feature_df, use_container_width=True)

    st.divider()
    st.subheader("7. CNN-Based MRI Image Restoration")

    model = load_cnn()

    if model is not None:
        if original.shape == (128, 128):
            if st.button("Restore Image Using CNN"):
                normalized = original.astype(np.float32) / 255.0
                input_tensor = normalized[np.newaxis, ..., np.newaxis]
                prediction = model(input_tensor, training=False).numpy()
                restored = np.clip(prediction[0, :, :, 0] * 255, 0, 255)
                restored = restored.astype(np.uint8)

                c1, c2 = st.columns(2)
                with c1:
                    st.image(original, caption="Input MRI")
                with c2:
                    st.image(restored, caption="CNN Restored MRI")

                st.download_button(
                    "Download Restored MRI",
                    data=cv2.imencode(".png", restored)[1].tobytes(),
                    file_name="cnn_restored_mri.png",
                    mime="image/png"
                )
        else:
            st.warning(
                "The trained CNN expects 128 x 128 grayscale images. "
                "Resize the input to 128 x 128 before restoration."
            )
    else:
        st.error("Trained CNN model file was not found.")

    st.divider()
    st.info(
        "Research and educational demonstration only. "
        "This system is not intended for clinical diagnosis."
    )
else:
    st.info("Upload a grayscale or colour MRI image to begin processing.")
