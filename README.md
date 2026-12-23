# AI-Based Intelligent Image Processing and Analysis System

### Digital Image Processing | Subject Code: DSC4019

**Project Title:** Brain MRI Image Enhancement and Restoration
## ðŸš€ Live Application

**Try the Project:** [Brain MRI Image Enhancement and Restoration](https://brain-mri-image-restoration-thyq8z5mx7m8lvlvhyivcd.streamlit.app/)

The application is deployed using Streamlit Community Cloud.

## Project Overview

This project develops an intelligent image processing system for Brain MRI image enhancement and restoration using classical Digital Image Processing techniques and a Convolutional Neural Network (CNN).

## Technologies Used
- Python
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-image
- TensorFlow / Keras
- Streamlit

## Dataset Information

Dataset: Brain MRI Super Resolution

Source: https://www.kaggle.com/datasets/emiryiitaydn/brain-mri-super-resolution

- LQ images: 5,800
- HQ images: 5,800
- Image dimensions: 128 Ã— 128
- Image type: Grayscale
- Matched pairs: 5,800

## Dataset Split

| Dataset | Image Pairs |
|---|---:|
| Training | 4,060 |
| Validation | 870 |
| Testing | 870 |
| Total | 5,800 |

## Implemented Modules

1. Image Acquisition and Dataset Inspection
2. Image Preprocessing and Enhancement
3. Histogram Processing and Filtering
4. Frequency Domain Analysis using DFT
5. Image Segmentation and Edge Detection
6. Feature Extraction using Statistical and GLCM Features
7. Feature Selection and Analysis
8. CNN-Based MRI Image Restoration
9. Image Quality Evaluation
10. Streamlit Application

## CNN Evaluation Results

Evaluated on 870 unseen test image pairs.

| Metric | Original LQ | CNN Restored |
|---|---:|---:|
| MSE | 0.004105 | 0.003071 |
| PSNR | 25.1149 dB | 26.5562 dB |
| SSIM | 0.8646 | 0.8837 |

Average CNN inference time: 0.012 seconds per image.

## Sample Images

Five matched LQ and HQ MRI sample pairs are included in the `sample_images` folder for visual demonstration.

## Run the Application

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
python -m streamlit run src/app.py
```

## Disclaimer

This is an academic Digital Image Processing project intended for educational and research demonstration only. It is not intended for clinical diagnosis or medical decision-making.

