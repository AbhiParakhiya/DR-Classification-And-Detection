# RetinaScan AI — Diabetic Retinopathy Classification & Detection

An interactive deep-learning application for analyzing retinal fundus images and classifying **Diabetic Retinopathy (DR)** severity. The project combines trained CNN-based models with a Streamlit interface to provide image classification, confidence scores, Grad-CAM-based visual analysis, and optional multi-model ensemble predictions.

> **Note:** This project is intended for educational and research purposes. Model predictions should not be treated as a medical diagnosis or a substitute for evaluation by a qualified eye-care professional.

## Overview

Diabetic Retinopathy is a diabetes-related eye disease that can lead to vision impairment when it is not detected and managed appropriately. This project explores how deep learning and computer vision can be applied to retinal fundus photographs to assist with automated DR severity assessment.

The application provides five main sections:

- **Dashboard** — project overview and application entry point.
- **Classification** — upload a fundus image or select a sample image and predict its DR grade.
- **Detection & Analysis** — perform detailed analysis with Grad-CAM visualization and optional ensemble prediction.
- **Model Comparison** — compare the available trained models.
- **About DR** — background information about diabetic retinopathy.

## DR Classification

The application works with five DR grades:

| Grade | Severity |
|---|---|
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

For classification, the application accepts **PNG, JPG, and JPEG** fundus images. Images are converted to RGB and processed at **224×224** resolution before inference. An optional **CLAHE (Contrast Limited Adaptive Histogram Equalization)** preprocessing step can be enabled to enhance image contrast.

The classification page displays the predicted grade, confidence score, grade description, and a confidence distribution across all five classes. fileciteturn5file0L2-L6

## Detection & Explainability

The Detection & Analysis module extends classification with visual explanation and ensemble capabilities. It can:

- Generate a **Grad-CAM heatmap** to visualize image regions that influenced the prediction.
- Overlay the heatmap on the original fundus image.
- Run predictions using a single selected model.
- Run a **multi-model ensemble** by averaging prediction probabilities from selected models.
- Display confidence values for individual models and the final ensemble prediction.

The implementation searches for the last convolutional layer of the selected TensorFlow model and uses gradient-based activation analysis to generate the Grad-CAM visualization. When Grad-CAM cannot be generated, the application includes a fallback pseudo-heatmap for demonstration. fileciteturn6file0L2-L2

## Models

The application is designed around multiple trained deep-learning architectures. The classification and detection interfaces expose the available models dynamically, and the ensemble workflow supports selecting multiple models for combined prediction. The repository code specifically provides an ensemble example using **EfficientNetB0, DenseNet121, and ResNet50**. fileciteturn6file0L2-L2

## Tech Stack

- **Python** — core development
- **TensorFlow / Keras** — deep-learning model inference and Grad-CAM
- **Streamlit** — interactive web application
- **NumPy / Pandas** — numerical and data processing
- **Pillow** — image loading and processing
- **OpenCV** — image enhancement and heatmap overlay
- **Plotly** — interactive confidence visualizations
- **Scikit-learn** — machine-learning utilities
- **Matplotlib / Seaborn** — visualization support

These dependencies are defined in `requirements.txt`. fileciteturn4file0L2-L6

## Project Structure

```text
DR-Classification-And-Detection/
│
├── app.py
├── requirements.txt
├── utils/
│   └── ...
├── views/
│   ├── dashboard.py
│   ├── classification.py
│   ├── detection.py
│   ├── model_comparison.py
│   └── about.py
├── Classification and Detection Of DR Using Fundus Image1.ipynb
└── Classification and Detection Of DR Using Fundus Image2.zip
```

The repository contains the Streamlit entry point, reusable utility modules, page-specific views, the development notebook, and packaged project/data resources. fileciteturn2file0L2-L6

## How the Application Works

```text
Fundus Image
     │
     ▼
Image Upload / Dataset Sample
     │
     ▼
Optional CLAHE Enhancement
     │
     ▼
Resize to 224 × 224 + Preprocessing
     │
     ▼
CNN / Deep Learning Model
     │
     ├──────────────► DR Grade Prediction
     │
     ├──────────────► Confidence Distribution
     │
     └──────────────► Grad-CAM Explanation
     │
     ▼
Interactive Streamlit Results
```

For ensemble analysis, predictions from multiple selected models are averaged before selecting the final predicted class. fileciteturn6file0L2-L2

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/AbhiParakhiya/DR-Classification-And-Detection.git
cd DR-Classification-And-Detection
```

### 2. Create a virtual environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

The project's dependency list includes Streamlit, TensorFlow, Pillow, NumPy, Pandas, Matplotlib, Seaborn, Plotly, OpenCV, and Scikit-learn. fileciteturn4file0L2-L6

### 4. Run the application

```bash
streamlit run app.py
```

The main application is implemented in `app.py`, which configures the Streamlit interface and routes users to the Dashboard, Classification, Detection & Analysis, Model Comparison, and About pages. fileciteturn3file0L2-L6

## Using the Application

### Classification

1. Open **Classification**.
2. Select a trained model.
3. Upload a retinal fundus image or choose a sample from the dataset.
4. Optionally enable CLAHE enhancement.
5. Click **Run Classification**.
6. Review the predicted DR grade and confidence distribution.

The classification interface also supports displaying the known grade for repository sample images, making it possible to compare the prediction with the sample label. fileciteturn5file0L2-L6

### Detection & Analysis

1. Open **Detection & Analysis**.
2. Select a model or enable **Multi-Model Ensemble**.
3. Upload or select a sample fundus image.
4. Optionally enable Grad-CAM and CLAHE.
5. Click **Run Full Analysis**.
6. Inspect the prediction, confidence, model-wise results, and heatmap visualization.

## Key Features

- Five-class DR severity classification.
- Multiple deep-learning model support.
- Fundus image upload and dataset sample selection.
- 224×224 image preprocessing.
- Optional CLAHE image enhancement.
- Confidence distribution visualization.
- Grad-CAM explainability.
- Multi-model ensemble prediction.
- Interactive Streamlit dashboard.
- Modular `views/` and `utils/` project structure.

## Screens / Navigation

The application uses a sidebar-based navigation layout with:

`Dashboard → Classification → Detection & Analysis → Model Comparison → About DR`

It also includes application status indicators and a dedicated user interface for image analysis. fileciteturn3file0L2-L6

## Project Goal

The goal of this project is to demonstrate an end-to-end computer-vision workflow for **automated diabetic retinopathy assessment**, covering model inference, preprocessing, explainability, visualization, and a user-facing application rather than only a standalone training notebook.

## Disclaimer

This application is a machine-learning demonstration and should **not** be used as a standalone clinical diagnostic system. Predictions can be affected by image quality, dataset characteristics, model limitations, and distribution shift. Always consult a qualified medical professional for diagnosis and treatment decisions.

## Author

**Abhi Parakhiya**

GitHub: [@AbhiParakhiya](https://github.com/AbhiParakhiya)

Project: [DR-Classification-And-Detection](https://github.com/AbhiParakhiya/DR-Classification-And-Detection)
