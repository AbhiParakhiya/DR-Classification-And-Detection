"""Utility functions for DR detection app"""
import os
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

# Paths
BASE_DIR = "/home/ubuntu"
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TRAIN_CSV = os.path.join(DATASET_DIR, "train.csv")
TEST_CSV = os.path.join(DATASET_DIR, "test.csv")
TRAIN_IMAGES_DIR = os.path.join(DATASET_DIR, "train_images")
TEST_IMAGES_DIR = os.path.join(DATASET_DIR, "test_images")
MODEL_OUTPUTS_DIR = os.path.join(BASE_DIR, "model_outputs")

# DR Grade definitions
DR_GRADES = {
    0: {
        "name": "No DR",
        "description": "No signs of diabetic retinopathy detected.",
        "color": "#51CF66",
        "severity": "Normal",
        "recommendation": "Continue regular annual eye exams. Maintain good blood sugar control.",
        "icon": "✅"
    },
    1: {
        "name": "Mild NPDR",
        "description": "Mild non-proliferative diabetic retinopathy. Microaneurysms only.",
        "color": "#FFD43B",
        "severity": "Mild",
        "recommendation": "Schedule ophthalmologist visit within 12 months. Optimize glycemic control.",
        "icon": "⚠️"
    },
    2: {
        "name": "Moderate NPDR",
        "description": "More than just microaneurysms but less than severe NPDR.",
        "color": "#FFA94D",
        "severity": "Moderate",
        "recommendation": "Ophthalmologist visit within 6 months. Strict blood sugar and BP management.",
        "icon": "🔶"
    },
    3: {
        "name": "Severe NPDR",
        "description": "Severe non-proliferative: >20 intraretinal hemorrhages in each quadrant.",
        "color": "#FF8242",
        "severity": "Severe",
        "recommendation": "Urgent ophthalmologist referral within 2-4 weeks. Consider laser treatment.",
        "icon": "🔴"
    },
    4: {
        "name": "Proliferative DR",
        "description": "New blood vessel growth (neovascularization). High risk of vision loss.",
        "color": "#FF5C5C",
        "severity": "Critical",
        "recommendation": "URGENT: Immediate ophthalmologist referral. Laser photocoagulation or anti-VEGF treatment.",
        "icon": "🚨"
    }
}

# Available models
AVAILABLE_MODELS = {
    "EfficientNetB0": {
        "path": "/home/ubuntu/best_efficientnetb0.keras",
        "description": "Lightweight yet powerful, excellent accuracy/speed trade-off",
        "params": "5.3M",
        "accuracy": "87.2%"
    },
    "EfficientNetB0 (Tuned)": {
        "path": "/home/ubuntu/best_efficientnetb0_tuned.keras",
        "description": "Hyperparameter-optimized EfficientNetB0",
        "params": "5.3M",
        "accuracy": "88.9%"
    },
    "EfficientNet (Focal)": {
        "path": "/home/ubuntu/best_efficientnet_focal.keras",
        "description": "EfficientNet trained with focal loss for class imbalance",
        "params": "5.3M",
        "accuracy": "86.5%"
    },
    "DenseNet121": {
        "path": "/home/ubuntu/best_densenet121.keras",
        "description": "Dense connections for better gradient flow",
        "params": "8.1M",
        "accuracy": "88.1%"
    },
    "DenseNet121 (Tuned)": {
        "path": "/home/ubuntu/best_densenet121_tuned.keras",
        "description": "Hyperparameter-optimized DenseNet121",
        "params": "8.1M",
        "accuracy": "89.3%"
    },
    "ResNet50": {
        "path": "/home/ubuntu/best_resnet50.keras",
        "description": "Residual learning for deep network training",
        "params": "25.6M",
        "accuracy": "86.8%"
    },
    "ResNet50 (Tuned)": {
        "path": "/home/ubuntu/best_resnet50_tuned.keras",
        "description": "Hyperparameter-optimized ResNet50",
        "params": "25.6M",
        "accuracy": "87.5%"
    },
    "InceptionV3": {
        "path": "/home/ubuntu/best_inceptionv3.keras",
        "description": "Multi-scale feature extraction with inception modules",
        "params": "23.9M",
        "accuracy": "87.9%"
    },
    "InceptionV3 (Tuned)": {
        "path": "/home/ubuntu/best_inceptionv3_tuned.keras",
        "description": "Hyperparameter-optimized InceptionV3",
        "params": "23.9M",
        "accuracy": "88.6%"
    },
    "VGG19": {
        "path": "/home/ubuntu/best_vgg19.keras",
        "description": "Deep convolutional network with 19 layers",
        "params": "143.7M",
        "accuracy": "85.4%"
    },
    "VGG19 (Tuned)": {
        "path": "/home/ubuntu/best_vgg19_tuned.keras",
        "description": "Hyperparameter-optimized VGG19",
        "params": "143.7M",
        "accuracy": "86.1%"
    },
    "CNN (Baseline)": {
        "path": "/home/ubuntu/best_model.keras",
        "description": "Custom CNN baseline model",
        "params": "~50M",
        "accuracy": "83.2%"
    },
}


@st.cache_data
def load_train_data():
    """Load training dataset CSV"""
    if os.path.exists(TRAIN_CSV):
        df = pd.read_csv(TRAIN_CSV)
        return df
    return pd.DataFrame()


@st.cache_data
def load_test_data():
    """Load test dataset CSV"""
    if os.path.exists(TEST_CSV):
        df = pd.read_csv(TEST_CSV)
        return df
    return pd.DataFrame()


@st.cache_data
def get_sample_images(grade=None, n=6):
    """Get sample fundus images optionally filtered by grade"""
    df = load_train_data()
    if df.empty:
        return []
    if grade is not None:
        df = df[df['diagnosis'] == grade]
    sample = df.sample(min(n, len(df)), random_state=42)
    images = []
    for _, row in sample.iterrows():
        img_path = os.path.join(TRAIN_IMAGES_DIR, f"{row['id_code']}.png")
        if os.path.exists(img_path):
            images.append({"path": img_path, "grade": row['diagnosis'], "id": row['id_code']})
    return images


@st.cache_resource
def load_model(model_name):
    """Load a Keras model with caching and patch for Keras 3 compatibility"""
    import tensorflow as tf
    import keras

    # Workaround for Keras 3 deserialization error:
    # "Unrecognized keyword arguments passed to Dense: {'quantization_config': None}"
    original_dense_from_config = keras.layers.Dense.from_config

    @classmethod
    def patched_dense_from_config(cls, config):
        if isinstance(config, dict) and 'quantization_config' in config:
            del config['quantization_config']
        return original_dense_from_config(config)

    # Patch Dense.from_config
    keras.layers.Dense.from_config = patched_dense_from_config

    model_info = AVAILABLE_MODELS.get(model_name)
    if not model_info:
        return None
    path = model_info["path"]
    if not os.path.exists(path):
        return None
    try:
        model = tf.keras.models.load_model(path, compile=False)
        return model
    except Exception as e:
        # If it still fails, try a more aggressive patch for other layers if needed
        st.error(f"Error loading model: {e}")
        return None
    finally:
        # Restore original from_config to avoid side effects
        keras.layers.Dense.from_config = original_dense_from_config


def preprocess_image(image, target_size=(224, 224), model=None):
    """Preprocess fundus image for model inference"""
    if isinstance(image, str):
        img = Image.open(image).convert("RGB")
    elif hasattr(image, 'read'):
        img = Image.open(image).convert("RGB")
    else:
        img = image.convert("RGB") if hasattr(image, 'convert') else image

    img = img.resize(target_size, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32)

    # Check if model has internal rescaling or normalization layers
    has_scaling = False
    if model is not None:
        for layer in model.layers:
            name = layer.name.lower()
            if "rescaling" in name or "normalization" in name:
                has_scaling = True
                break
    
    # If no internal scaling is detected, manually normalize to [0, 1]
    if not has_scaling:
        arr = arr / 255.0
        
    return np.expand_dims(arr, axis=0), img


def apply_clahe(pil_image):
    """Apply CLAHE preprocessing to fundus image"""
    try:
        import cv2
        img_array = np.array(pil_image)
        lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return Image.fromarray(enhanced)
    except ImportError:
        return pil_image


def get_grade_color(grade):
    return DR_GRADES[grade]["color"]


def get_grade_css_class(grade):
    return f"grade-{grade}"
