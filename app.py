"""NeuroSight web interface.   Run:  streamlit run app.py"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image

from model import load_checkpoint, predict_with_gradcam
from preprocessing import CLASSES, DISPLAY_NAMES

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "neurosight_resnet18.pth"
METRICS_PATH = BASE / "outputs" / "metrics.json"

st.set_page_config(page_title="NeuroSight", page_icon="🧠", layout="wide")


@st.cache_resource
def get_model(path, modified_time):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(path, device)
    return model, device


st.title("🧠 NeuroSight")
st.caption("AI-powered brain MRI classification with ResNet18 transfer learning made by Pratyaksh")
st.warning("For research and education only. This is not a medical diagnosis and does not replace a doctor.")

if not MODEL_PATH.exists():
    st.error("No trained model found. Run all cells in train.ipynb first.")
    st.stop()

model, device = get_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)

with st.sidebar:
    st.header("About")
    st.write("Classes: " + ", ".join(DISPLAY_NAMES[c] for c in CLASSES))
    st.write("Running on:", "GPU (CUDA)" if device.type == "cuda" else "CPU")
    if METRICS_PATH.exists():
        st.metric("Test accuracy", f"{json.loads(METRICS_PATH.read_text())['test_accuracy']:.2%}")
    threshold = st.slider("Low-confidence warning below", 0.50, 0.95, 0.70, 0.05)

uploaded = st.file_uploader("Upload a brain MRI image", type=["jpg", "jpeg", "png", "bmp"])
if uploaded is None:
    st.info("Upload an image to get a prediction.")
    st.stop()

try:
    image = Image.open(uploaded)
    image.load()
    probs, processed, overlay = predict_with_gradcam(model, image, device)
except (OSError, ValueError, Image.DecompressionBombError):
    st.error("This file could not be read as an image.")
    st.stop()

best = int(probs.argmax())
left, right = st.columns(2)
left.metric("Prediction", DISPLAY_NAMES[CLASSES[best]])
right.metric("Model confidence", f"{probs[best]:.1%}")
if probs[best] < threshold:
    st.warning("Low confidence: the model is unsure about this image.")

a, b, c = st.columns(3)
a.image(image.convert("RGB"), caption="Uploaded")
b.image(processed, caption="Preprocessed")
c.image(overlay, caption="Grad-CAM: regions that influenced the prediction")

st.subheader("Class probabilities")
table = pd.DataFrame({"Class": [DISPLAY_NAMES[x] for x in CLASSES], "Probability (%)": probs * 100})
st.bar_chart(table.set_index("Class"))
st.caption("The model only knows these four classes. It will give one of them even for a non-MRI image.")
