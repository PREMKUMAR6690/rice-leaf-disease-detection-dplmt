import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "rice_leaf_disease_model.keras"
METADATA_PATH = BASE_DIR / "model_metadata.json"

DEFAULT_CLASSES = ["Bacterial leaf blight", "Brown spot", "Leaf smut"]
DEFAULT_IMAGE_SIZE = (224, 224)

st.set_page_config(
    page_title="Rice Leaf Disease Detection",
    page_icon="🌾",
    layout="centered",
)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Add rice_leaf_disease_model.keras to the repository root."
        )
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

def load_metadata():
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

st.title("🌾 Rice Leaf Disease Detection")
st.write(
    "Upload a rice leaf image to obtain a model prediction for one of the "
    "three disease categories included in this project."
)

metadata = load_metadata()
class_names = metadata.get("class_names", DEFAULT_CLASSES)
image_size = tuple(metadata.get("image_size", DEFAULT_IMAGE_SIZE))

with st.expander("About this project"):
    st.write(
        "This application uses a deep-learning image classifier trained on the "
        "PRCP-1001 Rice Leaf dataset. The dataset description lists Leaf smut, "
        "Brown spot, and Bacterial leaf blight."
    )
    st.warning(
        "Research prototype only. The original dataset is small (120 images). "
        "Predictions are not a substitute for diagnosis by an agricultural expert."
    )

uploaded_file = st.file_uploader(
    "Choose a rice leaf image",
    type=["jpg", "jpeg", "png"],
    help="Upload a clear image showing the affected rice leaf.",
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")

        st.image(image, caption="Uploaded rice leaf image", use_container_width=True)

        if st.button("Predict disease", type="primary", use_container_width=True):
            with st.spinner("Analysing image..."):
                model = load_model()
                resized = image.resize((image_size[1], image_size[0]))
                array = np.asarray(resized, dtype=np.float32)
                batch = np.expand_dims(array, axis=0)

                probabilities = model.predict(batch, verbose=0)[0]
                predicted_index = int(np.argmax(probabilities))
                predicted_class = class_names[predicted_index]
                confidence = float(probabilities[predicted_index]) * 100

            st.success(f"Predicted class: **{predicted_class}**")
            st.metric("Model confidence", f"{confidence:.2f}%")

            st.subheader("Class probability scores")
            scores = {
                class_names[i]: float(probabilities[i]) * 100
                for i in range(min(len(class_names), len(probabilities)))
            }
            st.bar_chart(scores)

            st.caption(
                "Confidence is the model's softmax score, not a calibrated probability "
                "that the diagnosis is correct."
            )
            st.info(
                "For uncertain, unusual, or high-impact cases, seek confirmation from "
                "a qualified agricultural specialist."
            )
    except Exception as exc:
        st.error(f"Could not process this image: {exc}")

st.divider()
st.caption("PRCP-1001 | Rice Leaf Disease Detection | Deep Learning Project")
