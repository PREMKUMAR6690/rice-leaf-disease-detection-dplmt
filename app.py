import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "rice_leaf_disease_model.keras"
METADATA_PATH = BASE_DIR / "model_metadata.json"

DEFAULT_CLASSES = ["Bacterial leaf blight", "Brown spot", "Leaf smut"]
DEFAULT_IMAGE_SIZE = (224, 224)

DISEASE_INFO = {
    "Bacterial leaf blight": {
        "overview": "A bacterial disease that can affect rice leaves and reduce the plant's ability to produce healthy grain.",
        "causes": [
            "Caused by the bacterium Xanthomonas oryzae pv. oryzae.",
            "The pathogen can spread through infected plant material, water, and rain or irrigation splash.",
            "Warm, humid conditions and storms that injure leaves can favour disease development."
        ],
        "symptoms": [
            "Water-soaked streaks that usually begin near the leaf tip or edges.",
            "Yellowing that may extend along the leaf; affected areas can later turn straw-coloured.",
            "In severe cases, leaves may dry out."
        ],
        "management": [
            "Use healthy, disease-free seed and varieties recommended as resistant or tolerant in your area.",
            "Keep the field and irrigation practices well managed; avoid excessive nitrogen application.",
            "Remove or manage infected crop residues according to local agricultural guidance.",
            "Seek advice from a local agricultural extension officer before using any plant-protection product."
        ]
    },
    "Brown spot": {
        "overview": "A fungal disease that produces brown lesions on rice leaves and may also affect other parts of the plant.",
        "causes": [
            "Caused by the fungus Bipolaris oryzae (also known by the older name Cochliobolus miyabeanus).",
            "The fungus can survive on infected seed and crop residues.",
            "Nutrient-deficient or otherwise stressed plants may be more severely affected; prolonged leaf wetness can support infection."
        ],
        "symptoms": [
            "Small, circular to oval brown spots on leaves.",
            "Lesions may develop a grey or pale centre with a darker brown margin.",
            "Numerous lesions can merge, causing larger areas of leaf tissue to dry."
        ],
        "management": [
            "Use clean, certified or appropriately treated seed based on local recommendations.",
            "Maintain balanced soil fertility and avoid nutrient deficiencies.",
            "Manage crop residues and weeds that may harbour the pathogen.",
            "Where disease is recurring, ask a local agronomist about locally registered control options."
        ]
    },
    "Leaf smut": {
        "overview": "A fungal disease of rice that produces dark, raised or powdery-looking spots on leaf surfaces.",
        "causes": [
            "Caused by the fungus Entyloma oryzae.",
            "Disease development is favoured by humid conditions and prolonged moisture on leaves.",
            "Infected plant material can contribute to disease carry-over."
        ],
        "symptoms": [
            "Small, narrow or elongated dark spots on the leaf blade.",
            "Spots may appear dark brown to black and can become more noticeable as they develop.",
            "Severe infection can reduce healthy leaf area."
        ],
        "management": [
            "Use healthy seed and varieties suited to local disease conditions.",
            "Maintain good field sanitation and manage infected crop residues.",
            "Avoid unnecessarily dense planting and support good crop airflow where practical.",
            "Confirm the disease with an agricultural specialist before considering treatment."
        ]
    }
}


st.set_page_config(
    page_title="Rice Leaf Disease Detection",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------- Styling ---------------------------------------
st.markdown(
    """
    <style>
    :root {
        --forest: #12372A;
        --forest-deep: #0A211A;
        --leaf: #2F855A;
        --lime: #A3D977;
        --cream: #F4F7F1;
        --muted: #B8C9BE;
    }
    .stApp {
        background:
            radial-gradient(circle at 85% 0%, rgba(47,133,90,.20), transparent 28%),
            linear-gradient(135deg, #081B15 0%, #102D22 55%, #0B241B 100%);
        color: #F4F7F1;
    }
    [data-testid="stHeader"] { background: rgba(8,27,21,.88); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0B241B 0%, #12372A 100%);
        border-right: 1px solid rgba(163,217,119,.22);
    }
    [data-testid="stSidebar"] * { color: #F4F7F1; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1250px; }
    h1, h2, h3 { color: #F4F7F1 !important; }
    p, li, label { color: #D8E5DC; }
    .hero {
        padding: 1.7rem 2rem;
        border: 1px solid rgba(163,217,119,.30);
        border-radius: 22px;
        background: linear-gradient(115deg, rgba(24,75,52,.96), rgba(14,45,33,.94));
        box-shadow: 0 14px 40px rgba(0,0,0,.18);
        margin-bottom: 1.4rem;
    }
    .hero-kicker {
        color: #B9E58E;
        text-transform: uppercase;
        letter-spacing: .13em;
        font-size: .78rem;
        font-weight: 700;
    }
    .hero h1 { margin: .35rem 0 .5rem 0; font-size: 2.25rem; }
    .hero p { color: #D7E8DC; margin-bottom: 0; font-size: 1.02rem; }
    .section-card {
        background: rgba(244,247,241,.07);
        border: 1px solid rgba(210,235,217,.16);
        border-radius: 16px;
        padding: 1.1rem 1.25rem;
        margin: .6rem 0 1rem 0;
    }
    .section-card h3 { margin-top: 0; color: #B9E58E !important; }
    .small-muted { color: #B8C9BE; font-size: .88rem; }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #2F855A, #65A944);
        color: white;
        border: 0;
        border-radius: 11px;
        font-weight: 700;
        min-height: 2.8rem;
    }
    div.stButton > button[kind="primary"]:hover {
        border: 1px solid #B9E58E;
        color: white;
        filter: brightness(1.08);
    }
    [data-testid="stFileUploader"] {
        background: rgba(244,247,241,.06);
        border: 1px dashed rgba(163,217,119,.45);
        border-radius: 14px;
        padding: .8rem;
    }
    [data-testid="stMetric"] {
        background: rgba(244,247,241,.08);
        border: 1px solid rgba(163,217,119,.20);
        padding: 1rem;
        border-radius: 14px;
    }
    [data-testid="stMetricLabel"] { color: #C6D9CC !important; }
    [data-testid="stMetricValue"] { color: #B9E58E !important; }
    [data-testid="stExpander"] {
        border: 1px solid rgba(163,217,119,.22);
        border-radius: 12px;
        background: rgba(244,247,241,.04);
    }
    [data-testid="stAlert"] { border-radius: 12px; }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True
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
        with open(METADATA_PATH, "r", encoding="utf-8") as file:
            return json.load(file)
    return {}


def show_disease_guide(disease_name):
    info = DISEASE_INFO.get(disease_name)
    if not info:
        st.info(
            "A detailed guide is not available for this class name. "
            "Please consult an agricultural specialist for identification and management."
        )
        return

    st.markdown(f"**About:** {info['overview']}")
    st.markdown("**Possible causes and conditions**")
    for item in info["causes"]:
        st.markdown(f"- {item}")
    st.markdown("**Common symptoms**")
    for item in info["symptoms"]:
        st.markdown(f"- {item}")
    st.markdown("**Prevention and management**")
    for item in info["management"]:
        st.markdown(f"- {item}")


# ----------------------------- Sidebar ---------------------------------------
with st.sidebar:
    st.markdown("## 🌾 RiceCare")
    st.markdown("<p class='small-muted'>AI-assisted rice leaf screening</p>", unsafe_allow_html=True)
    st.divider()
    st.markdown("### Disease guide")
    guide_disease = st.selectbox(
        "Choose a disease to learn about",
        options=DEFAULT_CLASSES,
        key="guide_disease"
    )
    with st.expander("Read disease information", expanded=True):
        show_disease_guide(guide_disease)
    st.divider()
    st.markdown("### Project details")
    st.write("**Project:** PRCP-1001")
    st.write("**Model type:** Deep-learning image classifier")
    st.caption("The model recognises only the three categories included in its training dataset.")


# ----------------------------- Main page -------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">Smart agriculture • Rice crop support</div>
        <h1>🌾 Rice Leaf Disease Detection</h1>
        <p>Upload a clear rice leaf photo to screen it for one of the three disease categories
        covered by this project. Review the prediction and practical disease information below.</p>
    </div>
    """,
    unsafe_allow_html=True
)

metadata = load_metadata()
class_names = metadata.get("class_names", DEFAULT_CLASSES)
image_size = tuple(metadata.get("image_size", DEFAULT_IMAGE_SIZE))

with st.expander("About this project and its limitations"):
    st.write(
        "This application uses a deep-learning image classifier trained on the PRCP-1001 "
        "Rice Leaf dataset. The dataset description lists Leaf smut, Brown spot, and "
        "Bacterial leaf blight."
    )
    st.warning(
        "Research prototype only. The original dataset is small (120 images). "
        "Image quality, lighting, background, and symptoms not represented in the training "
        "data can affect predictions. Results are not a substitute for diagnosis by an "
        "agricultural expert."
    )

st.markdown("### 1. Upload a leaf image")
uploaded_file = st.file_uploader(
    "Choose a rice leaf image",
    type=["jpg", "jpeg", "png"],
    help="For best results, use a clear, well-lit image showing the affected leaf."
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")

        preview_col, action_col = st.columns([1.15, 1], gap="large")
        with preview_col:
            st.image(
                image,
                caption="Uploaded rice leaf image",
                use_container_width=True
            )
        with action_col:
            st.markdown("#### Image ready")
            st.write("Check that the leaf is visible and reasonably in focus.")
            st.markdown(
                "<div class='section-card'><h3>Before prediction</h3>"
                "<p>Use one leaf per image where possible. Avoid very dark, blurry, "
                "or heavily obstructed photos.</p></div>",
                unsafe_allow_html=True
            )
            predict_clicked = st.button(
                "🌿 Predict disease",
                type="primary",
                use_container_width=True
            )

        if predict_clicked:
            with st.spinner("Analysing the image..."):
                model = load_model()
                resized = image.resize((image_size[1], image_size[0]))
                array = np.asarray(resized, dtype=np.float32)
                batch = np.expand_dims(array, axis=0)

                probabilities = model.predict(batch, verbose=0)[0]
                predicted_index = int(np.argmax(probabilities))
                predicted_class = class_names[predicted_index]
                confidence = float(probabilities[predicted_index]) * 100

            st.divider()
            st.markdown("### 2. Prediction result")
            result_col, confidence_col = st.columns([1.35, 1])
            with result_col:
                st.success(f"Predicted category: **{predicted_class}**")
                st.caption("This is the model's best-matching class among the categories it knows.")
            with confidence_col:
                st.metric("Model confidence score", f"{confidence:.2f}%")

            st.markdown("### 3. Class probability scores")
            score_values = {
                class_names[i]: float(probabilities[i]) * 100
                for i in range(min(len(class_names), len(probabilities)))
            }
            score_df = pd.DataFrame({
                "Disease category": list(score_values.keys()),
                "Score (%)": list(score_values.values())
            }).set_index("Disease category")
            st.bar_chart(score_df, use_container_width=True)

            st.caption(
                "The confidence score is the model's softmax output. It is not a calibrated "
                "probability that the diagnosis is correct."
            )

            st.markdown("### 4. Disease information and management")
            with st.container():
                st.markdown("<div class='section-card'>", unsafe_allow_html=True)
                show_disease_guide(predicted_class)
                st.markdown("</div>", unsafe_allow_html=True)

            st.info(
                "Use these points as general educational guidance. Confirm the disease with "
                "a qualified agricultural specialist before taking crop-protection action. "
                "Any pesticide or fungicide must be locally registered and used strictly "
                "according to its label and local agricultural advice."
            )

    except Exception as exc:
        st.error(f"Could not process this image: {exc}")
else:
    st.markdown(
        "<div class='section-card'><h3>Ready when you are</h3>"
        "<p>Upload a JPG, JPEG, or PNG image above. The prediction and disease guide "
        "will appear here after you select <b>Predict disease</b>.</p></div>",
        unsafe_allow_html=True
    )

st.divider()
st.caption("PRCP-1001 | Rice Leaf Disease Detection | Deep Learning Project | @premkumar")
