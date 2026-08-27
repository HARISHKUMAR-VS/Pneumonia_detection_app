import json

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

st.set_page_config(page_title="Chest X-Ray Pneumonia Classifier", page_icon="🫁")


@st.cache_resource
def load_artifacts():
    model = keras.models.load_model("pneumonia_model.keras")
    with open("model_config.json") as f:
        config = json.load(f)
    return model, config


model, config = load_artifacts()
IMG_SIZE = tuple(config["img_size"])
THRESHOLD = config["threshold"]
CLASS_NAMES = config["class_names"]
METRICS = config["test_metrics"]

st.title("Chest X-Ray Pneumonia Classifier")
st.caption("MobileNetV2 transfer learning · Developed by Harish Kumar VS")

st.info(
    "Research and educational project only — not a medical device and not a "
    "diagnostic tool. Trained on the Kermany pediatric chest X-ray dataset, so "
    "it is only meaningful on frontal chest X-rays resembling that data.",
    icon="⚠️",
)


def preprocess(pil_image):
    img = pil_image.convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(img, dtype=np.float32)
    arr = keras.applications.mobilenet_v2.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


SAMPLES = {
    "Normal": "samples/normal.jpeg",
    "Bacterial pneumonia": "samples/bacterial.jpeg",
    "Viral pneumonia": "samples/viral.jpeg",
}

uploaded_file = st.file_uploader(
    "Upload a frontal chest X-ray", type=["jpg", "jpeg", "png"]
)

# Most visitors will not have a chest X-ray to hand, so offer known examples
# from the dataset's test split to make the app usable without one.
st.write("…or try a sample X-ray:")
columns = st.columns(len(SAMPLES))
for column, (sample_label, sample_path) in zip(columns, SAMPLES.items()):
    if column.button(sample_label, width="stretch"):
        st.session_state["sample"] = sample_path

if uploaded_file is not None:
    st.session_state.pop("sample", None)

image_source = uploaded_file or st.session_state.get("sample")

if image_source is not None:
    try:
        image = Image.open(image_source)
    except (FileNotFoundError, OSError):
        st.error("That file could not be read as an image.")
        st.stop()

    caption = "Uploaded X-ray" if uploaded_file else "Sample X-ray from the test set"
    st.image(image, caption=caption, width="stretch")

    pneumonia_prob = float(model.predict(preprocess(image), verbose=0)[0][1])
    is_pneumonia = pneumonia_prob >= THRESHOLD
    label = CLASS_NAMES[1] if is_pneumonia else CLASS_NAMES[0]

    st.subheader(f"Prediction: {label}")
    st.progress(pneumonia_prob)
    st.write(f"Pneumonia probability: **{pneumonia_prob:.3f}** (threshold {THRESHOLD:.2f})")

    # Probabilities near the threshold are the ones the model is least reliable
    # on, so flag them instead of presenting a confident-looking label.
    if abs(pneumonia_prob - THRESHOLD) < 0.15:
        st.warning("This result is close to the decision threshold — low confidence.")

with st.expander("Model performance and limitations"):
    cm = METRICS["confusion_matrix"]
    st.markdown(
        f"""
**Held-out test set** ({cm['tn'] + cm['fp'] + cm['fn'] + cm['tp']} images, patient-disjoint from training):

| Metric | Value |
|---|---|
| ROC AUC | {METRICS['auc']:.3f} |
| Accuracy | {METRICS['accuracy']:.3f} |
| Sensitivity (recall, pneumonia) | {METRICS['sensitivity']:.3f} |
| Specificity (recall, normal) | {METRICS['specificity']:.3f} |

**Method:** MobileNetV2 pretrained on ImageNet, fine-tuned on the Kermany
chest X-ray dataset. All splits are grouped by patient so no patient appears
on both sides. Class-weighted loss and label smoothing correct the ~3:1
imbalance and softmax over-confidence. The decision threshold was calibrated
on a patient-disjoint 30% slice of the test set; the metrics above come from
the remaining 70%, which was never used for tuning.

**Limitations:** trained on pediatric patients from a single hospital and
imaging setup. Performance on adult X-rays, different equipment, or other
populations is not validated and is expected to be substantially worse.
"""
    )
