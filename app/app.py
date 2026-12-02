import os
from io import BytesIO

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from matplotlib import cm
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

SIZE = (224, 224)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "mobilenet_finetuned.keras")
DEFAULT_THRESHOLD = 0.277   # seuil choisi sur la validation

st.set_page_config(page_title="Détection de pneumonie", layout="wide")


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        MODEL_PATH, compile=False, safe_mode=False,
        custom_objects={"preprocess_input": preprocess_input},
    )
    idx = [i for i, l in enumerate(model.layers) if isinstance(l, tf.keras.Model)][0]
    return model.layers[1:idx], model.layers[idx], model.layers[idx + 1:]


def gradcam(x, pre_layers, base, head_layers):
    with tf.GradientTape() as tape:
        y = x
        for l in pre_layers:
            y = l(y)
        conv = base(y, training=False)
        tape.watch(conv)
        z = conv
        for l in head_layers:
            z = l(z, training=False)
        score = z[:, 0]
    grads = tape.gradient(score, conv)
    w = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv * w[:, None, None, :], axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    cam = tf.image.resize(cam[..., None], SIZE).numpy()[..., 0]
    return cam, float(score[0])


def overlay(img_uint8, cam, alpha=0.4):
    heat = (cm.jet(cam)[..., :3] * 255).astype("uint8")
    return (img_uint8 * (1 - alpha) + heat * alpha).astype("uint8")


st.title("Détection de pneumonie sur radiographie thoracique")
st.warning("Outil éducatif et expérimental : ce n'est pas un dispositif de diagnostic médical. "
           "Seul un professionnel de santé peut interpréter une radiographie.")

threshold = st.sidebar.slider("Seuil de décision", 0.05, 0.95, DEFAULT_THRESHOLD, 0.005)
st.sidebar.caption("Un seuil plus bas détecte plus de pneumonies, mais génère plus de fausses alertes.")
alpha = st.sidebar.slider("Opacité du Grad-CAM", 0.1, 0.8, 0.4, 0.05)

file = st.file_uploader("Charge une radiographie (JPG ou PNG)", type=["jpg", "jpeg", "png"])

if file is not None:
    pre_layers, base, head_layers = load_model()
    img = Image.open(file).convert("RGB").resize(SIZE)
    arr = np.array(img).astype("float32")
    with st.spinner("Analyse en cours..."):
        cam, proba = gradcam(tf.constant(arr[None, ...]), pre_layers, base, head_layers)

    heatmap_img = overlay(np.array(img), cam, alpha)

    col1, col2 = st.columns(2)
    col1.image(np.array(img), caption="Radiographie chargée", width="stretch")
    col2.image(heatmap_img, caption="Grad-CAM (zones influentes en rouge/jaune)", width="stretch")

    st.metric("Probabilité de pneumonie", f"{proba:.1%}")

    buf = BytesIO()
    Image.fromarray(heatmap_img).save(buf, format="PNG")
    st.download_button("Télécharger l'image Grad-CAM", buf.getvalue(), "gradcam.png", "image/png")

    if proba >= threshold:
        st.error(f"Résultat : signes évocateurs de PNEUMONIE (probabilité {proba:.1%} ≥ seuil {threshold:.3f})")
    else:
        st.success(f"Résultat : radiographie classée NORMALE (probabilité {proba:.1%} < seuil {threshold:.3f})")
        st.caption("Radio classée normale : la carte Grad-CAM est peu informative, "
                   "elle montre seulement les zones les plus actives du modèle.")
else:
    st.info("Charge une image pour lancer la prédiction. Tu peux utiliser une radio du dossier "
            "`data/chest_xray/test/`.")