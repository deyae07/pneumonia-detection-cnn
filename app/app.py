import os
import time
from io import BytesIO

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from matplotlib import cm
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

SIZE = (224, 224)
MODELS = os.path.join(os.path.dirname(__file__), "..", "models")
KERAS_PATH = os.path.join(MODELS, "mobilenet_finetuned.keras")
TFLITE_PATH = os.path.join(MODELS, "mobilenet_finetuned.tflite")
DEFAULT_THRESHOLD = 0.277   # seuil choisi sur la validation
N_VARIANTS = 8              # nombre de variantes pour l'indicateur de stabilité

st.set_page_config(page_title="Détection de pneumonie", layout="wide")


# ---------- Chargement des modèles ----------
@st.cache_resource
def load_keras():
    """Modèle Keras : utilisé uniquement pour le Grad-CAM."""
    model = tf.keras.models.load_model(
        KERAS_PATH, compile=False, safe_mode=False,
        custom_objects={"preprocess_input": preprocess_input},
    )
    idx = [i for i, l in enumerate(model.layers) if isinstance(l, tf.keras.Model)][0]
    return model.layers[1:idx], model.layers[idx], model.layers[idx + 1:]


@st.cache_resource
def load_tflite():
    """Modèle TFLite : utilisé pour la prédiction (rapide)."""
    itp = tf.lite.Interpreter(model_path=TFLITE_PATH, num_threads=4)
    itp.allocate_tensors()
    inp = itp.get_input_details()[0]["index"]
    out = itp.get_output_details()[0]["index"]

    def run(x):
        itp.set_tensor(inp, x.astype("float32"))
        itp.invoke()
        return float(itp.get_tensor(out)[0, 0])

    run(np.zeros((1, *SIZE, 3), dtype="float32"))   # échauffement
    return run


@st.cache_resource
def build_variants():
    """Petites variations de l'image pour tester la stabilité de la prédiction."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.04),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomTranslation(0.04, 0.04),
        tf.keras.layers.RandomContrast(0.1),
        tf.keras.layers.RandomBrightness(0.1),
    ])


# ---------- Fonctions ----------
def check_image(pil_img):
    """Vérification simple (heuristique) : l'image ressemble-t-elle à une radiographie ?"""
    rgb = np.array(pil_img.convert("RGB")).astype("float32")
    errors, warnings = [], []
    h, w = rgb.shape[:2]
    if min(h, w) < 150:
        warnings.append(f"Image très petite ({w}x{h}) : la qualité de l'analyse peut être faible.")
    color = np.abs(rgb[..., 0] - rgb[..., 1]).mean() + np.abs(rgb[..., 1] - rgb[..., 2]).mean()
    if color > 12:
        errors.append("L'image est en couleur : une radiographie est normalement en niveaux de gris.")
    if rgb.mean(axis=2).std() < 15:
        errors.append("L'image est presque uniforme (très peu de contraste) : ce n'est pas une radiographie exploitable.")
    return errors, warnings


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
    return tf.image.resize(cam[..., None], SIZE).numpy()[..., 0]


def overlay(img_uint8, cam, alpha=0.4):
    heat = (cm.jet(cam)[..., :3] * 255).astype("uint8")
    return (img_uint8 * (1 - alpha) + heat * alpha).astype("uint8")


def stability(arr, run):
    batch = np.repeat(arr[None, ...], N_VARIANTS, axis=0)
    aug = build_variants()(batch, training=True).numpy()
    return np.array([run(a[None, ...]) for a in aug])


# ---------- Interface ----------
st.title("Détection de pneumonie sur radiographie thoracique")
st.warning("Outil éducatif et expérimental : ce n'est pas un dispositif de diagnostic médical. "
           "Seul un professionnel de santé peut interpréter une radiographie.")

threshold = st.sidebar.slider("Seuil de décision", 0.05, 0.95, DEFAULT_THRESHOLD, 0.005)
st.sidebar.caption("Un seuil plus bas détecte plus de pneumonies, mais génère plus de fausses alertes.")
alpha = st.sidebar.slider("Opacité du Grad-CAM", 0.1, 0.8, 0.4, 0.05)
skip_check = st.sidebar.checkbox("Ignorer la vérification de l'image")

file = st.file_uploader("Charge une radiographie (JPG ou PNG)", type=["jpg", "jpeg", "png"])

if file is None:
    st.info("Charge une image pour lancer la prédiction. Tu peux utiliser une radio du dossier "
            "`data/chest_xray/test/`.")
    st.stop()

if not os.path.exists(TFLITE_PATH):
    st.error("Fichier models/mobilenet_finetuned.tflite introuvable. Lance d'abord le notebook 08_tflite.")
    st.stop()

pil = Image.open(file)

# 1. Vérification de l'image
errors, warnings = check_image(pil)
if errors and not skip_check:
    for e in errors:
        st.error(e)
    st.info("Charge une vraie radiographie thoracique. Si tu es sûre que c'en est une, "
            "coche « Ignorer la vérification de l'image » dans la barre latérale.")
    st.stop()
for w in warnings:
    st.warning(w)

# 2. Prédiction avec TFLite (temps mesuré)
arr = tf.image.resize(np.array(pil.convert("RGB")), SIZE).numpy().astype("float32")
run = load_tflite()
t0 = time.perf_counter()
proba = run(arr[None, ...])
ms = (time.perf_counter() - t0) * 1000

# 3. Grad-CAM avec Keras
with st.spinner("Calcul du Grad-CAM..."):
    pre_layers, base, head_layers = load_keras()
    cam = gradcam(tf.constant(arr[None, ...]), pre_layers, base, head_layers)
img_u8 = arr.astype("uint8")
heatmap_img = overlay(img_u8, cam, alpha)

col1, col2 = st.columns(2)
col1.image(img_u8, caption="Radiographie chargée", width="stretch")
col2.image(heatmap_img, caption="Grad-CAM (zones influentes en rouge/jaune)", width="stretch")

m1, m2 = st.columns(2)
m1.metric("Probabilité de pneumonie", f"{proba:.1%}")
m2.metric("Temps de prédiction (TFLite)", f"{ms:.1f} ms")

if proba >= threshold:
    st.error(f"Résultat : signes évocateurs de PNEUMONIE (probabilité {proba:.1%} ≥ seuil {threshold:.3f})")
else:
    st.success(f"Résultat : radiographie classée NORMALE (probabilité {proba:.1%} < seuil {threshold:.3f})")
    st.caption("Radio classée normale : la carte Grad-CAM est peu informative, "
               "elle montre seulement les zones les plus actives du modèle.")

# 4. Indicateur de stabilité
st.subheader("Fiabilité du résultat")
probs = stability(arr, run)
n_pos = int((probs >= threshold).sum())
s1, s2, s3 = st.columns(3)
s1.metric("Probabilité moyenne", f"{probs.mean():.1%}")
s2.metric("Écart-type", f"{probs.std():.3f}")
s3.metric("Variantes classées pneumonie", f"{n_pos} / {N_VARIANTS}")
if n_pos in (0, N_VARIANTS) and probs.std() < 0.15:
    st.success("Résultat stable : la décision ne change pas quand l'image est légèrement modifiée.")
else:
    st.warning("Résultat peu stable : la décision change selon de petites variations de l'image. "
               "À interpréter avec beaucoup de prudence.")
st.caption(f"Test sur {N_VARIANTS} variantes aléatoires de la radio (légère rotation, zoom, "
           "décalage, contraste, luminosité). Les valeurs peuvent varier un peu à chaque analyse.")

# 5. Téléchargement
buf = BytesIO()
Image.fromarray(heatmap_img).save(buf, format="PNG")
st.download_button("Télécharger l'image Grad-CAM", buf.getvalue(), "gradcam.png", "image/png")