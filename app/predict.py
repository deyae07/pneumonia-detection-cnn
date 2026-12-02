import argparse
import os
import time

import numpy as np
import tensorflow as tf
from PIL import Image
from matplotlib import cm
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

SIZE = (224, 224)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "mobilenet_finetuned.keras")
DEFAULT_THRESHOLD = 0.277   # seuil choisi sur la validation


def load_model():
    model = tf.keras.models.load_model(
        MODEL_PATH, compile=False, safe_mode=False,
        custom_objects={"preprocess_input": preprocess_input},
    )
    idx = [i for i, l in enumerate(model.layers) if isinstance(l, tf.keras.Model)][0]
    return model.layers[1:idx], model.layers[idx], model.layers[idx + 1:]


def predict(x, pre_layers, base, head_layers, with_cam=False):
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
    cam = None
    if with_cam:
        grads = tape.gradient(score, conv)
        w = tf.reduce_mean(grads, axis=(1, 2))
        cam = tf.nn.relu(tf.reduce_sum(conv * w[:, None, None, :], axis=-1))[0].numpy()
        cam = cam / (cam.max() + 1e-8)
        cam = tf.image.resize(cam[..., None], SIZE).numpy()[..., 0]
    return float(score[0]), cam


def main():
    parser = argparse.ArgumentParser(description="Détection de pneumonie sur une radiographie thoracique")
    parser.add_argument("image", help="chemin de la radiographie (JPG ou PNG)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="seuil de décision")
    parser.add_argument("--gradcam", help="chemin de sortie pour sauvegarder l'image Grad-CAM (PNG)")
    args = parser.parse_args()

    pre_layers, base, head_layers = load_model()
    img = Image.open(args.image).convert("RGB").resize(SIZE)
    x = tf.constant(np.array(img).astype("float32")[None, ...])

    predict(x, pre_layers, base, head_layers)            # échauffement (non chronométré)
    t0 = time.time()
    proba, cam = predict(x, pre_layers, base, head_layers, with_cam=bool(args.gradcam))
    ms = (time.time() - t0) * 1000

    label = "PNEUMONIE" if proba >= args.threshold else "NORMAL"
    print(f"Image       : {args.image}")
    print(f"Probabilité : {proba:.1%} (seuil {args.threshold})")
    print(f"Résultat    : {label}")
    print(f"Temps       : {ms:.0f} ms")
    print("Outil éducatif, pas un diagnostic médical.")

    if args.gradcam:
        heat = (cm.jet(cam)[..., :3] * 255).astype("uint8")
        out = (np.array(img) * 0.6 + heat * 0.4).astype("uint8")
        Image.fromarray(out).save(args.gradcam)
        print(f"Grad-CAM sauvegardé : {args.gradcam}")


if __name__ == "__main__":
    main()