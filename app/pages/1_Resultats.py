import os
import pandas as pd
import streamlit as st

MODELS = os.path.join(os.path.dirname(__file__), "..", "..", "models")

st.title("Résultats du projet")
st.caption("Évaluation sur le jeu de test (879 images). Le seuil est choisi sur la validation.")

st.subheader("Comparaison des modèles")
st.dataframe(pd.read_csv(os.path.join(MODELS, "tableau_comparatif.csv")), width="stretch")

st.subheader("Courbes ROC")
st.image(os.path.join(MODELS, "roc_comparee.png"))

st.subheader("Exemples Grad-CAM et analyse des erreurs")
st.image(os.path.join(MODELS, "gradcam_exemples.png"))
st.subheader("Export TFLite et latence")
st.dataframe(pd.read_csv(os.path.join(MODELS, "tableau_tflite.csv")), width="stretch")