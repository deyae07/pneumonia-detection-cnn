# Détection de pneumonie sur radiographies thoraciques (CNN)

Classification binaire NORMAL / PNEUMONIA par deep learning, avec visualisation Grad-CAM
et interface web Streamlit. Projet réalisé en binôme.

> Outil éducatif et expérimental, pas un dispositif de diagnostic médical.

![Démo](docs/demo.gif)

## Résultats (jeu de test, 879 images)
Le seuil de décision est choisi sur la validation (rappel visé ≥ 0,98), jamais sur le test.

| Modèle | Seuil | Accuracy | Rappel | Précision | F1 | Spécificité | AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CNN de référence (baseline) | 0,385 | 0,916 | 0,981 | 0,910 | 0,944 | 0,739 | 0,974 |
| MobileNetV2 (phase 1, extraction) | 0,258 | 0,941 | 0,980 | 0,942 | 0,960 | 0,836 | 0,979 |
| **MobileNetV2 (phase 2, fine-tuning)** | 0,277 | 0,956 | 0,975 | 0,965 | 0,970 | 0,903 | **0,983** |

Export TFLite : 8,9 Mo contre 21,7 Mo, mêmes décisions sur 100 radios testées.

## Méthode
- Données : Chest X-Ray Images (Pneumonia), 5856 images, découpage stratifié 70/15/15 (random_state=42).
- Prétraitement : redimensionnement, augmentations légères, poids de classes.
- Modèles : CNN de référence ; MobileNetV2 pré-entraîné ImageNet (extraction puis fine-tuning des 30 dernières couches, BatchNorm gelée).
- Explicabilité : Grad-CAM. Fiabilité : indicateur de stabilité sur 8 variantes de l'image.

## Structure du dépôt
notebooks/ (01 à 08), app/ (app.py, predict.py, pages/), models/, splits/, docs/

## Installation et lancement
1. Environnement : `python -m venv .venv`, activation, puis `pip install -r requirements.txt`
2. Données : télécharger le dataset Kaggle dans `data/chest_xray/`
3. Interface : `streamlit run app/app.py`
4. Script : `python app/predict.py chemin/vers/radio.jpeg --gradcam sortie.png`
5. Docker (optionnel) : `docker compose up --build` (premier build de 10 à 20 minutes)

## Limites
- Découpage au niveau des images : plusieurs radios d'un même patient peuvent être dans train et test, donc scores probablement optimistes.
- Une seule source de données (radios pédiatriques) : généralisation non garantie.
- Déséquilibre des classes (environ 73 % de pneumonies).
- Le Grad-CAM peut parfois se concentrer sur les bords de l'image.

## Éthique
Ce projet n'a pas de valeur diagnostique. Il ne doit pas remplacer l'avis d'un professionnel de santé.
## Perspectives
- Découpage groupé par patient pour supprimer le risque de fuite de données.
- Test sur un second dataset de radios d'une autre source.
- Comparaison avec d'autres architectures (ResNet50, VGG19).
- Déploiement en ligne de l'interface.

## Crédits et références
- Données : *Chest X-Ray Images (Pneumonia)*, Paul Mooney (Kaggle), issues de Kermany et al., 2018.
  Vérifie la licence sur la page du dataset avant de citer ou de partager les images.
- Modèle pré-entraîné : MobileNetV2 (Sandler et al., 2018), poids ImageNet fournis par Keras.
- Méthode d'explicabilité : Grad-CAM (Selvaraju et al., 2017).
- Outils : TensorFlow / Keras, scikit-learn, Streamlit, Kaggle Notebooks, Docker.

## Auteurs
- LOUTFI Houda
- BOUDIYAR Deyae

Projet réalisé dans le cadre du cours de Deep Learning.