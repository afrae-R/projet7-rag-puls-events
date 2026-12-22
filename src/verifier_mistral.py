"""Vérifie que la clé Mistral fonctionne pour les embeddings.

Ce script ne montre JAMAIS la clé. Il envoie 3 courtes phrases à Mistral, puis affiche
la taille des vecteurs reçus et la distance entre les phrases.
"""
import os
import sys

import numpy as np
from dotenv import load_dotenv
from langchain_mistralai import MistralAIEmbeddings

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

load_dotenv()  # lit le fichier .env et met la clé à disposition du programme
cle = os.getenv("MISTRAL_API_KEY")
if not cle or cle == "votre_cle_api_ici":
    print("La clé n'est pas renseignée : ouvre le fichier .env et remplace votre_cle_api_ici.")
    sys.exit(1)

PHRASES = [
    "Concert de jazz à Nice",
    "Soirée musicale avec des musiciens de jazz",
    "Atelier de réparation de vélos",
]

try:
    modele = MistralAIEmbeddings(model="mistral-embed")
    vecteurs = np.array(modele.embed_documents(PHRASES))
except Exception as erreur:  # on affiche le type et un court message, jamais la clé
    print("Échec de l'appel à Mistral :", type(erreur).__name__)
    print(str(erreur)[:300])
    sys.exit(1)

print("Clé acceptée. Chaque phrase est devenue un vecteur de", vecteurs.shape[1], "nombres.")
print("Distance jazz / jazz       :", round(float(np.linalg.norm(vecteurs[0] - vecteurs[1])), 3))
print("Distance jazz / vélos      :", round(float(np.linalg.norm(vecteurs[0] - vecteurs[2])), 3))
print("Plus la distance est petite, plus les deux phrases ont un sens proche.")
