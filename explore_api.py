"""Exploration de l'API Open Agenda : on regarde à quoi ressemblent les données.

Ce script ne modifie rien. Il pose une question à l'API et affiche la réponse.
"""
import sys

import requests

# Pour que les accents s'affichent correctement dans le terminal Windows
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

URL = (
    "https://public.opendatasoft.com/api/explore/v2.1/catalog/"
    "datasets/evenements-publics-openagenda/records"
)

# On ne demande que 3 évènements : on veut juste observer la structure
parametres = {"limit": 3}

reponse = requests.get(URL, params=parametres, timeout=30)
reponse.raise_for_status()  # s'arrête avec une erreur claire si l'API répond mal
donnees = reponse.json()

print("Nombre total d'évènements dans la base :", donnees.get("total_count"))

resultats = donnees["results"]
premier = resultats[0]

print("\nColonnes disponibles :")
for nom in premier:
    print("-", nom)

print("\nExemple (premier évènement) :")
for nom, valeur in premier.items():
    print(nom, ":", str(valeur)[:100])
