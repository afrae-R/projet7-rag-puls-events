"""Compte le nombre d'évènements par département dans Open Agenda.

But : voir comment s'écrit exactement 'Alpes-Maritimes' et combien de lignes
ont un département vide (None). Ce script ne modifie rien.
"""
import sys

import requests

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

URL = (
    "https://public.opendatasoft.com/api/explore/v2.1/catalog/"
    "datasets/evenements-publics-openagenda/records"
)

parametres = {
    "select": "location_department, count(*) as nb",
    "group_by": "location_department",
    "order_by": "nb desc",
    "limit": 100,
}

reponse = requests.get(URL, params=parametres, timeout=60)
reponse.raise_for_status()
lignes = reponse.json()["results"]

print("Nombre de valeurs différentes :", len(lignes))
print()
for ligne in lignes:
    # repr() affiche les guillemets : on voit si la valeur est None ou un texte
    print(repr(ligne["location_department"]), ":", ligne["nb"])
