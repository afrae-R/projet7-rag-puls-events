"""Compte les évènements récents (moins d'un an) des Alpes-Maritimes.

Ce script ne modifie rien : il pose des questions à l'API et affiche les réponses.
"""
import sys
from datetime import date, timedelta

import requests

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

URL = (
    "https://public.opendatasoft.com/api/explore/v2.1/catalog/"
    "datasets/evenements-publics-openagenda/records"
)

# Date d'il y a un an, calculée automatiquement à partir d'aujourd'hui
limite = (date.today() - timedelta(days=365)).isoformat()
print("Date limite (il y a un an) :", limite)


def demander(filtre, nb=0, champs=None):
    """Envoie une question à l'API et renvoie la réponse sous forme de dictionnaire."""
    parametres = {"where": filtre, "limit": nb}
    if champs:
        parametres["select"] = champs
    reponse = requests.get(URL, params=parametres, timeout=60)
    reponse.raise_for_status()
    return reponse.json()


# 1) Alpes-Maritimes, évènements qui se terminent après la date limite
filtre_06 = f"location_department = 'Alpes-Maritimes' AND lastdate_end >= date'{limite}'"
r1 = demander(filtre_06, nb=3, champs="title_fr, location_city, firstdate_begin, lastdate_end")
print("\n1) Alpes-Maritimes, évènements récents ou à venir :", r1["total_count"])
for ev in r1["results"]:
    print("  -", ev["title_fr"], "|", ev["location_city"], "|", ev["firstdate_begin"], "->", ev["lastdate_end"])

# 2) Toute la France, évènements récents SANS département
filtre_vide = f"location_department is null AND lastdate_end >= date'{limite}'"
r2 = demander(filtre_vide)
print("\n2) France entière, récents SANS département :", r2["total_count"])

# 3) Toute la France, évènements récents (tous départements), pour comparer
r3 = demander(f"lastdate_end >= date'{limite}'")
print("3) France entière, récents (total) :", r3["total_count"])
