"""Étape 3, geste 1 « Découper » : coupe les évènements en morceaux (chunks).

Lit  : data/evenements_alpes_maritimes_propre.csv
Écrit: data/chunks_alpes_maritimes.csv

Règle retenue : découpage PAR PHRASES, morceaux de 1 000 caractères au plus (variante P_1000 de la
comparaison des découpages, voir comparer_decoupages.py et techniques_decoupage.py). La description d'un
évènement est séparée en phrases entières, puis les phrases voisines sont regroupées jusqu'à 1 000 caractères.
Une phrase n'est jamais coupée. Un évènement court reste donc en un seul chunk ; un évènement long en donne
plusieurs.

Chaque chunk reprend un petit en-tête (titre, dates, lieu) pour dire de quel évènement il parle. Les
mots-clés et les conditions sont ajoutés une seule fois, dans le premier chunk.

La fonction creer_decoupeur (technique récursive de LangChain, utilisée par les variantes A, B et C et, avec une
taille énorme, par la variante D « un évènement = un chunk ») reste disponible pour les comparaisons.
"""
import os
import re

import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter

FICHIER_ENTREE = os.path.join("data", "evenements_alpes_maritimes_propre.csv")
FICHIER_SORTIE = os.path.join("data", "chunks_alpes_maritimes.csv")

# Réglages par défaut de creer_decoupeur (technique récursive). Avec cette taille énorme, aucun évènement n'est coupé
# (la variante D de la comparaison). Pour couper, passer une taille plus petite à creer_decoupeur.
TAILLE_CHUNK = 100_000   # taille maximale d'un morceau de description, en caractères
CHEVAUCHEMENT = 0        # caractères répétés entre deux morceaux voisins (inutile si rien n'est coupé)

# Découpage de PRODUCTION : par phrases, 1 000 caractères au plus (variante P_1000).
TECHNIQUE_PRODUCTION = "phrases"
TAILLE_PRODUCTION = 1000

# Informations gardées avec chaque chunk, pour retrouver l'évènement d'origine
METADONNEES = [
    "uid", "title_fr", "canonicalurl", "daterange_fr", "firstdate_begin",
    "lastdate_end", "location_name", "location_city",
]


def creer_decoupeur(taille=TAILLE_CHUNK, chevauchement=CHEVAUCHEMENT):
    """Crée l'outil qui coupe un texte : d'abord aux paragraphes, puis aux phrases, puis aux mots."""
    return RecursiveCharacterTextSplitter(
        chunk_size=taille,
        chunk_overlap=chevauchement,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",  # le point reste collé à la fin de sa phrase
    )


def creer_decoupeur_production():
    """Le découpeur utilisé pour construire l'index de production (phrases entières, 1 000 caractères)."""
    # Import ici : techniques_decoupage importe lui-même ce fichier, un import en haut formerait une boucle.
    from src.techniques_decoupage import creer_decoupeur_technique
    return creer_decoupeur_technique(TECHNIQUE_PRODUCTION, TAILLE_PRODUCTION)


def _vide(valeur):
    return pd.isna(valeur) or str(valeur).strip() == ""


def construire_entete(ligne):
    """Petit en-tête repris dans chaque chunk : titre, dates, lieu."""
    lieu = ", ".join(str(p) for p in [ligne["location_name"], ligne["location_city"]] if not _vide(p))
    return f"Titre : {ligne['title_fr']}\nDates : {ligne['daterange_fr']}\nLieu : {lieu}"


def decouper_evenement(ligne, decoupeur):
    """Renvoie la liste des chunks d'un évènement (chaque chunk est un dictionnaire)."""
    entete = construire_entete(ligne)
    description = "" if _vide(ligne["description"]) else str(ligne["description"])
    if not re.search(r"\w", description):  # description sans aucune lettre ni chiffre (par exemple « . »)
        description = ""
    morceaux = decoupeur.split_text(description) or [""]

    chunks = []
    for numero, morceau in enumerate(morceaux):
        parties = [entete]
        if morceau:
            parties.append(f"Description : {morceau}")
        if numero == 0:  # mots-clés et conditions : une seule fois, dans le premier chunk
            if not _vide(ligne["mots_cles"]):
                parties.append(f"Mots-clés : {ligne['mots_cles']}")
            if not _vide(ligne["conditions_fr"]):
                parties.append(f"Conditions : {ligne['conditions_fr']}")
        chunk = {"chunk_id": f"{ligne['uid']}-{numero}", "numero_chunk": numero, "texte": "\n".join(parties)}
        for nom in METADONNEES:
            chunk[nom] = ligne[nom]
        chunks.append(chunk)
    return chunks


def decouper_tous(propre, decoupeur=None):
    """Découpe tous les évènements et renvoie un tableau d'une ligne par chunk."""
    if decoupeur is None:
        decoupeur = creer_decoupeur_production()
    chunks = []
    for _, ligne in propre.iterrows():
        chunks.extend(decouper_evenement(ligne, decoupeur))
    return pd.DataFrame(chunks)


def main():
    propre = pd.read_csv(FICHIER_ENTREE)
    chunks = decouper_tous(propre)
    chunks.to_csv(FICHIER_SORTIE, index=False, encoding="utf-8-sig")

    longueurs = chunks["texte"].str.len()
    print(f"{len(propre)} évènements -> {len(chunks)} chunks")
    print(f"Évènements découpés en plusieurs chunks : {(chunks['numero_chunk'] > 0).groupby(chunks['uid']).any().sum()}")
    print(f"Longueur des chunks : min {longueurs.min()}, médiane {int(longueurs.median())}, max {longueurs.max()} caractères")
    print("Écrit :", FICHIER_SORTIE)


if __name__ == "__main__":
    main()
