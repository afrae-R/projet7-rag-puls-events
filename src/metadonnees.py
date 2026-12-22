"""Étape 5 (suite) : les « métadonnées » de la base, exposées par la route /metadata de l'API.

Un service métier qui utilise l'API a besoin de savoir ce que le système connaît avant de lui poser des
questions : combien d'évènements, quelles villes, quelle période, quand la base a été construite, avec
quels modèles. Cette information est calculée à partir de l'index Faiss, sans aucun appel à Mistral.
"""
import os
import re
from datetime import datetime, timezone

from src.decouper_evenements import TAILLE_PRODUCTION, TECHNIQUE_PRODUCTION
from src.rag import EVENEMENTS_A_VENIR, EVENEMENTS_PASSES, MODELE_LLM, statut_evenement
from src.rechercher import aujourdhui_a_paris, date_a_paris, nom_de_ville, villes_de_la_base

MODELE_EMBEDDING = "mistral-embed"


def _date_construction(dossier_index):
    """Date (UTC, ISO 8601) de la dernière écriture du fichier d'index, ou None s'il est introuvable."""
    chemin = os.path.join(dossier_index, "index.faiss") if dossier_index else None
    if not chemin or not os.path.isfile(chemin):
        return None
    return datetime.fromtimestamp(os.path.getmtime(chemin), tz=timezone.utc).replace(microsecond=0).isoformat()


def villes_distinctes(villes):
    """Une seule écriture par ville : « ANTIBES », « Antibes » et « Antibes (Alpes-Maritimes) » comptent pour une.

    Les données écrivent parfois la même ville de plusieurs façons. On regroupe par nom normalisé (sans accents,
    majuscules ni parenthèses, comme le fait la recherche) et on affiche la plus lisible : sans parenthèses, et
    en minuscules avec majuscule initiale plutôt qu'en capitales.
    """
    groupes = {}
    for ville in villes:
        propre = re.sub(r"\s*\(.*?\)", "", str(ville)).strip()
        groupes.setdefault(nom_de_ville(ville), []).append(propre)
    return sorted(
        (min(formes, key=lambda f: (f.isupper(), f)) if any(not f.isupper() for f in formes) else formes[0].title()
         for formes in groupes.values()),
        key=lambda nom: nom_de_ville(nom),
    )


def calculer_metadonnees(base, aujourdhui=None, dossier_index=None):
    """Résume le contenu d'un index Faiss. `aujourdhui` (AAAA-MM-JJ) sert à compter les évènements à venir."""
    aujourdhui = aujourdhui or aujourdhui_a_paris()
    documents = list(base.docstore._dict.values())

    # Un évènement peut avoir plusieurs chunks : on le compte une seule fois (identifiant « uid »).
    evenements = {}
    for document in documents:
        evenements.setdefault(str(document.metadata.get("uid")), document.metadata)

    debuts = [d for d in (date_a_paris(m.get("firstdate_begin")) for m in evenements.values()) if d]
    fins = [d for d in (date_a_paris(m.get("lastdate_end")) for m in evenements.values()) if d]

    statuts = {"a_venir": 0, "en_cours": 0, "deja_passes": 0}
    cles = {"à venir": "a_venir", "en cours": "en_cours", "déjà passé": "deja_passes"}
    for metadonnees in evenements.values():
        debut, fin = date_a_paris(metadonnees.get("firstdate_begin")), date_a_paris(metadonnees.get("lastdate_end"))
        if debut and fin:
            statuts[cles[statut_evenement(debut, fin, aujourdhui)]] += 1

    villes = villes_distinctes(villes_de_la_base(base))
    return {
        "evenements": len(evenements),
        "chunks": len(documents),
        "villes": villes,
        "nombre_de_villes": len(villes),
        "periode": {"premier_debut": min(debuts) if debuts else None, "derniere_fin": max(fins) if fins else None},
        "date_du_jour": aujourdhui,
        "statuts": statuts,
        "modeles": {"embedding": MODELE_EMBEDDING, "generation": MODELE_LLM},
        "decoupage": {"technique": TECHNIQUE_PRODUCTION, "taille_max_caracteres": TAILLE_PRODUCTION},
        "fiches_donnees_au_modele": {"a_venir_ou_en_cours": EVENEMENTS_A_VENIR, "passes": EVENEMENTS_PASSES},
        "index_construit_le": _date_construction(dossier_index),
    }
