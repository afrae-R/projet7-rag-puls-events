"""Étape 5 : reconstruit la base vectorielle (l'index Faiss) en UNE seule commande.

Ce script enchaîne les gestes déjà écrits aux étapes 1 à 3 :
    (option --actualiser) télécharger les évènements -> nettoyer
    découper en chunks -> vectoriser -> indexer

Il est utilisé de deux façons :
    - en ligne de commande :  python -m src.reconstruire            (garde les données déjà téléchargées)
                              python -m src.reconstruire --actualiser   (télécharge de nouveau les évènements)
    - par l'API, quand on appelle la route /rebuild.

Sécurité : le nouvel index est construit dans un sous-dossier temporaire (index_faiss/.nouveau). Il ne remplace
l'ancien QUE s'il est complet et vérifié. Si quelque chose échoue (réseau, clé, quota), l'ancien index
reste en place et continue de fonctionner.
"""
import argparse
import os
import shutil
import sys
import time

import pandas as pd
from dotenv import load_dotenv
from langchain_mistralai import MistralAIEmbeddings

from src.construire_index import DOSSIER_INDEX, charger_documents, construire_index, verifier_index
from src.decouper_evenements import FICHIER_SORTIE as FICHIER_CHUNKS
from src.decouper_evenements import decouper_tous
from src.nettoyer_evenements import FICHIER_SORTIE as FICHIER_PROPRE
from src.nettoyer_evenements import nettoyer
from src.recuperer_evenements import FICHIER_SORTIE as FICHIER_BRUT
from src.recuperer_evenements import recuperer_evenements


DOSSIER_TEMPORAIRE = ".nouveau"  # sous-dossier où le nouvel index est construit avant de remplacer l'ancien


def remplacer_contenu(dossier_temporaire, dossier_cible):
    """Remplace les fichiers de l'index par ceux du nouvel index, fichier par fichier.

    On ne renomme pas le dossier lui-même : dans Docker, ce dossier est « partagé » avec l'ordinateur
    et Linux refuse de le renommer. Le nouvel index est construit DANS un sous-dossier du dossier cible
    (donc sur le même disque) : chaque remplacement est alors un simple changement de nom, instantané.
    """
    os.makedirs(dossier_cible, exist_ok=True)
    for nom in os.listdir(dossier_temporaire):
        os.replace(os.path.join(dossier_temporaire, nom), os.path.join(dossier_cible, nom))
    os.rmdir(dossier_temporaire)


def reconstruire(actualiser=False, embeddings=None, dossier_index=None, afficher=print):
    """Reconstruit l'index et renvoie un petit bilan (dictionnaire).

    actualiser : True = télécharger de nouveau les évènements depuis Open Agenda avant de reconstruire.
    embeddings : l'outil qui transforme un texte en vecteur (Mistral par défaut ; un faux dans les tests).
    afficher   : la fonction qui reçoit les messages d'avancement (print par défaut).
    """
    dossier_index = dossier_index or DOSSIER_INDEX
    debut = time.time()

    if actualiser:
        afficher("Téléchargement des évènements depuis Open Agenda...")
        evenements = recuperer_evenements()
        os.makedirs(os.path.dirname(FICHIER_BRUT) or ".", exist_ok=True)
        pd.DataFrame(evenements).to_csv(FICHIER_BRUT, index=False, encoding="utf-8-sig")
        afficher("Nettoyage...")
        nettoyer(pd.read_csv(FICHIER_BRUT)).to_csv(FICHIER_PROPRE, index=False, encoding="utf-8-sig")
    elif not os.path.isfile(FICHIER_PROPRE):
        raise FileNotFoundError(
            f"Le fichier {FICHIER_PROPRE} n'existe pas : lancez la reconstruction avec actualiser=True."
        )

    afficher("Découpage en chunks...")
    propre = pd.read_csv(FICHIER_PROPRE)
    chunks = decouper_tous(propre)
    chunks.to_csv(FICHIER_CHUNKS, index=False, encoding="utf-8-sig")

    documents = charger_documents(FICHIER_CHUNKS)
    if not documents:
        raise ValueError("Aucun chunk à indexer : l'index existant n'a pas été modifié.")

    afficher("Vectorisation et indexation...")
    embeddings = embeddings or MistralAIEmbeddings(model="mistral-embed")
    base = construire_index(documents, embeddings, afficher=afficher)
    verifier_index(base, len(documents))

    nouveau = os.path.join(dossier_index, DOSSIER_TEMPORAIRE)
    if os.path.isdir(nouveau):
        shutil.rmtree(nouveau)  # reste d'une reconstruction interrompue
    base.save_local(nouveau)    # le dossier cible est créé s'il n'existe pas
    remplacer_contenu(nouveau, dossier_index)

    return {
        "evenements": int(len(propre)),
        "chunks": int(len(documents)),
        "donnees_actualisees": bool(actualiser),
        "duree_secondes": round(time.time() - debut, 1),
    }


def main():
    lecteur = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    lecteur.add_argument("--actualiser", action="store_true",
                         help="télécharger de nouveau les évènements avant de reconstruire")
    arguments = lecteur.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv()
    if not os.getenv("MISTRAL_API_KEY") or os.getenv("MISTRAL_API_KEY") == "votre_cle_api_ici":
        print("La clé Mistral n'est pas renseignée dans le fichier .env.")
        sys.exit(1)

    bilan = reconstruire(actualiser=arguments.actualiser)
    print(f"\nTerminé : {bilan['evenements']} évènements, {bilan['chunks']} chunks, {bilan['duree_secondes']} secondes")


if __name__ == "__main__":
    main()
