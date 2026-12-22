"""Étape 3, gestes 2 et 3 : « Vectoriser » puis « Indexer ».

Lit  : data/chunks_alpes_maritimes.csv
Écrit: index_faiss/ (la base vectorielle : vecteurs + textes + métadonnées)

Usage :
    python src/construire_index.py --limite 20   # essai sur 20 chunks (coût quasi nul)
    python src/construire_index.py               # construction complète
"""
import argparse
import os
import sys
import time

import pandas as pd
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_mistralai import MistralAIEmbeddings

FICHIER_CHUNKS = os.path.join("data", "chunks_alpes_maritimes.csv")
DOSSIER_INDEX = "index_faiss"
DOSSIER_INDEX_ESSAI = "index_faiss_essai"
TAILLE_LOT = 100  # nombre de chunks envoyés à Mistral à chaque fois

# Informations gardées avec chaque vecteur (« métadonnées »)
METADONNEES = [
    "chunk_id", "numero_chunk", "uid", "title_fr", "canonicalurl",
    "daterange_fr", "firstdate_begin", "lastdate_end", "location_name", "location_city",
]


def documents_depuis_tableau(tableau):
    """Transforme chaque ligne d'un tableau de chunks en « Document » LangChain."""
    documents = []
    for ligne in tableau.to_dict("records"):
        metadonnees = {nom: (None if pd.isna(ligne[nom]) else ligne[nom]) for nom in METADONNEES}
        documents.append(Document(page_content=ligne["texte"], metadata=metadonnees))
    return documents


def charger_documents(chemin=FICHIER_CHUNKS):
    """Lit le fichier de chunks et le transforme en « Documents » LangChain."""
    return documents_depuis_tableau(pd.read_csv(chemin))


def construire_index(documents, embeddings, taille_lot=TAILLE_LOT, afficher=print):
    """Vectorise les documents par lots et les range dans un index Faiss."""
    base = None
    for debut in range(0, len(documents), taille_lot):
        lot = documents[debut:debut + taille_lot]
        if base is None:
            base = FAISS.from_documents(lot, embeddings)  # crée l'index avec le premier lot
        else:
            base.add_documents(lot)                      # ajoute les lots suivants
        afficher(f"  {min(debut + taille_lot, len(documents))} / {len(documents)} chunks indexés")
    return base


def verifier_index(base, nombre_attendu):
    """Vérifie que tous les chunks sont bien dans l'index et dans le dictionnaire des textes."""
    dans_index = base.index.ntotal
    dans_textes = len(base.docstore._dict)
    if dans_index != nombre_attendu or dans_textes != nombre_attendu:
        raise ValueError(
            f"Attendu {nombre_attendu} chunks ; index : {dans_index} ; textes : {dans_textes}."
        )


def main():
    lecteur = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    lecteur.add_argument("--limite", type=int, default=None, help="ne traiter que les N premiers chunks (essai)")
    arguments = lecteur.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv()
    if not os.getenv("MISTRAL_API_KEY") or os.getenv("MISTRAL_API_KEY") == "votre_cle_api_ici":
        print("La clé Mistral n'est pas renseignée dans le fichier .env.")
        sys.exit(1)

    documents = charger_documents()
    dossier = DOSSIER_INDEX
    if arguments.limite:
        documents = documents[:arguments.limite]
        dossier = DOSSIER_INDEX_ESSAI
    print(f"{len(documents)} chunks à vectoriser")

    debut = time.time()
    base = construire_index(documents, MistralAIEmbeddings(model="mistral-embed"))
    verifier_index(base, len(documents))
    base.save_local(dossier)

    print(f"\nTerminé en {time.time() - debut:.0f} secondes")
    print(f"Type d'index : {type(base.index).__name__} | dimension : {base.index.d} | vecteurs : {base.index.ntotal}")
    print("Index enregistré dans le dossier :", dossier)


if __name__ == "__main__":
    main()
