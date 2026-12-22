"""Tests de la construction de l'index. On utilise de faux embeddings : pas d'internet, pas de coût."""
import pandas as pd
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from src import construire_index as ci


@pytest.fixture
def fichier_chunks(tmp_path):
    lignes = []
    for i in range(5):
        ligne = {nom: f"valeur-{nom}-{i}" for nom in ci.METADONNEES}
        ligne["numero_chunk"] = 0
        ligne["uid"] = i
        ligne["location_city"] = None if i == 4 else "Nice"
        ligne["texte"] = f"Texte de l'évènement numéro {i}"
        lignes.append(ligne)
    chemin = tmp_path / "chunks.csv"
    pd.DataFrame(lignes).to_csv(chemin, index=False)
    return chemin


def test_charger_documents_garde_texte_et_metadonnees(fichier_chunks):
    documents = ci.charger_documents(fichier_chunks)
    assert len(documents) == 5
    assert documents[2].page_content == "Texte de l'évènement numéro 2"
    assert documents[2].metadata["uid"] == 2
    assert documents[4].metadata["location_city"] is None  # case vide gardée comme vide


def test_construire_index_indexe_tout_par_lots(fichier_chunks):
    documents = ci.charger_documents(fichier_chunks)
    base = ci.construire_index(documents, DeterministicFakeEmbedding(size=16), taille_lot=2, afficher=lambda _: None)
    assert base.index.ntotal == 5
    assert base.index.d == 16
    ci.verifier_index(base, 5)  # ne doit pas lever d'erreur


def test_verifier_index_detecte_un_manque(fichier_chunks):
    documents = ci.charger_documents(fichier_chunks)
    base = ci.construire_index(documents, DeterministicFakeEmbedding(size=16), afficher=lambda _: None)
    with pytest.raises(ValueError):
        ci.verifier_index(base, 6)


def test_recherche_retrouve_le_bon_chunk_avec_ses_metadonnees(fichier_chunks):
    documents = ci.charger_documents(fichier_chunks)
    embeddings = DeterministicFakeEmbedding(size=16)
    base = ci.construire_index(documents, embeddings, afficher=lambda _: None)
    # Avec de faux embeddings, un texte identique donne un vecteur identique : il doit arriver en tête
    resultat = base.similarity_search("Texte de l'évènement numéro 3", k=1)[0]
    assert resultat.page_content == "Texte de l'évènement numéro 3"
    assert resultat.metadata["uid"] == 3


def test_sauvegarde_et_rechargement(fichier_chunks, tmp_path):
    from langchain_community.vectorstores import FAISS
    documents = ci.charger_documents(fichier_chunks)
    embeddings = DeterministicFakeEmbedding(size=16)
    base = ci.construire_index(documents, embeddings, afficher=lambda _: None)
    base.save_local(str(tmp_path / "idx"))
    rechargee = FAISS.load_local(str(tmp_path / "idx"), embeddings, allow_dangerous_deserialization=True)
    assert rechargee.index.ntotal == 5
