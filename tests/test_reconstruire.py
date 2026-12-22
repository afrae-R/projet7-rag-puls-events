"""Tests de la reconstruction de l'index, avec de faux embeddings : sans internet, sans coût."""
import os

import pandas as pd
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from src import reconstruire as rec


def _evenements(nombre):
    return pd.DataFrame([{
        "uid": i, "title_fr": f"Concert {i}", "canonicalurl": f"http://x/{i}", "daterange_fr": "Samedi 5 juin",
        "firstdate_begin": "2026-06-05", "lastdate_end": "2026-06-05",
        "location_name": "Théâtre", "location_city": "Nice",
        "description": "Un concert.", "mots_cles": "musique", "conditions_fr": "Gratuit",
    } for i in range(nombre)])


@pytest.fixture
def dossier_de_travail(tmp_path, monkeypatch):
    """Redirige tous les fichiers du script vers un dossier temporaire : le vrai projet n'est jamais touché."""
    propre = tmp_path / "propre.csv"
    monkeypatch.setattr(rec, "FICHIER_PROPRE", str(propre))
    monkeypatch.setattr(rec, "FICHIER_CHUNKS", str(tmp_path / "chunks.csv"))
    _evenements(4).to_csv(propre, index=False)
    return tmp_path


def test_reconstruire_cree_un_index_complet_et_renvoie_un_bilan(dossier_de_travail):
    dossier_index = str(dossier_de_travail / "index")
    bilan = rec.reconstruire(embeddings=DeterministicFakeEmbedding(size=8), dossier_index=dossier_index,
                             afficher=lambda *_: None)
    assert bilan["evenements"] == 4 and bilan["chunks"] == 4 and bilan["donnees_actualisees"] is False
    assert os.path.isfile(os.path.join(dossier_index, "index.faiss"))
    assert sorted(os.listdir(dossier_index)) == ["index.faiss", "index.pkl"]
    assert not os.path.exists(os.path.join(dossier_index, rec.DOSSIER_TEMPORAIRE))  # rien ne traîne


def test_reconstruire_remplace_un_index_existant(dossier_de_travail):
    dossier_index = str(dossier_de_travail / "index")
    faux = DeterministicFakeEmbedding(size=8)
    rec.reconstruire(embeddings=faux, dossier_index=dossier_index, afficher=lambda *_: None)
    _evenements(7).to_csv(dossier_de_travail / "propre.csv", index=False)  # les données ont changé
    bilan = rec.reconstruire(embeddings=faux, dossier_index=dossier_index, afficher=lambda *_: None)
    assert bilan["chunks"] == 7
    from langchain_community.vectorstores import FAISS
    base = FAISS.load_local(dossier_index, faux, allow_dangerous_deserialization=True)
    assert base.index.ntotal == 7


def test_reconstruire_fonctionne_dans_un_dossier_existant_non_vide(dossier_de_travail):
    """Comme dans Docker : le dossier de l'index existe déjà (dossier partagé), il ne doit pas être renommé."""
    dossier_index = dossier_de_travail / "index"
    dossier_index.mkdir()
    (dossier_index / "autre_fichier.txt").write_text("à ne pas toucher")
    rec.reconstruire(embeddings=DeterministicFakeEmbedding(size=8), dossier_index=str(dossier_index),
                     afficher=lambda *_: None)
    assert (dossier_index / "index.faiss").is_file() and (dossier_index / "index.pkl").is_file()
    assert (dossier_index / "autre_fichier.txt").read_text() == "à ne pas toucher"


def test_un_echec_laisse_l_ancien_index_intact(dossier_de_travail):
    dossier_index = str(dossier_de_travail / "index")
    faux = DeterministicFakeEmbedding(size=8)
    rec.reconstruire(embeddings=faux, dossier_index=dossier_index, afficher=lambda *_: None)

    class EmbeddingsEnPanne:
        def embed_documents(self, textes):
            raise ConnectionError("réseau coupé")

        def embed_query(self, texte):
            raise ConnectionError("réseau coupé")

    with pytest.raises(ConnectionError):
        rec.reconstruire(embeddings=EmbeddingsEnPanne(), dossier_index=dossier_index, afficher=lambda *_: None)

    from langchain_community.vectorstores import FAISS
    base = FAISS.load_local(dossier_index, faux, allow_dangerous_deserialization=True)
    assert base.index.ntotal == 4  # l'ancien index est toujours là et utilisable


def test_donnees_absentes_sans_actualiser_donne_un_message_clair(tmp_path, monkeypatch):
    monkeypatch.setattr(rec, "FICHIER_PROPRE", str(tmp_path / "absent.csv"))
    with pytest.raises(FileNotFoundError, match="actualiser"):
        rec.reconstruire(embeddings=DeterministicFakeEmbedding(size=8), dossier_index=str(tmp_path / "i"))


def test_actualiser_telecharge_nettoie_puis_reconstruit(dossier_de_travail, monkeypatch):
    """Avec actualiser=True : le téléchargement et le nettoyage sont appelés (ici remplacés par de faux)."""
    appels = []
    monkeypatch.setattr(rec, "FICHIER_BRUT", str(dossier_de_travail / "brut.csv"))
    monkeypatch.setattr(rec, "recuperer_evenements", lambda: appels.append("telechargement") or _evenements(2).to_dict("records"))
    monkeypatch.setattr(rec, "nettoyer", lambda brut: appels.append("nettoyage") or brut)
    bilan = rec.reconstruire(actualiser=True, embeddings=DeterministicFakeEmbedding(size=8),
                             dossier_index=str(dossier_de_travail / "index"), afficher=lambda *_: None)
    assert appels == ["telechargement", "nettoyage"]
    assert bilan["donnees_actualisees"] is True and bilan["chunks"] == 2
