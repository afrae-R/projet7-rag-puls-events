"""Tests du calcul des métadonnées de la base (route /metadata). Faux vecteurs, sans internet."""
import os

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from src.metadonnees import calculer_metadonnees, villes_distinctes


def _doc(uid, ville, debut, fin, numero=0):
    return Document(page_content=f"Texte {uid}-{numero}", metadata={
        "uid": uid, "title_fr": f"Évènement {uid}", "location_city": ville,
        "firstdate_begin": debut, "lastdate_end": fin,
    })


def _base():
    documents = [
        _doc(1, "Nice", "2026-01-10 10:00:00+00:00", "2026-01-10 12:00:00+00:00"),            # passé
        _doc(2, "Grasse", "2026-12-01 10:00:00+00:00", "2027-01-15 12:00:00+00:00"),          # en cours le 2026-12-20
        _doc(2, "Grasse", "2026-12-01 10:00:00+00:00", "2027-01-15 12:00:00+00:00", numero=1),  # 2e chunk du même évènement
        _doc(3, "Cannes", "2027-03-05 18:00:00+00:00", "2027-03-05 20:00:00+00:00"),          # à venir
        _doc(4, "Alpes-Maritimes", "2027-04-01 10:00:00+00:00", "2027-04-02 10:00:00+00:00"),  # « ville » = département : ignoré
    ]
    return FAISS.from_documents(documents, DeterministicFakeEmbedding(size=8))


def test_un_evenement_a_plusieurs_chunks_est_compte_une_seule_fois():
    meta = calculer_metadonnees(_base(), aujourdhui="2026-12-20")
    assert meta["evenements"] == 4
    assert meta["chunks"] == 5


def test_villes_sans_le_departement():
    meta = calculer_metadonnees(_base(), aujourdhui="2026-12-20")
    assert meta["villes"] == ["Cannes", "Grasse", "Nice"]
    assert meta["nombre_de_villes"] == 3


def test_periode_couverte():
    meta = calculer_metadonnees(_base(), aujourdhui="2026-12-20")
    assert meta["periode"] == {"premier_debut": "2026-01-10", "derniere_fin": "2027-04-02"}


def test_statuts_calcules_par_le_code_selon_la_date_du_jour():
    meta = calculer_metadonnees(_base(), aujourdhui="2026-12-20")
    assert meta["statuts"] == {"a_venir": 2, "en_cours": 1, "deja_passes": 1}
    assert meta["date_du_jour"] == "2026-12-20"
    plus_tard = calculer_metadonnees(_base(), aujourdhui="2028-01-01")
    assert plus_tard["statuts"] == {"a_venir": 0, "en_cours": 0, "deja_passes": 4}


def test_modeles_decoupage_et_nombre_de_fiches_viennent_de_la_configuration():
    meta = calculer_metadonnees(_base(), aujourdhui="2026-12-20")
    assert meta["modeles"] == {"embedding": "mistral-embed", "generation": "mistral-small-2603"}
    assert meta["decoupage"] == {"technique": "phrases", "taille_max_caracteres": 1000}
    assert meta["fiches_donnees_au_modele"] == {"a_venir_ou_en_cours": 8, "passes": 5}


def test_date_de_construction_lue_sur_le_fichier_d_index(tmp_path):
    base = _base()
    base.save_local(str(tmp_path))
    meta = calculer_metadonnees(base, aujourdhui="2026-12-20", dossier_index=str(tmp_path))
    assert meta["index_construit_le"] is not None and meta["index_construit_le"].endswith("+00:00")
    assert os.path.isfile(tmp_path / "index.faiss")


def test_date_de_construction_inconnue_si_le_fichier_est_absent(tmp_path):
    meta = calculer_metadonnees(_base(), aujourdhui="2026-12-20", dossier_index=str(tmp_path / "inexistant"))
    assert meta["index_construit_le"] is None
    assert calculer_metadonnees(_base(), aujourdhui="2026-12-20")["index_construit_le"] is None


def test_dates_invalides_ou_absentes_ne_font_pas_planter_le_calcul():
    base = FAISS.from_documents([
        Document(page_content="a", metadata={"uid": 1, "location_city": "Nice", "firstdate_begin": None, "lastdate_end": ""}),
    ], DeterministicFakeEmbedding(size=8))
    meta = calculer_metadonnees(base, aujourdhui="2026-12-20")
    assert meta["evenements"] == 1
    assert meta["periode"] == {"premier_debut": None, "derniere_fin": None}
    assert meta["statuts"] == {"a_venir": 0, "en_cours": 0, "deja_passes": 0}


def test_villes_ecrites_de_plusieurs_facons_ne_comptent_qu_une_fois():
    assert villes_distinctes(["ANTIBES", "Antibes", "Aiglun (Alpes-Maritimes)", "Aiglun", "Saint-Jeannet (Alpes-Maritimes)"]) == [
        "Aiglun", "Antibes", "Saint-Jeannet"]


def test_ville_ecrite_seulement_en_capitales_est_affichee_avec_une_majuscule_initiale():
    assert villes_distinctes(["GRASSE"]) == ["Grasse"]


def test_villes_distinctes_liste_vide():
    assert villes_distinctes([]) == []


def test_metadonnees_regroupent_les_ecritures_d_une_meme_ville():
    base = FAISS.from_documents([
        _doc(1, "NICE", "2026-12-01 10:00:00+00:00", "2026-12-02 10:00:00+00:00"),
        _doc(2, "Nice", "2026-12-03 10:00:00+00:00", "2026-12-04 10:00:00+00:00"),
        _doc(3, "Grasse (Alpes-Maritimes)", "2026-12-05 10:00:00+00:00", "2026-12-06 10:00:00+00:00"),
    ], DeterministicFakeEmbedding(size=8))
    meta = calculer_metadonnees(base, aujourdhui="2026-12-20")
    assert meta["villes"] == ["Grasse", "Nice"] and meta["nombre_de_villes"] == 2
