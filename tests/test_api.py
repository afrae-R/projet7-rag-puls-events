"""Tests de l'API avec un FAUX système RAG : sans internet, sans clé Mistral, sans coût.

TestClient joue le rôle d'un client HTTP : il envoie des demandes à l'application sans lancer de serveur.
"""
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from src.api import creer_application

CLE = "cle-de-test-123"


class FausseChaine:
    """Imite la vraie chaîne : mêmes entrées, même forme de sortie, mais aucune requête réseau."""

    def __init__(self, erreur=None):
        self.erreur = erreur
        self.questions = []

    def invoke(self, entree):
        self.questions.append(entree["question"])
        if self.erreur:
            raise self.erreur
        document = Document(page_content="texte", metadata={
            "title_fr": "Concert de jazz", "location_city": "Nice",
            "daterange_fr": "Samedi 5 juin", "canonicalurl": "http://evenement/1",
        })
        return {"documents": [(document, 0.42)], "reponse": "Voici un concert de jazz à Nice."}


def _client(chaine=None, fabrique_en_panne=False, reconstructeur=None):
    appels = {"fabrique": 0, "reconstruction": []}

    def fabrique():
        appels["fabrique"] += 1
        if fabrique_en_panne:
            raise FileNotFoundError("index absent")
        return (chaine or FausseChaine()), 12

    def faux_reconstructeur(actualiser):
        appels["reconstruction"].append(actualiser)
        return {"evenements": 3, "chunks": 12, "donnees_actualisees": actualiser, "duree_secondes": 0.1}

    application = creer_application(fabrique, reconstructeur or faux_reconstructeur)
    return TestClient(application), application, appels


@pytest.fixture
def cle_configuree(monkeypatch):
    monkeypatch.setenv("REBUILD_API_KEY", CLE)


# ------------------------------------------------------------------ /health


def test_health_ok_quand_le_systeme_est_charge():
    with _client()[0] as client:  # « with » déclenche le chargement fait au démarrage
        reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json() == {"statut": "ok", "chunks_indexes": 12}


def test_health_signale_un_index_absent_sans_planter():
    with _client(fabrique_en_panne=True)[0] as client:
        reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json()["statut"] == "index_absent"


# ------------------------------------------------------------------ /ask


def test_ask_renvoie_reponse_et_sources():
    chaine = FausseChaine()
    with _client(chaine)[0] as client:
        reponse = client.post("/ask", json={"question": "  Un concert de jazz à Nice  "})
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["reponse"] == "Voici un concert de jazz à Nice."
    assert corps["sources"] == [{"titre": "Concert de jazz", "ville": "Nice", "date": "Samedi 5 juin",
                                 "lien": "http://evenement/1", "distance": 0.42}]
    assert chaine.questions == ["Un concert de jazz à Nice"]  # les espaces autour sont retirés


@pytest.mark.parametrize("corps", [
    {"question": ""},                 # vide
    {"question": "     "},            # que des espaces
    {},                               # champ absent
    {"question": 123},                # mauvais type
    {"question": "a" * 501},          # trop longue
    {"autre": "chose"},               # mauvais nom de champ
])
def test_ask_refuse_les_demandes_invalides_sans_appeler_le_modele(corps):
    chaine = FausseChaine()
    with _client(chaine)[0] as client:
        reponse = client.post("/ask", json=corps)
    assert reponse.status_code == 422
    assert chaine.questions == []  # aucun appel (donc aucun coût) pour une demande invalide


def test_ask_refuse_un_contenu_qui_n_est_pas_du_json():
    with _client()[0] as client:
        reponse = client.post("/ask", content="bonjour", headers={"Content-Type": "application/json"})
    assert reponse.status_code == 422


def test_ask_sans_index_renvoie_503_avec_un_message_utile():
    with _client(fabrique_en_panne=True)[0] as client:
        reponse = client.post("/ask", json={"question": "Un concert"})
    assert reponse.status_code == 503
    assert "rebuild" in reponse.json()["detail"]


def test_ask_en_cas_d_erreur_interne_ne_revele_pas_le_detail():
    chaine = FausseChaine(erreur=RuntimeError("clé secrète sk-abc123 refusée par le serveur"))
    with _client(chaine)[0] as client:
        reponse = client.post("/ask", json={"question": "Un concert"})
    assert reponse.status_code == 500
    assert "sk-abc123" not in reponse.text and "secrète" not in reponse.text


def test_ask_refuse_la_methode_get():
    with _client()[0] as client:
        assert client.get("/ask").status_code == 405


# ------------------------------------------------------------------ /rebuild


def test_rebuild_est_desactive_si_aucune_cle_n_est_configuree(monkeypatch):
    monkeypatch.delenv("REBUILD_API_KEY", raising=False)
    client, _, appels = _client()
    with client:
        reponse = client.post("/rebuild", headers={"X-API-Key": CLE})
    assert reponse.status_code == 403
    assert appels["reconstruction"] == []


def test_rebuild_refuse_une_cle_absente_ou_fausse(cle_configuree):
    client, _, appels = _client()
    with client:
        assert client.post("/rebuild").status_code == 401
        assert client.post("/rebuild", headers={"X-API-Key": "mauvaise"}).status_code == 401
    assert appels["reconstruction"] == []  # rien n'a été reconstruit


def test_rebuild_avec_la_bonne_cle_reconstruit_et_recharge(cle_configuree):
    client, application, appels = _client()
    with client:
        reponse = client.post("/rebuild", headers={"X-API-Key": CLE})
    assert reponse.status_code == 200
    assert reponse.json() == {"evenements": 3, "chunks": 12, "donnees_actualisees": False, "duree_secondes": 0.1}
    assert appels["reconstruction"] == [False]
    assert appels["fabrique"] == 2  # une fois au démarrage, une fois après la reconstruction


def test_rebuild_transmet_l_option_actualiser_donnees(cle_configuree):
    client, _, appels = _client()
    with client:
        reponse = client.post("/rebuild", headers={"X-API-Key": CLE}, json={"actualiser_donnees": True})
    assert reponse.status_code == 200
    assert appels["reconstruction"] == [True]


def test_rebuild_en_echec_garde_l_ancienne_chaine(cle_configuree):
    def en_panne(actualiser):
        raise ConnectionError("réseau coupé : sk-abc123")

    client, application, appels = _client(reconstructeur=en_panne)
    with client:
        reponse = client.post("/rebuild", headers={"X-API-Key": CLE})
        assert reponse.status_code == 500
        assert "sk-abc123" not in reponse.text
        assert appels["fabrique"] == 1  # pas de rechargement : l'ancienne chaîne reste en place
        assert client.post("/ask", json={"question": "Un concert"}).status_code == 200  # /ask répond toujours


def test_rebuild_refuse_une_deuxieme_reconstruction_simultanee(cle_configuree):
    client, application, appels = _client()
    with client:
        application.state.etat.verrou_reconstruction.acquire()  # on simule une reconstruction déjà en cours
        reponse = client.post("/rebuild", headers={"X-API-Key": CLE})
    assert reponse.status_code == 409
    assert appels["reconstruction"] == []


# ------------------------------------------------------------------ documentation et sécurité


def test_documentation_swagger_et_routes_decrites():
    with _client()[0] as client:
        assert client.get("/docs").status_code == 200
        chemins = client.get("/openapi.json").json()["paths"]
    assert set(chemins) == {"/health", "/metadata", "/ask", "/rebuild"}
    assert "get" in chemins["/health"] and "get" in chemins["/metadata"]
    assert "post" in chemins["/ask"] and "post" in chemins["/rebuild"]


def test_aucune_cle_n_apparait_dans_la_documentation_ni_les_reponses(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "mistral-secret-xyz")
    monkeypatch.setenv("REBUILD_API_KEY", CLE)
    with _client()[0] as client:
        textes = [client.get("/openapi.json").text, client.get("/health").text,
                  client.post("/ask", json={"question": "Un concert"}).text]
    for texte in textes:
        assert "mistral-secret-xyz" not in texte and CLE not in texte


# ------------------------------------------------------------------ /metadata

METADONNEES = {
    "evenements": 1114, "chunks": 1312, "villes": ["Cannes", "Nice"], "nombre_de_villes": 2,
    "periode": {"premier_debut": "2025-12-20", "derniere_fin": "2027-03-01"}, "date_du_jour": "2026-12-22",
    "statuts": {"a_venir": 30, "en_cours": 32, "deja_passes": 1052},
    "modeles": {"embedding": "mistral-embed", "generation": "mistral-small-2603"},
    "decoupage": {"technique": "phrases", "taille_max_caracteres": 1000},
    "fiches_donnees_au_modele": {"a_venir_ou_en_cours": 8, "passes": 5},
    "index_construit_le": "2026-12-22T09:00:00+00:00",
}


def _client_metadonnees(fabrique_metadonnees, chaine_en_panne=False, reconstructeur=None):
    def fabrique():
        if chaine_en_panne:
            raise FileNotFoundError("index absent")
        return FausseChaine(), 12

    application = creer_application(
        fabrique, reconstructeur or (lambda actualiser: {"evenements": 3, "chunks": 12, "donnees_actualisees": actualiser, "duree_secondes": 0.1}),
        fabrique_metadonnees,
    )
    return TestClient(application), application


def test_metadata_decrit_la_base():
    client, _ = _client_metadonnees(lambda: METADONNEES)
    with client:
        reponse = client.get("/metadata")
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["evenements"] == 1114 and corps["chunks"] == 1312
    assert corps["decoupage"] == {"technique": "phrases", "taille_max_caracteres": 1000}
    assert corps["statuts"]["a_venir"] == 30
    assert set(corps) == set(METADONNEES)  # aucune clé en plus ni en moins


def test_metadata_est_publique_comme_health():
    client, _ = _client_metadonnees(lambda: METADONNEES)
    with client:
        assert client.get("/metadata").status_code == 200  # aucune clé demandée


def test_metadata_503_quand_l_index_est_absent():
    client, _ = _client_metadonnees(lambda: METADONNEES, chaine_en_panne=True)
    with client:
        reponse = client.get("/metadata")
    assert reponse.status_code == 503 and "pas prêt" in reponse.json()["detail"]


def test_metadata_503_si_les_metadonnees_n_ont_pas_pu_etre_calculees_mais_ask_reste_disponible():
    def en_panne():
        raise RuntimeError("calcul impossible")

    client, _ = _client_metadonnees(en_panne)
    with client:
        assert client.get("/metadata").status_code == 503
        assert client.post("/ask", json={"question": "Un concert à Nice"}).status_code == 200  # le reste fonctionne


def test_metadata_sans_fabrique_ne_lit_pas_l_index_reel():
    """Avec une fausse chaîne et sans fabrique de métadonnées, on n'ouvre jamais le vrai dossier index_faiss."""
    with _client()[0] as client:
        assert client.get("/metadata").status_code == 503


def test_metadata_recalculee_apres_une_reconstruction(cle_configuree):
    versions = iter([{**METADONNEES, "chunks": 1312}, {**METADONNEES, "chunks": 2000}])
    client, _ = _client_metadonnees(lambda: next(versions))
    with client:
        assert client.get("/metadata").json()["chunks"] == 1312
        assert client.post("/rebuild", headers={"X-API-Key": CLE}).status_code == 200
        assert client.get("/metadata").json()["chunks"] == 2000


def test_la_documentation_swagger_liste_metadata():
    client, _ = _client_metadonnees(lambda: METADONNEES)
    with client:
        chemins = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/ask", "/rebuild", "/metadata"} <= set(chemins)
