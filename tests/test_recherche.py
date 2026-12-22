"""Tests de la recherche (avec de faux embeddings : sans internet, sans coût)."""
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from src import construire_index as ci
from src import rechercher as rc


def _base(tmp_path):
    documents = [
        Document(page_content=f"Évènement {i}", metadata={nom: f"{nom}-{i}" for nom in ci.METADONNEES})
        for i in range(6)
    ]
    embeddings = DeterministicFakeEmbedding(size=16)
    base = ci.construire_index(documents, embeddings, afficher=lambda _: None)
    base.save_local(str(tmp_path / "idx"))
    return embeddings, str(tmp_path / "idx")


def test_charger_index_puis_rechercher(tmp_path):
    embeddings, dossier = _base(tmp_path)
    base = rc.charger_index(dossier, embeddings)
    resultats = rc.rechercher(base, "Évènement 4", k=3)
    assert len(resultats) == 3
    document, distance = resultats[0]
    assert document.page_content == "Évènement 4"  # le texte identique arrive en premier
    assert distance < 1e-3                          # et sa distance est quasi nulle
    assert resultats[0][1] <= resultats[1][1] <= resultats[2][1]  # classés du plus proche au plus loin


def test_rechercher_ne_renvoie_qu_un_chunk_par_evenement(tmp_path):
    # Trois chunks du même évènement (uid 1) et deux autres évènements
    documents = [
        Document(page_content=f"Exposition à Menton partie {i}", metadata={"uid": 1})
        for i in range(3)
    ] + [
        Document(page_content="Concert de jazz", metadata={"uid": 2}),
        Document(page_content="Atelier de cuisine", metadata={"uid": 3}),
    ]
    embeddings = DeterministicFakeEmbedding(size=16)
    from langchain_community.vectorstores import FAISS
    base = FAISS.from_documents(documents, embeddings)
    resultats = rc.rechercher(base, "Exposition à Menton partie 0", k=3)
    uids = [document.metadata["uid"] for document, _ in resultats]
    assert len(uids) == len(set(uids)) == 3  # trois évènements différents
    assert uids[0] == 1


def test_rechercher_avec_priorite_met_les_evenements_a_venir_en_premier():
    from langchain_community.vectorstores import FAISS
    documents = [
        Document(page_content=f"Évènement passé {i}", metadata={"uid": i, "lastdate_end": "2026-06-05 20:00:00+00:00"})
        for i in range(4)
    ] + [
        Document(page_content=f"Évènement futur {i}", metadata={"uid": 10 + i, "lastdate_end": "2027-03-01 20:00:00+00:00"})
        for i in range(4)
    ]
    base = FAISS.from_documents(documents, DeterministicFakeEmbedding(size=16))
    # La question est identique à un évènement PASSÉ : sans priorité, il arriverait en tête.
    resultats = rc.rechercher_avec_priorite(base, "Évènement passé 0", aujourdhui="2026-12-12", k_futurs=2, k_passes=2)
    fins = [document.metadata["lastdate_end"][:10] for document, _ in resultats]
    assert fins == ["2027-03-01", "2027-03-01", "2026-06-05", "2026-06-05"]  # 2 à venir, puis 2 passés
    assert resultats[2][0].page_content == "Évènement passé 0"                # le meilleur passé reste le plus proche


def test_rechercher_avec_priorite_sans_evenement_a_venir():
    from langchain_community.vectorstores import FAISS
    documents = [
        Document(page_content=f"Évènement passé {i}", metadata={"uid": i, "lastdate_end": "2026-06-05 20:00:00+00:00"})
        for i in range(3)
    ]
    base = FAISS.from_documents(documents, DeterministicFakeEmbedding(size=16))
    resultats = rc.rechercher_avec_priorite(base, "Évènement passé 1", aujourdhui="2026-12-12", k_futurs=2, k_passes=2)
    assert len(resultats) == 2  # aucun à venir : seulement des passés, sans erreur


# ---------- filtre par ville ----------
def test_detecter_villes_ignore_accents_et_majuscules():
    villes = ["Nice", "Cagnes-sur-Mer", "Le Cannet", "Cannes"]
    assert rc.detecter_villes("un concert à NICE", villes) == ["Nice"]
    assert rc.detecter_villes("sortie a cagnes sur mer", villes) == ["Cagnes-sur-Mer"]


def test_detecter_villes_exige_le_mot_entier():
    assert rc.detecter_villes("une nicée de chatons", ["Nice"]) == []
    assert rc.detecter_villes("a venice", ["Nice"]) == []


def test_detecter_villes_ne_confond_pas_cannes_et_le_cannet():
    villes = ["Cannes", "Le Cannet"]
    assert rc.detecter_villes("expo au Cannet", villes) == ["Le Cannet"]
    assert rc.detecter_villes("expo à Cannes", villes) == ["Cannes"]


def test_detecter_villes_ne_devine_pas_une_faute_d_orthographe():
    assert rc.detecter_villes("que faire a grase", ["Grasse"]) == []


def test_detecter_villes_renvoie_plusieurs_villes_si_la_question_en_cite_plusieurs():
    assert sorted(rc.detecter_villes("à Nice ou à Antibes ?", ["Nice", "Antibes", "Menton"])) == ["Antibes", "Nice"]


def _base_villes():
    from langchain_community.vectorstores import FAISS
    documents = [
        Document(page_content=f"Concert {ville} {i}",
                 metadata={"uid": f"{ville}{i}", "location_city": ville, "lastdate_end": fin})
        for ville in ("Nice", "Grasse")
        for i, fin in enumerate(("2027-03-01 20:00:00+00:00", "2026-06-05 20:00:00+00:00"))
    ]
    return FAISS.from_documents(documents, DeterministicFakeEmbedding(size=16))


def test_villes_de_la_base_liste_les_villes_sans_doublon():
    assert rc.villes_de_la_base(_base_villes()) == ["Grasse", "Nice"]


def test_la_recherche_avec_ville_ne_renvoie_que_cette_ville():
    resultats = rc.rechercher_avec_priorite(_base_villes(), "Concert Nice 0", "2026-12-12",
                                            k_futurs=2, k_passes=2, villes=["Grasse"])
    assert {d.metadata["location_city"] for d, _ in resultats} == {"Grasse"}


def test_la_recherche_sans_ville_ne_filtre_pas():
    resultats = rc.rechercher_avec_priorite(_base_villes(), "Concert", "2026-12-12", k_futurs=2, k_passes=2)
    assert {d.metadata["location_city"] for d, _ in resultats} == {"Nice", "Grasse"}


def test_un_mot_courant_n_est_pas_pris_pour_une_ville():
    villes = ["Contes", "Nice"]
    assert rc.detecter_villes("des contes pour enfants", villes) == []          # le mot « contes » seul
    assert rc.detecter_villes("un spectacle à Contes", villes) == ["Contes"]    # la commune, avec « à »


def test_toutes_les_ecritures_d_une_meme_ville_sont_renvoyees():
    # Les données contiennent « ANTIBES » et « Antibes » : les deux doivent être retenues
    assert sorted(rc.detecter_villes("une activité à Antibes", ["ANTIBES", "Antibes", "Nice"])) == ["ANTIBES", "Antibes"]


def test_les_parentheses_du_nom_sont_ignorees():
    assert rc.detecter_villes("balade à Saint-Jeannet", ["Saint-Jeannet (Alpes-Maritimes)"]) == ["Saint-Jeannet (Alpes-Maritimes)"]


def test_le_departement_n_est_pas_une_ville():
    from langchain_community.vectorstores import FAISS
    documents = [
        Document(page_content="a", metadata={"uid": 1, "location_city": "Alpes-Maritimes"}),
        Document(page_content="b", metadata={"uid": 2, "location_city": "Nice"}),
    ]
    base = FAISS.from_documents(documents, DeterministicFakeEmbedding(size=16))
    assert rc.villes_de_la_base(base) == ["Nice"]
    assert rc.detecter_villes("dans les Alpes-Maritimes", rc.villes_de_la_base(base)) == []


# ---------- heure de Paris ----------
def test_date_a_paris_corrige_le_decalage_d_un_jour_de_minuit_local():
    # Minuit à Paris le 18 septembre (heure d'été) est enregistré « 17 septembre 22h00 » en UTC
    assert rc.date_a_paris("2026-09-17 22:00:00+00:00") == "2026-09-18"
    assert rc.date_a_paris("2026-06-05 18:00:00+00:00") == "2026-06-05"   # en soirée : même jour


def test_date_a_paris_heure_d_hiver():
    assert rc.date_a_paris("2026-12-31 23:30:00+00:00") == "2027-01-01"   # UTC+1 : minuit passé à Paris
    assert rc.date_a_paris("2026-12-31 22:30:00+00:00") == "2026-12-31"


def test_date_a_paris_respecte_les_changements_d_heure():
    assert rc.date_a_paris("2026-03-28 22:30:00+00:00") == "2026-03-28"   # encore l'hiver (UTC+1)
    assert rc.date_a_paris("2026-03-29 22:30:00+00:00") == "2026-03-30"   # été depuis le 29 mars (UTC+2)
    assert rc.date_a_paris("2026-10-24 22:30:00+00:00") == "2026-10-25"   # encore l'été
    assert rc.date_a_paris("2026-10-25 22:30:00+00:00") == "2026-10-25"   # hiver depuis le 25 octobre


def test_date_a_paris_ne_plante_pas_sur_une_valeur_invalide():
    assert rc.date_a_paris(None) == ""
    assert rc.date_a_paris("nan") == "nan"


def test_aujourdhui_a_paris_passe_au_lendemain_apres_23h_utc_en_hiver():
    from datetime import datetime, timezone
    # 23h30 UTC le 16 décembre = 00h30 le 17 décembre à Paris (UTC+1 en hiver)
    assert rc.aujourdhui_a_paris(datetime(2026, 12, 16, 23, 30, tzinfo=timezone.utc)) == "2026-12-17"
    assert rc.aujourdhui_a_paris(datetime(2026, 12, 16, 22, 59, tzinfo=timezone.utc)) == "2026-12-16"


def test_aujourdhui_a_paris_passe_au_lendemain_apres_22h_utc_en_ete():
    from datetime import datetime, timezone
    # 22h30 UTC le 1er juillet = 00h30 le 2 juillet à Paris (UTC+2 en été)
    assert rc.aujourdhui_a_paris(datetime(2026, 7, 1, 22, 30, tzinfo=timezone.utc)) == "2026-07-02"
    assert rc.aujourdhui_a_paris(datetime(2026, 7, 1, 21, 59, tzinfo=timezone.utc)) == "2026-07-01"


def test_aujourdhui_a_paris_sans_argument_renvoie_une_date_valide():
    import re
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", rc.aujourdhui_a_paris())
