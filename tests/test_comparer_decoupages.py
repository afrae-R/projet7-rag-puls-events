"""Tests de la comparaison des découpages, avec de faux embeddings : sans internet, sans coût."""
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from src import comparer_decoupages as cd


def _evenements():
    ligne = {
        "canonicalurl": "http://x", "daterange_fr": "Samedi 5 juin", "firstdate_begin": "2026-06-05",
        "lastdate_end": "2026-06-05", "location_name": "Théâtre", "location_city": "Nice",
        "mots_cles": "musique", "conditions_fr": "Gratuit",
    }
    longue = " ".join(f"Phrase numéro {i} du long texte de présentation." for i in range(60))  # environ 3000 caractères
    return pd.DataFrame([
        {**ligne, "uid": 1, "title_fr": "Concert court", "description": "Un concert."},
        {**ligne, "uid": 2, "title_fr": "Concert long", "description": longue},
        {**ligne, "uid": 3, "title_fr": "Concert moyen", "description": longue[:500]},
    ])


def test_les_douze_variantes_attendues():
    assert list(cd.VARIANTES) == [
        "A_700_100", "B_400_50", "C_1000_150", "D_evenement_entier",
        "N_400_50", "N_700_100", "N_1000_150", "P_400", "P_700", "P_1000", "SEM_p80", "SEM_p95",
    ]
    depart = cd.VARIANTES["A_700_100"]  # la variante de départ du projet
    assert (depart["technique"], depart["taille"], depart["chevauchement"]) == ("recursive", 700, 100)


def test_chaque_variante_a_une_technique_connue():
    from src.techniques_decoupage import TECHNIQUES
    for nom, v in cd.VARIANTES.items():
        assert v["technique"] in TECHNIQUES, nom
        assert (v["percentile"] is not None) == (v["technique"] == "semantique"), nom


def test_construire_variante_cree_un_index_et_ses_statistiques(tmp_path):
    stats = cd.construire_variante("B_400_50", _evenements(), DeterministicFakeEmbedding(size=16), str(tmp_path), afficher=lambda *_: None)
    assert (tmp_path / "B_400_50" / "index.faiss").exists()
    assert stats["variante"] == "B_400_50" and stats["chunks"] > 3
    assert stats["longueur_max"] >= stats["longueur_moyenne"]


def test_le_decoupage_plus_fin_donne_plus_de_morceaux_et_l_evenement_entier_en_donne_un_par_evenement(tmp_path):
    nombre = {}
    for nom in ("B_400_50", "A_700_100", "C_1000_150", "D_evenement_entier"):
        nombre[nom] = cd.construire_variante(nom, _evenements(), DeterministicFakeEmbedding(size=16), str(tmp_path), afficher=lambda *_: None)["chunks"]
    assert nombre["D_evenement_entier"] == 3
    assert nombre["B_400_50"] > nombre["A_700_100"] > nombre["C_1000_150"] >= nombre["D_evenement_entier"]


def _base():
    documents = [
        Document(
            page_content=f"Titre : Concert {i}",
            metadata={
                "uid": i, "title_fr": f"Concert {i}", "location_city": "Nice", "daterange_fr": "Samedi",
                "canonicalurl": f"http://x/{i}",
                "firstdate_begin": "2027-03-01 18:00:00+00:00", "lastdate_end": "2027-03-01 20:00:00+00:00",
            },
        ) for i in range(4)
    ]
    return FAISS.from_documents(documents, DeterministicFakeEmbedding(size=16))


def _cas(identifiant, question, titres, seuil="1"):
    return {"id": identifiant, "question": question, "titres_attendus": titres, "seuil": seuil}


def test_mesurer_recuperation_compte_les_evenements_attendus_retrouves():
    cas = [
        _cas("Q01", "un concert", "Concert 1 || Concert 3", seuil="2"),
        _cas("Q02", "un concert", "Concert 1 || Evenement inexistant", seuil="2"),
        _cas("Q03", "un match de hockey", ""),  # aucun évènement attendu : ignorée
    ]
    lignes = cd.mesurer_recuperation(_base(), cas, aujourdhui="2026-12-12", k_futurs=10, k_passes=10)
    assert [l["id"] for l in lignes] == ["Q01", "Q02"]
    assert lignes[0]["rappel"] == 1.0 and lignes[0]["seuil_atteint"] is True
    assert lignes[1]["rappel"] == 0.5 and lignes[1]["seuil_atteint"] is False


def test_resumer_recuperation_separe_questions_neuves_et_de_reglage():
    lignes = [
        {"id": "Q01", "rappel": 1.0, "seuil_atteint": True},
        {"id": "Q02", "rappel": 0.0, "seuil_atteint": False},
        {"id": "H01", "rappel": 0.5, "seuil_atteint": True},
    ]
    assert cd.resumer_recuperation(lignes)["rappel"] == 0.5
    assert cd.resumer_recuperation(lignes, "H") == {"questions": 1, "rappel": 0.5, "seuil": 1.0}
    assert cd.resumer_recuperation(lignes, "X")["rappel"] is None


def _ligne(nom, rappel, chunks, ragas=None):
    return {"variante": nom, "rappel": rappel, "chunks": chunks, "ragas_moyen": ragas}


def test_choix_prend_le_meilleur_rappel():
    choix, _ = cd.choisir_meilleure([_ligne("A", 0.70, 1624), _ligne("B", 0.90, 2469), _ligne("C", 0.60, 1327)])
    assert choix["variante"] == "B"


def test_choix_a_egalite_de_rappel_prend_la_plus_simple():
    choix, explication = cd.choisir_meilleure([_ligne("A", 0.80, 1624), _ligne("B", 0.82, 2469), _ligne("D", 0.81, 1114)])
    assert choix["variante"] == "D"  # les trois sont à moins de 3 points : moins de morceaux
    assert "3." in explication


def test_choix_departage_avec_ragas_quand_il_est_mesure_partout():
    lignes = [_ligne("A", 0.80, 1624, ragas=0.60), _ligne("D", 0.81, 1114, ragas=0.40)]
    choix, explication = cd.choisir_meilleure(lignes)
    assert choix["variante"] == "A"  # D est plus simple mais nettement moins bonne selon Ragas
    assert "Ragas" in explication


def test_choix_ignore_ragas_s_il_manque_pour_une_variante():
    choix, explication = cd.choisir_meilleure([_ligne("A", 0.80, 1624, ragas=0.9), _ligne("D", 0.81, 1114, ragas=None)])
    assert choix["variante"] == "D"
    assert "ignorée" in explication


def test_choix_sans_aucune_mesure():
    assert cd.choisir_meilleure([_ligne("A", None, 10)])[0] is None


def test_synthese_lit_les_fichiers_de_resultats(tmp_path):
    (tmp_path / "decoupages_statistiques.csv").write_text(
        "variante,taille,chevauchement,chunks,longueur_moyenne,longueur_max\nA_700_100,700,100,1624,582,1335\n", encoding="utf-8")
    (tmp_path / "decoupages_recuperation.csv").write_text(
        "variante,id,attendus,retrouves,rappel,seuil_atteint\n"
        "A_700_100,Q01,2,2,1.0,True\nA_700_100,H01,2,1,0.5,False\n", encoding="utf-8")
    (tmp_path / "ragas_A_700_100.csv").write_text(
        "id,fidelite,pertinence_reponse,precision_contexte,rappel_contexte\nQ01,0.8,0.6,0.4,1.0\nH01,,0.8,0.6,0.5\n", encoding="utf-8")
    (ligne,) = cd.construire_synthese(["A_700_100"], str(tmp_path))
    assert ligne["chunks"] == 1624
    assert ligne["rappel"] == 0.75 and ligne["rappel_neuves_H"] == 0.5 and ligne["rappel_reglage_Q"] == 1.0
    assert ligne["fidelite"] == 0.8  # la note vide de H01 est ignorée, pas comptée comme 0
    assert abs(ligne["ragas_moyen"] - (0.8 + 0.7 + 0.5 + 0.75) / 4) < 1e-9


def test_toutes_les_variantes_se_construisent_et_gardent_les_evenements(tmp_path):
    """Chaque technique doit produire au moins un morceau par évènement, avec les mêmes uid qu'au départ."""
    for nom in cd.VARIANTES:
        stats = cd.construire_variante(nom, _evenements(), DeterministicFakeEmbedding(size=16), str(tmp_path), afficher=lambda *_: None)
        assert stats["chunks"] >= 3, nom
        assert stats["technique"] == cd.VARIANTES[nom]["technique"]


def test_ecrire_accepte_des_lignes_avec_des_colonnes_differentes(tmp_path):
    chemin = str(tmp_path / "stats.csv")
    cd._ecrire([{"variante": "A", "chunks": 1}, {"variante": "N", "chunks": 2, "technique": "naive"}], chemin)
    lues = cd._lire(chemin)
    assert lues[0]["technique"] == "" and lues[1]["technique"] == "naive"


def test_le_reglage_de_production_correspond_a_la_variante_retenue():
    """Si quelqu'un change le découpage de production, la variante comparée doit changer avec lui."""
    from src.decouper_evenements import TAILLE_PRODUCTION, TECHNIQUE_PRODUCTION
    retenue = cd.VARIANTES["P_1000"]
    assert (retenue["technique"], retenue["taille"], retenue["chevauchement"]) == (TECHNIQUE_PRODUCTION, TAILLE_PRODUCTION, 0)


# ------------------------------------------------------------ écart entre deux variantes
def _notes(valeurs):
    """{id: {mesure: note}} avec la même note pour les quatre mesures."""
    return {i: {m: v for m, _ in cd.MESURES} for i, v in valeurs.items()}


def test_ecart_constant_donne_une_fourchette_etroite_autour_de_l_ecart():
    a = _notes({f"Q{i}": 0.7 for i in range(10)})
    b = _notes({f"Q{i}": 0.6 for i in range(10)})
    r = cd.ecart_apparie(a, b)["moyenne_des_4"]
    assert r["n"] == 10
    assert abs(r["ecart_moyen"] - 0.1) < 1e-9
    assert abs(r["ic95_bas"] - 0.1) < 1e-9 and abs(r["ic95_haut"] - 0.1) < 1e-9
    assert r["erreur_type"] == 0.0


def test_ecart_qui_saute_d_une_question_a_l_autre_a_une_fourchette_qui_contient_zero():
    ecarts = [0.5, -0.5, 0.5, -0.5, 0.4, -0.4, 0.5, -0.5]
    a = _notes({f"Q{i}": 0.5 + e for i, e in enumerate(ecarts)})
    b = _notes({f"Q{i}": 0.5 for i in range(len(ecarts))})
    r = cd.ecart_apparie(a, b)["fidelite"]
    assert r["ic95_bas"] < 0 < r["ic95_haut"]


def test_ecart_ignore_les_notes_manquantes_et_ne_compte_que_les_questions_notees_des_deux_cotes():
    a = {"Q1": {m: 0.8 for m, _ in cd.MESURES}, "Q2": {m: None for m, _ in cd.MESURES}, "Q3": {m: 0.6 for m, _ in cd.MESURES}}
    b = {"Q1": {m: 0.6 for m, _ in cd.MESURES}, "Q2": {m: 0.5 for m, _ in cd.MESURES}, "Q4": {m: 0.1 for m, _ in cd.MESURES}}
    r = cd.ecart_apparie(a, b)
    assert r["fidelite"]["n"] == 1  # seule Q1 est notée des deux côtés
    assert abs(r["fidelite"]["ecart_moyen"] - 0.2) < 1e-9
    assert r["fidelite"]["erreur_type"] is None  # une seule question : pas d'erreur-type


def test_ecart_une_mesure_manquante_exclut_la_question_de_la_moyenne_des_quatre_seulement():
    manque = {m: 0.7 for m, _ in cd.MESURES}
    manque["precision_contexte"] = None
    a = {"Q1": manque, "Q2": {m: 0.7 for m, _ in cd.MESURES}}
    b = {"Q1": {m: 0.5 for m, _ in cd.MESURES}, "Q2": {m: 0.5 for m, _ in cd.MESURES}}
    r = cd.ecart_apparie(a, b)
    assert r["fidelite"]["n"] == 2 and r["precision_contexte"]["n"] == 1 and r["moyenne_des_4"]["n"] == 1


def test_ecart_est_reproductible_grace_a_la_graine_et_vide_sans_question_commune():
    a = _notes({f"Q{i}": 0.5 + (i % 3) * 0.1 for i in range(9)})
    b = _notes({f"Q{i}": 0.5 for i in range(9)})
    assert cd.ecart_apparie(a, b) == cd.ecart_apparie(a, b)
    vide = cd.ecart_apparie({"Q1": a["Q0"]}, {"Q2": b["Q0"]})
    assert vide["fidelite"]["n"] == 0 and vide["fidelite"]["ecart_moyen"] is None


def test_lire_notes_ragas_lit_les_fichiers_de_resultats(tmp_path):
    chemin = tmp_path / "ragas_P_1000.csv"
    chemin.write_text("id,fidelite,pertinence_reponse,precision_contexte,rappel_contexte\nQ01,0.5,0.6,,0.8\n", encoding="utf-8-sig")
    notes = cd.lire_notes_ragas("P_1000", str(tmp_path))
    assert notes["Q01"] == {"fidelite": 0.5, "pertinence_reponse": 0.6, "precision_contexte": None, "rappel_contexte": 0.8}


def test_lire_notes_ragas_fichier_absent_donne_un_message_clair(tmp_path):
    import pytest
    with pytest.raises(SystemExit) as erreur:
        cd.lire_notes_ragas("P_1000", str(tmp_path))
    assert "ragas" in str(erreur.value)
