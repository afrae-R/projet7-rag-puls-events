"""Tests du script d'évaluation : sans internet, sans coût (le chatbot est remplacé par un faux)."""
import os

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from src import evaluer
from src.evaluer import CORRECTE, INCORRECTE, PARTIELLE, classer, normaliser


def test_normaliser_ignore_accents_majuscules_et_apostrophes():
    assert normaliser("Évènements À L’OEIL") == "evenements a l'oeil"


def test_titres_tous_cites_donne_correcte():
    verdict, trouves, _ = classer("Voir Alpha et Beta.", "alpha || beta", "2", "", "")
    assert verdict == CORRECTE and len(trouves) == 2


def test_assez_de_titres_pour_atteindre_le_seuil_donne_correcte():
    verdict, _, _ = classer("Voir Alpha.", "alpha || beta || gamma", "1", "", "")
    assert verdict == CORRECTE


def test_moins_de_titres_que_le_seuil_donne_partielle():
    verdict, _, _ = classer("Voir Alpha.", "alpha || beta || gamma", "2", "", "")
    assert verdict == PARTIELLE


def test_aucun_titre_cite_donne_incorrecte():
    verdict, _, _ = classer("Rien de pertinent.", "alpha || beta", "1", "", "")
    assert verdict == INCORRECTE


def test_phrase_interdite_donne_incorrecte_meme_si_les_titres_sont_la():
    verdict, _, explication = classer("Alpha, une ville proche d'Antibes.", "alpha", "1", "", "proche d")
    assert verdict == INCORRECTE and "interdite" in explication


def test_phrase_attendue_absente_declasse_d_un_cran():
    verdict, _, _ = classer("Voir Alpha.", "alpha", "1", "déjà passé", "")
    assert verdict == PARTIELLE


def test_phrase_attendue_presente_malgre_les_accents():
    verdict, _, _ = classer("Je n'ai rien trouvé.", "", "0", "rien trouvé", "")
    assert verdict == CORRECTE


def test_le_jeu_de_test_annote_est_complet_et_bien_forme():
    cas = evaluer.charger_jeu_de_test()
    assert len(cas) >= 12
    ids = [c["id"] for c in cas]
    assert len(set(ids)) == len(ids)                              # pas d'identifiant en double
    for c in cas:
        assert c["question"].strip() and c["reponse_attendue"].strip()
        titres = evaluer.separer_titres(c["titres_attendus"])
        if titres:
            assert 1 <= int(c["seuil"]) <= len(titres), c["id"]    # un seuil impossible fausserait le bilan


def test_evaluer_note_chaque_question_avec_un_faux_chatbot_et_compte():
    class FauxChatbot:
        def invoke(self, entree):
            return {"reponse": "Je n'ai rien trouvé.", "documents": []}
    cas = [{"id": "T1", "categorie": "c", "question": "Hockey ?", "titres_attendus": "", "seuil": "0",
            "phrase_attendue": "rien trouvé", "phrase_interdite": ""}]
    resultats = evaluer.evaluer(FauxChatbot(), cas, aujourdhui="2026-12-13")
    assert resultats[0]["verdict_auto"] == CORRECTE
    assert resultats[0]["verdict_humain"] == ""                   # à remplir par l'humain
    assert "evenements_fournis" in resultats[0]                   # pour comprendre une mauvaise réponse
    assert evaluer.compter(resultats) == {CORRECTE: 1, PARTIELLE: 0, INCORRECTE: 0}


def test_une_panne_sur_une_question_ne_bloque_pas_les_suivantes():
    class ChatbotCapricieux:
        def __init__(self):
            self.appels = 0

        def invoke(self, entree):
            self.appels += 1
            if self.appels == 1:
                raise ConnectionError("réseau coupé")
            return {"reponse": "Je n'ai rien trouvé.", "documents": []}
    cas = [{"id": f"T{i}", "categorie": "c", "question": "Hockey ?", "titres_attendus": "", "seuil": "0",
            "phrase_attendue": "rien trouvé", "phrase_interdite": ""} for i in (1, 2)]
    resultats = evaluer.evaluer(ChatbotCapricieux(), cas, aujourdhui="2026-12-13")
    assert resultats[0]["reponse_obtenue"].startswith("ERREUR")
    assert resultats[0]["verdict_auto"] == INCORRECTE
    assert resultats[1]["verdict_auto"] == CORRECTE


def test_le_jeu_de_test_final_est_bien_forme_et_distinct_du_jeu_de_reglage():
    reglage = evaluer.charger_jeu_de_test()
    final = evaluer.charger_jeu_de_test(os.path.join("evaluation", "jeu_de_test_final.csv"))
    assert len(final) >= 8
    questions_reglage = {c["question"].strip().lower() for c in reglage}
    assert all(c["question"].strip().lower() not in questions_reglage for c in final)   # questions vraiment neuves
    for c in final:
        titres = evaluer.separer_titres(c["titres_attendus"])
        if titres:
            assert 1 <= int(c["seuil"]) <= len(titres), c["id"]
