"""Tests de la comparaison du nombre de fiches (top-k), sans internet et sans coût."""
from src import comparer_k as ck
from tests.test_comparer_decoupages import _base, _cas


def test_les_configurations_sont_ordonnees_par_nombre_de_fiches_et_la_actuelle_est_celle_du_chatbot():
    from src.rag import EVENEMENTS_A_VENIR, EVENEMENTS_PASSES

    totaux = [ck.total_fiches(n) for n in ck.CONFIGURATIONS]
    assert totaux == sorted(totaux) and len(set(totaux)) == len(totaux)
    assert ck.CONFIGURATIONS[ck.CONFIGURATION_ACTUELLE] == (EVENEMENTS_A_VENIR, EVENEMENTS_PASSES)
    assert ck.total_fiches("k10") == 10


def test_moins_de_fiches_ne_retrouve_jamais_plus_d_evenements_attendus():
    from src.comparer_decoupages import mesurer_recuperation

    cas = [_cas("Q01", "un concert", "Concert 0 || Concert 1 || Concert 2 || Concert 3", seuil="4")]
    petit = mesurer_recuperation(_base(), cas, "2026-12-12", 1, 1)[0]
    grand = mesurer_recuperation(_base(), cas, "2026-12-12", 10, 10)[0]
    assert petit["retrouves"] <= grand["retrouves"] and grand["rappel"] == 1.0


def test_synthese_rassemble_la_recuperation_et_le_nombre_de_fiches(tmp_path):
    lignes = ["configuration,id,attendus,retrouves,rappel,seuil_atteint"]
    for nom, rappel in [("k05", 0.70), ("k13", 0.92)]:
        lignes.append(f"{nom},Q01,10,9,{rappel},True")
    (tmp_path / "k_recuperation.csv").write_text("\n".join(lignes) + "\n", encoding="utf-8")
    synthese = ck.construire_synthese(["k05", "k13"], str(tmp_path))
    assert [l["chunks"] for l in synthese] == [5, 13]
    assert [l["rappel"] for l in synthese] == [0.70, 0.92]
    assert all(l["ragas_moyen"] is None for l in synthese)


def _ligne(nom, ragas):
    return {"variante": nom, "chunks": ck.total_fiches(nom), "ragas_moyen": ragas}


def test_la_decision_se_prend_sur_ragas_et_prend_la_plus_petite_configuration_a_egalite():
    choix, explication = ck.choisir_configuration([_ligne("k13", 0.60), _ligne("k20", 0.61), _ligne("k33", 0.50)])
    assert choix["variante"] == "k13"  # k13 et k20 sont à moins de 0,02 : on prend la plus petite
    assert "plus petite" in explication


def test_sans_ragas_pas_de_decision():
    choix, _ = ck.choisir_configuration([_ligne("k13", None), _ligne("k33", None)])
    assert choix is None


def test_une_configuration_nettement_meilleure_est_retenue_meme_si_elle_est_plus_grande():
    choix, _ = ck.choisir_configuration([_ligne("k13", 0.55), _ligne("k33", 0.70)])
    assert choix["variante"] == "k33"


def test_noms_inconnus_sont_refuses():
    import pytest

    with pytest.raises(SystemExit):
        ck._noms("k07")
    assert ck._noms("k05, k13") == ["k05", "k13"]


def test_une_meme_question_n_est_envoyee_qu_une_seule_fois():
    from langchain_core.embeddings import Embeddings

    class Compteur(Embeddings):
        appels = 0

        def embed_query(self, texte):
            Compteur.appels += 1
            return [float(len(texte)), 1.0]

        def embed_documents(self, textes):
            return [self.embed_query(t) for t in textes]

    memo = ck.EmbeddingsMemorises(Compteur())
    premier, second = memo.embed_query("concert à Nice"), memo.embed_query("concert à Nice")
    assert premier == second and Compteur.appels == 1 and memo.nombre_de_requetes == 1
    memo.embed_query("autre question")
    assert memo.nombre_de_requetes == 2
