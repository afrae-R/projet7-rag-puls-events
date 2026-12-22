"""Tests des techniques de découpage : naïve, par phrases, sémantique. Faux embeddings, sans internet."""
import pytest
from langchain_core.embeddings import Embeddings

from src import techniques_decoupage as td


class EmbeddingsParMot(Embeddings):
    """Faux embeddings : deux phrases qui parlent de musique se ressemblent, deux phrases qui parlent de sport
    se ressemblent, et musique et sport sont très différents. Permet de tester la coupure sémantique."""

    def embed_documents(self, textes):
        self.appels = getattr(self, "appels", 0) + 1
        return [[1.0, 0.0] if "musique" in t else [0.0, 1.0] for t in textes]

    def embed_query(self, texte):
        return self.embed_documents([texte])[0]


# ------------------------------------------------------------ phrases
def test_decouper_en_phrases():
    assert td.decouper_en_phrases("Un concert. Une expo ! Et alors ? Fin") == ["Un concert.", "Une expo !", "Et alors ?", "Fin"]


def test_decouper_en_phrases_coupe_aussi_aux_retours_a_la_ligne():
    assert td.decouper_en_phrases("Ligne un\nLigne deux") == ["Ligne un", "Ligne deux"]


@pytest.mark.parametrize("texte", ["", None, "   ", ".", " . ... "])
def test_decouper_en_phrases_texte_vide(texte):
    assert td.decouper_en_phrases(texte) == []


def test_regrouper_phrases_respecte_la_taille_et_ne_coupe_pas_une_phrase():
    morceaux = td.regrouper_phrases(["aaaa", "bbbb", "cccc"], taille=9)
    assert morceaux == ["aaaa bbbb", "cccc"]
    assert td.regrouper_phrases(["x" * 50, "y"], taille=10) == ["x" * 50, "y"]  # phrase trop longue : seule, non coupée


def test_decoupeur_phrases_ne_perd_aucune_phrase():
    texte = " ".join(f"Phrase numéro {i}." for i in range(30))
    morceaux = td.DecoupeurPhrases(100).split_text(texte)
    assert all(len(m) <= 100 for m in morceaux) and len(morceaux) > 1
    assert " ".join(morceaux) == texte


# ------------------------------------------------------------ naïf
def test_naif_coupe_tous_les_n_caracteres():
    assert td.DecoupeurNaif(4).split_text("abcdefghij") == ["abcd", "efgh", "ij"]


def test_naif_avec_chevauchement_repete_la_fin_du_morceau_precedent():
    assert td.DecoupeurNaif(4, 2).split_text("abcdefghij") == ["abcd", "cdef", "efgh", "ghij"]


def test_naif_coupe_un_mot_en_deux():
    """Défaut volontaire de la technique naïve : elle ne regarde pas le texte."""
    assert td.DecoupeurNaif(5).split_text("concert musique") == ["conce", "rt mu", "sique"]


def test_naif_texte_court_ou_vide():
    assert td.DecoupeurNaif(100).split_text("court") == ["court"]
    assert td.DecoupeurNaif(100).split_text("") == []
    assert td.DecoupeurNaif(100).split_text(None) == []


@pytest.mark.parametrize("taille,chevauchement", [(0, 0), (-5, 0), (10, 10), (10, 11), (10, -1)])
def test_naif_refuse_des_reglages_invalides(taille, chevauchement):
    with pytest.raises(ValueError):
        td.DecoupeurNaif(taille, chevauchement)


def test_naif_ne_boucle_pas_a_l_infini_et_couvre_tout_le_texte():
    texte = "x" * 1234
    morceaux = td.DecoupeurNaif(100, 20).split_text(texte)
    assert morceaux[-1] and sum(len(m) for m in morceaux) >= len(texte)


# ------------------------------------------------------------ sémantique
def test_semantique_coupe_ou_le_sujet_change():
    texte = "Un concert de musique. Un festival de musique. Un match de foot. Un tournoi de foot."
    d = td.DecoupeurSemantique(EmbeddingsParMot(), percentile=60)
    d.calibrer([texte])
    assert d.split_text(texte) == ["Un concert de musique. Un festival de musique.", "Un match de foot. Un tournoi de foot."]


def test_semantique_ne_coupe_pas_un_texte_coherent_quand_le_seuil_vient_de_tout_le_jeu():
    d = td.DecoupeurSemantique(EmbeddingsParMot(), percentile=90)
    coherent = "Un concert de musique. Un festival de musique. Une soirée musique."
    changement = "Un concert de musique. Un match de foot."
    d.calibrer([coherent, changement])
    assert d.split_text(coherent) == [coherent]  # distance nulle partout : jamais au-dessus du seuil


def test_semantique_une_seule_phrase_ou_texte_vide():
    d = td.DecoupeurSemantique(EmbeddingsParMot())
    assert d.split_text("Une seule phrase.") == ["Une seule phrase."]
    assert d.split_text("") == []


def test_semantique_recoupe_un_groupe_trop_long():
    texte = " ".join(f"Phrase de musique numéro {i}." for i in range(20))
    d = td.DecoupeurSemantique(EmbeddingsParMot(), percentile=99, taille_max=100)
    d.calibrer([texte, "Un match de foot. Un concert de musique."])
    assert all(len(m) <= 100 for m in d.split_text(texte))


def test_semantique_demande_chaque_phrase_une_seule_fois():
    emb = EmbeddingsParMot()
    d = td.DecoupeurSemantique(emb, percentile=50)
    texte = "Un concert de musique. Un match de foot. Un concert de musique."
    d.calibrer([texte])
    appels_apres_calibrage = emb.appels
    d.split_text(texte)
    assert emb.appels == appels_apres_calibrage  # vecteurs gardés en mémoire


@pytest.mark.parametrize("percentile", [0, 100, -1, 150])
def test_semantique_refuse_un_percentile_invalide(percentile):
    with pytest.raises(ValueError):
        td.DecoupeurSemantique(EmbeddingsParMot(), percentile=percentile)


# ------------------------------------------------------------ fabrique
def test_fabrique_renvoie_le_bon_decoupeur():
    assert isinstance(td.creer_decoupeur_technique("naive", 400, 50), td.DecoupeurNaif)
    assert isinstance(td.creer_decoupeur_technique("phrases", 400), td.DecoupeurPhrases)
    assert isinstance(td.creer_decoupeur_technique("semantique", 1500, embeddings=EmbeddingsParMot(), percentile=80), td.DecoupeurSemantique)
    assert hasattr(td.creer_decoupeur_technique("recursive", 700, 100), "split_text")
    assert hasattr(td.creer_decoupeur_technique("entier", 100000, 0), "split_text")


def test_fabrique_refuse_une_technique_inconnue_et_la_semantique_sans_embeddings():
    with pytest.raises(ValueError):
        td.creer_decoupeur_technique("magique", 100)
    with pytest.raises(ValueError):
        td.creer_decoupeur_technique("semantique", 1500, percentile=80)
