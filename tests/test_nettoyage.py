"""Tests du nettoyage : chaque test donne une entrée, attend un résultat, compare."""
import pandas as pd

from src.nettoyer_evenements import (
    construire_texte,
    exclure_agendas,
    extraire_agenda,
    mots_cles_en_texte,
    nettoyer,
    normaliser_region,
    retirer_html,
    supprimer_doublons,
)


def test_retirer_html_enleve_les_balises():
    assert retirer_html("<p>Bonjour</p><p>le monde</p>") == "Bonjour le monde"


def test_retirer_html_decode_les_symboles():
    assert retirer_html("Tom &amp; Jerry") == "Tom & Jerry"


def test_retirer_html_valeur_vide():
    assert retirer_html(float("nan")) == ""


def test_normaliser_region_harmonise_les_variantes():
    officielle = "Provence-Alpes-Côte d'Azur"
    assert normaliser_region("Provence alpes Côte d'Azur") == officielle
    assert normaliser_region(officielle) == officielle


def test_mots_cles_en_texte():
    assert mots_cles_en_texte("['miel', \"circuit-court\"]") == "miel, circuit-court"
    assert mots_cles_en_texte(float("nan")) == ""


def _ligne(uid, titre, lieu, maj):
    """Fabrique un faux évènement minimal pour les tests de doublons."""
    return {
        "uid": uid,
        "title_fr": titre,
        "firstdate_begin": "2026-02-05T08:30:00+00:00",
        "location_name": lieu,
        "updatedat": pd.Timestamp(maj, tz="UTC"),
    }


def test_supprimer_doublons_garde_le_plus_recent():
    tableau = pd.DataFrame([
        _ligne(1, "Forum", "Agence Antibes", "2026-01-01"),
        _ligne(2, "Forum", "Agence Antibes", "2026-01-10"),  # même évènement, plus récent
    ])
    resultat = supprimer_doublons(tableau)
    assert list(resultat["uid"]) == [2]


def test_supprimer_doublons_garde_les_lieux_differents():
    tableau = pd.DataFrame([
        _ligne(1, "Forum", "Agence Antibes", "2026-01-01"),
        _ligne(2, "Forum", "Agence Nice", "2026-01-01"),  # autre lieu = autre évènement
    ])
    assert len(supprimer_doublons(tableau)) == 2


def test_construire_texte_omet_les_champs_vides():
    ligne = {
        "title_fr": "Concert", "daterange_fr": "Samedi 5 juin", "location_name": "Théâtre",
        "location_city": "Nice", "description": "Un beau concert.",
        "mots_cles": "", "conditions_fr": "",
    }
    texte = construire_texte(ligne)
    assert "Titre : Concert" in texte
    assert "Lieu : Théâtre, Nice" in texte
    assert "Mots-clés" not in texte
    assert "Conditions" not in texte


def test_nettoyer_sur_un_mini_tableau():
    brut = pd.DataFrame([{
        "uid": 1, "title_fr": " Concert  jazz ", "canonicalurl": "http://x",
        "description_fr": "Résumé court", "longdescription_fr": "<p>Texte &amp; détails</p>",
        "conditions_fr": None, "keywords_fr": "['jazz']", "daterange_fr": "Samedi 5 juin",
        "firstdate_begin": "2026-06-05T18:00:00+00:00", "lastdate_end": "2026-06-05T20:00:00+00:00",
        "updatedat": "2026-01-01T10:00:00.123000+00:00",
        "location_name": "Théâtre", "location_address": "1 rue\nde Nice",
        "location_city": "Nice", "location_postalcode": None,
        "location_department": "Alpes-Maritimes", "location_region": "Provence alpes Côte d'Azur",
    }])
    propre = nettoyer(brut).iloc[0]
    assert propre["title_fr"] == "Concert jazz"
    assert propre["description"] == "Texte & détails"
    assert propre["location_address"] == "1 rue de Nice"
    assert propre["mots_cles"] == "jazz"
    assert propre["location_region"] == "Provence-Alpes-Côte d'Azur"
    assert "nan" not in propre["texte"].lower()


def test_extraire_agenda_lit_le_nom_dans_le_lien():
    assert extraire_agenda("https://openagenda.com/francetravail/events/atelier-cv-123") == "francetravail"
    assert extraire_agenda("https://autre-site.fr/page") is None
    assert extraire_agenda(float("nan")) is None


def test_exclure_agendas_retire_seulement_les_agendas_listes():
    tableau = pd.DataFrame({
        "uid": [1, 2, 3],
        "canonicalurl": [
            "https://openagenda.com/francetravail/events/atelier-cv",
            "https://openagenda.com/shotgun/events/concert",
            None,
        ],
    })
    resultat = exclure_agendas(tableau, agendas=["francetravail"])
    assert list(resultat["uid"]) == [2, 3]  # le concert et la ligne sans lien sont gardés
