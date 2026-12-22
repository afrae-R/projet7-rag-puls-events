"""Tests du découpage en chunks."""
import pandas as pd

from src.decouper_evenements import (
    construire_entete,
    creer_decoupeur,
    decouper_evenement,
    decouper_tous,
)


def _evenement(description="Un concert de jazz.", mots_cles="jazz", conditions="Gratuit", uid=1):
    return pd.Series({
        "uid": uid, "title_fr": "Concert", "canonicalurl": "http://x", "daterange_fr": "Samedi 5 juin",
        "firstdate_begin": "2026-06-05", "lastdate_end": "2026-06-05",
        "location_name": "Théâtre", "location_city": "Nice",
        "description": description, "mots_cles": mots_cles, "conditions_fr": conditions,
    })


def test_entete_contient_titre_dates_lieu():
    entete = construire_entete(_evenement())
    assert "Titre : Concert" in entete and "Dates : Samedi 5 juin" in entete and "Lieu : Théâtre, Nice" in entete


def test_texte_court_donne_un_seul_chunk():
    chunks = decouper_evenement(_evenement(), creer_decoupeur())
    assert len(chunks) == 1
    assert chunks[0]["chunk_id"] == "1-0"
    assert "Mots-clés : jazz" in chunks[0]["texte"]


def test_texte_long_donne_plusieurs_chunks_avec_entete_et_metadonnees():
    long = "Phrase numéro un qui parle de musique. " * 60
    chunks = decouper_evenement(_evenement(description=long), creer_decoupeur(taille=300, chevauchement=30))
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk["texte"].startswith("Titre : Concert")  # chaque chunk dit de quel évènement il parle
        assert chunk["uid"] == 1 and chunk["location_city"] == "Nice"
    assert "Mots-clés" in chunks[0]["texte"]
    assert all("Mots-clés" not in c["texte"] for c in chunks[1:])  # une seule fois


def test_description_sans_lettre_est_ignoree():
    chunks = decouper_evenement(_evenement(description="."), creer_decoupeur())
    assert len(chunks) == 1
    assert "Description" not in chunks[0]["texte"]


def test_cases_vides_ne_produisent_pas_de_ligne_vide():
    chunks = decouper_evenement(_evenement(mots_cles=float("nan"), conditions=""), creer_decoupeur())
    texte = chunks[0]["texte"]
    assert "Mots-clés" not in texte and "Conditions" not in texte and "nan" not in texte.lower()


def test_decouper_tous_garde_tous_les_evenements():
    propre = pd.DataFrame([_evenement(uid=1), _evenement(uid=2, description="x" * 2000)])
    chunks = decouper_tous(propre)
    assert set(chunks["uid"]) == {1, 2}
    assert chunks["chunk_id"].is_unique


def test_par_defaut_un_evenement_long_reste_un_seul_chunk():
    """Choix retenu après la comparaison des découpages : un évènement = un chunk."""
    long = "Phrase numéro un qui parle de musique. " * 400  # environ 15 000 caractères
    chunks = decouper_evenement(_evenement(description=long), creer_decoupeur())
    assert len(chunks) == 1
    assert chunks[0]["texte"].startswith("Titre : Concert")
    assert "Mots-clés : jazz" in chunks[0]["texte"] and chunks[0]["texte"].count("Phrase numéro un") == 400


def test_le_decoupage_de_production_est_par_phrases_de_mille_caracteres_au_plus():
    """Réglage de production (variante P_1000) : phrases entières, jamais de coupure au milieu d'un mot."""
    import pandas as pd
    from src.decouper_evenements import TAILLE_PRODUCTION, TECHNIQUE_PRODUCTION, decouper_tous

    assert (TECHNIQUE_PRODUCTION, TAILLE_PRODUCTION) == ("phrases", 1000)
    phrases = [f"Phrase numéro {i} de la description." for i in range(60)]  # environ 2 200 caractères
    chunks = decouper_tous(pd.DataFrame([_evenement(description=" ".join(phrases))]))
    assert len(chunks) > 1
    descriptions = [t.split("Description : ", 1)[1].split("\nMots-clés")[0] for t in chunks["texte"]]
    assert all(len(d) <= 1000 for d in descriptions)
    assert " ".join(descriptions) == " ".join(phrases)  # aucune phrase perdue ni coupée


def test_un_evenement_court_reste_en_un_seul_chunk_en_production():
    import pandas as pd
    from src.decouper_evenements import decouper_tous

    chunks = decouper_tous(pd.DataFrame([_evenement(description="Un concert. Entrée libre.")]))
    assert len(chunks) == 1
