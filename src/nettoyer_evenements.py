"""Étape 2 (partie « Structurer ») : nettoie les évènements bruts.

Lit  : data/evenements_alpes_maritimes_brut.csv
Écrit: data/evenements_alpes_maritimes_propre.csv

Corrections faites (chacune est une petite fonction testable) :
  1. suppression du code HTML dans les descriptions ;
  2. harmonisation de l'écriture de la région ;
  3. suppression des doublons stricts ;
  4. transformation des mots-clés en texte lisible ;
  5. conversion des dates ;
  6. création de la colonne `texte`, utilisée plus tard pour la vectorisation ;
  7. exclusion des évènements issus d'agendas qui ne sont pas culturels (emploi, formation, etc.).
"""
import ast
import html
import os
import re

import pandas as pd

FICHIER_ENTREE = os.path.join("data", "evenements_alpes_maritimes_brut.csv")
FICHIER_SORTIE = os.path.join("data", "evenements_alpes_maritimes_propre.csv")

REGION_OFFICIELLE = "Provence-Alpes-Côte d'Azur"
# Un doublon = même titre, même date de début ET même lieu
CLES_DOUBLON = ["title_fr", "firstdate_begin", "location_name"]
COLONNES_TEXTE = ["title_fr", "location_name", "location_address", "location_city"]

# Le projet vise des évènements CULTURELS. Les agendas ci-dessous publient surtout des évènements
# professionnels (ateliers de CV, rencontres emploi, recrutement, information retraite, publicité).
# Le nom de l'agenda est lu dans le lien de l'évènement : openagenda.com/<agenda>/events/...
# Cette liste est un choix éditorial : on peut la modifier, puis relancer le nettoyage.
AGENDAS_EXCLUS = [
    "francetravail",                              # emploi et création d'entreprise (56 % de la base brute)
    "semaine-industrie-2026",                     # découverte des métiers de l'industrie
    "semaine-des-metiers-du-tourisme-2026",       # recrutement
    "toutes-les-chambres-agriculture-agrege",     # information retraite, foires
    "solutionscse",                               # offres commerciales
    "info-jeunes-paca",                           # information jeunesse
]


def nettoyer_espaces(valeur):
    """Remplace les retours à la ligne et espaces multiples par un seul espace."""
    if pd.isna(valeur):
        return ""
    return re.sub(r"\s+", " ", str(valeur)).strip()


def retirer_html(valeur):
    """Enlève les balises HTML (<p>, <br>...) et décode les symboles (&amp; -> &)."""
    if pd.isna(valeur):
        return ""
    texte = str(valeur)
    # Une fin de paragraphe ou un retour à la ligne devient un espace,
    # sinon deux phrases se retrouveraient collées l'une à l'autre.
    texte = re.sub(r"</(p|li|div|h[1-6])>|<br\s*/?>", " ", texte, flags=re.IGNORECASE)
    texte = re.sub(r"<[^>]+>", " ", texte)  # supprime toutes les autres balises
    texte = html.unescape(texte)            # &amp; -> &, &nbsp; -> espace...
    return nettoyer_espaces(texte)


def normaliser_region(valeur):
    """Renvoie l'écriture officielle de la région, quelle que soit la variante."""
    if pd.isna(valeur):
        return ""
    simplifie = re.sub(r"[\s\-]+", " ", str(valeur)).strip().lower()
    if simplifie == "provence alpes côte d'azur":
        return REGION_OFFICIELLE
    return nettoyer_espaces(valeur)


def mots_cles_en_texte(valeur):
    """Transforme "['a', 'b']" (du texte qui ressemble à une liste) en "a, b"."""
    if pd.isna(valeur):
        return ""
    try:
        liste = ast.literal_eval(str(valeur))
    except (ValueError, SyntaxError):
        return nettoyer_espaces(valeur)
    if not isinstance(liste, (list, tuple)):
        return nettoyer_espaces(valeur)
    return ", ".join(nettoyer_espaces(m) for m in liste if nettoyer_espaces(m))


def supprimer_doublons(tableau):
    """Garde un seul évènement par groupe de doublons : le plus récemment mis à jour."""
    trie = tableau.sort_values("updatedat")
    return trie.drop_duplicates(subset=CLES_DOUBLON, keep="last").sort_values("uid")


def extraire_agenda(lien):
    """Renvoie le nom de l'agenda d'origine, lu dans le lien de l'évènement (ou None)."""
    if pd.isna(lien):
        return None
    correspondance = re.search(r"openagenda\.com/([^/]+)/", str(lien))
    return correspondance.group(1) if correspondance else None


def exclure_agendas(tableau, agendas=None):
    """Retire les évènements dont l'agenda d'origine est dans la liste d'exclusion."""
    agendas = AGENDAS_EXCLUS if agendas is None else agendas
    exclus = tableau["canonicalurl"].map(extraire_agenda).isin(agendas)
    return tableau[~exclus]


def construire_texte(ligne):
    """Assemble les informations d'un évènement en un seul bloc de texte."""
    lieu = ", ".join(p for p in [ligne["location_name"], ligne["location_city"]] if p)
    parties = [
        f"Titre : {ligne['title_fr']}",
        f"Dates : {ligne['daterange_fr']}",
        f"Lieu : {lieu}",
        f"Description : {ligne['description']}",
    ]
    if ligne["mots_cles"]:
        parties.append(f"Mots-clés : {ligne['mots_cles']}")
    if ligne["conditions_fr"]:
        parties.append(f"Conditions : {ligne['conditions_fr']}")
    return "\n".join(parties)


def nettoyer(brut):
    """Applique toutes les corrections et renvoie le tableau propre."""
    t = exclure_agendas(brut.copy())

    for colonne in COLONNES_TEXTE + ["daterange_fr", "conditions_fr"]:
        t[colonne] = t[colonne].map(nettoyer_espaces)

    # Description : on prend la longue (sans HTML) si elle existe, sinon la courte
    longue = t["longdescription_fr"].map(retirer_html)
    courte = t["description_fr"].map(retirer_html)
    t["description"] = longue.where(longue != "", courte)

    t["mots_cles"] = t["keywords_fr"].map(mots_cles_en_texte)
    t["location_region"] = t["location_region"].map(normaliser_region)
    t["location_postalcode"] = t["location_postalcode"].map(nettoyer_espaces)

    for colonne in ["firstdate_begin", "lastdate_end", "updatedat"]:
        t[colonne] = pd.to_datetime(t[colonne], utc=True, format="ISO8601")

    t = supprimer_doublons(t)
    t["texte"] = t.apply(construire_texte, axis=1)

    colonnes_finales = [
        "uid", "title_fr", "canonicalurl", "daterange_fr", "firstdate_begin",
        "lastdate_end", "location_name", "location_address", "location_city",
        "location_postalcode", "location_department", "location_region",
        "conditions_fr", "mots_cles", "description", "texte",
    ]
    return t[colonnes_finales].reset_index(drop=True)


def main():
    brut = pd.read_csv(FICHIER_ENTREE)
    print(f"Lu : {len(brut)} lignes (fichier brut)")
    propre = nettoyer(brut)
    propre.to_csv(FICHIER_SORTIE, index=False, encoding="utf-8-sig")
    exclus = len(exclure_agendas(brut)) - len(brut)
    print(f"Évènements exclus (agendas non culturels) : {-exclus}")
    print(f"Doublons supprimés : {len(brut) + exclus - len(propre)}")
    print(f"Écrit : {len(propre)} lignes -> {FICHIER_SORTIE}")


if __name__ == "__main__":
    main()
