"""Étape 3 : tests de recherche dans l'index Faiss.

Usage :
    python src/rechercher.py                          # questions d'exemple
    python src/rechercher.py "concert de jazz à Nice"  # votre propre question
"""
import calendar
import os
import re
import sys
import unicodedata
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_mistralai import MistralAIEmbeddings

DOSSIER_INDEX = "index_faiss"
NOMBRE_RESULTATS = 3

QUESTIONS_EXEMPLES = [
    "Je cherche un concert de jazz à Nice",
    "Une activité pour occuper des enfants à Antibes",
    "Une exposition d'art à Menton",
    "Une visite guidée gratuite d'un village",
    "Un atelier de cuisine",
]


def charger_index(dossier, embeddings):
    """Recharge l'index enregistré. Le paramètre est nécessaire car Faiss/LangChain enregistrent
    avec « pickle » : on ne charge donc que des fichiers que l'on a créés soi-même."""
    return FAISS.load_local(dossier, embeddings, allow_dangerous_deserialization=True)


def rechercher(base, question, k=NOMBRE_RESULTATS, facteur=5):
    """Renvoie les k évènements les plus proches de la question, avec leur distance.

    Un long évènement est découpé en plusieurs chunks qui peuvent arriver tous en tête.
    On demande donc plus de candidats (k x facteur), puis on ne garde que le meilleur
    chunk de chaque évènement, pour proposer des évènements différents.
    """
    candidats = base.similarity_search_with_score(question, k=k * facteur)
    resultats, deja_vus = [], set()
    for document, distance in candidats:  # déjà classés du plus proche au plus loin
        uid = document.metadata["uid"]
        if uid in deja_vus:
            continue
        deja_vus.add(uid)
        resultats.append((document, distance))
        if len(resultats) == k:
            break
    return resultats


def _dedoublonner(candidats, k):
    """Garde le meilleur chunk de chaque évènement, jusqu'à k évènements."""
    resultats, deja_vus = [], set()
    for document, distance in candidats:
        uid = document.metadata["uid"]
        if uid in deja_vus:
            continue
        deja_vus.add(uid)
        resultats.append((document, distance))
        if len(resultats) == k:
            break
    return resultats


def _dernier_dimanche(annee, mois):
    """Date du dernier dimanche du mois (à 01h00 UTC, c'est l'heure du changement d'heure en Europe)."""
    dernier = datetime(annee, mois, calendar.monthrange(annee, mois)[1], 1, 0)
    return dernier - timedelta(days=(dernier.weekday() + 1) % 7)


def date_a_paris(valeur):
    """Date AAAA-MM-JJ d'un horaire enregistré en UTC, vue à Paris.

    Les données notent « 2026-09-17 22:00 UTC » un évènement qui commence à minuit le 18 septembre
    à Paris. Sans cette conversion, ~3 % des évènements auraient un jour d'écart. L'heure d'été
    (UTC+2) va du dernier dimanche de mars au dernier dimanche d'octobre ; le reste de l'année, UTC+1.
    Si la valeur n'est pas une date valide, on renvoie ses 10 premiers caractères (ou « »).
    """
    texte = str(valeur or "")
    try:
        horaire = datetime.fromisoformat(texte)
    except ValueError:
        return texte[:10]
    if horaire.tzinfo is not None:
        horaire = horaire.astimezone(timezone.utc).replace(tzinfo=None)
    debut_ete = _dernier_dimanche(horaire.year, 3)
    fin_ete = _dernier_dimanche(horaire.year, 10)
    decalage = 2 if debut_ete <= horaire < fin_ete else 1
    return (horaire + timedelta(hours=decalage)).date().isoformat()


def aujourdhui_a_paris(maintenant=None):
    """Date du jour AAAA-MM-JJ à Paris, quel que soit le fuseau de l'ordinateur.

    Un conteneur Docker est réglé sur l'heure UTC : entre minuit et 1 h ou 2 h du matin à Paris,
    la date du système y donnerait la veille. On part donc de l'heure UTC et on la convertit à Paris.
    """
    maintenant = maintenant or datetime.now(timezone.utc)
    return date_a_paris(maintenant.isoformat())


def _fin_evenement(metadonnees):
    """Date de fin de l'évènement (heure de Paris) au format AAAA-MM-JJ, ou chaîne vide si elle manque."""
    return date_a_paris(metadonnees.get("lastdate_end"))


def normaliser_nom(texte):
    """Minuscules, sans accents, ponctuation remplacée par des espaces : « Saint-Jean » = « saint jean »."""
    texte = unicodedata.normalize("NFD", str(texte).lower().replace("’", "'"))
    texte = "".join(c for c in texte if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", texte).strip()


def nom_de_ville(ville):
    """Nom de ville comparable : sans parenthèses, accents ni majuscules.

    « ANTIBES », « Antibes » et « Saint-Jeannet (Alpes-Maritimes) » (trois façons d'écrire dans les
    données) deviennent « antibes » et « saint jeannet ».
    """
    return normaliser_nom(re.sub(r"\(.*?\)", "", str(ville)))


def villes_de_la_base(base):
    """Liste des villes présentes dans l'index (lues dans les métadonnées de chaque chunk)."""
    # « docstore._dict » est l'endroit où LangChain range les documents de l'index
    villes = {d.metadata.get("location_city") for d in base.docstore._dict.values()}
    # « Alpes-Maritimes » figure parfois dans la colonne ville : c'est le département, pas une ville
    return sorted(
        v for v in villes
        if isinstance(v, str) and v.strip() and v != "nan" and nom_de_ville(v) != "alpes maritimes"
    )


# Mots qui introduisent un lieu dans une question. Sans eux, « des contes » serait pris pour la ville
# de Contes. (« a » = « à » écrit sans accent, une fois les accents retirés.)
PREPOSITIONS = ("a", "au", "aux", "en", "sur", "dans", "vers", "de", "d", "pres de", "autour de",
                "in", "near", "at", "around")


def detecter_villes(question, villes):
    """Renvoie les villes de la liste citées dans la question, précédées d'une préposition (« à Nice »).

    On ne devine pas : une ville mal écrite (« grase ») n'est pas reconnue, et la recherche se
    fait alors sur toute la base. Toutes les écritures d'une même ville (« NICE », « Nice ») sont
    renvoyées. Si une ville est contenue dans une autre plus longue, on garde la plus longue.
    """
    texte = " " + normaliser_nom(question) + " "
    prepositions = "|".join(re.escape(p) for p in PREPOSITIONS)

    def citee(ville):
        nom = nom_de_ville(ville)
        formes = {nom, re.sub(r"^(le|la|les|l) ", "", nom)} - {""}   # « au Cannet » pour « Le Cannet »
        return any(re.search(rf" (?:{prepositions}) {re.escape(forme)} ", texte) for forme in formes)

    trouvees = [v for v in villes if citee(v)]
    noms = {nom_de_ville(v) for v in trouvees}
    return [
        v for v in trouvees
        if not any(n != nom_de_ville(v) and f" {nom_de_ville(v)} " in f" {n} " for n in noms)
    ]


def rechercher_avec_priorite(base, question, aujourdhui=None, k_futurs=5, k_passes=3, villes=None):
    """Cherche d'abord parmi les évènements à venir ou en cours, puis parmi les évènements passés.

    Dans la base, plus de 96 % des évènements sont déjà passés : sans cette priorité, les
    résultats seraient presque toujours des évènements passés. On renvoie donc les k_futurs
    meilleurs évènements à venir ou en cours, suivis des k_passes meilleurs évènements passés.
    Si `villes` est donné, seuls les évènements de ces villes sont examinés.
    """
    aujourdhui = aujourdhui or aujourdhui_a_paris()
    tout = base.index.ntotal  # on examine toute la base : l'index exact est assez rapide pour cela

    def bonne_ville(m):
        return not villes or m.get("location_city") in villes  # « villes » contient toutes les écritures

    def pas_encore_fini(m):
        return _fin_evenement(m) >= aujourdhui and bonne_ville(m)

    def deja_fini(m):
        return _fin_evenement(m) < aujourdhui and bonne_ville(m)

    futurs = base.similarity_search_with_score(question, k=k_futurs * 5, filter=pas_encore_fini, fetch_k=tout)
    passes = base.similarity_search_with_score(question, k=k_passes * 5, filter=deja_fini, fetch_k=tout)
    return _dedoublonner(futurs, k_futurs) + _dedoublonner(passes, k_passes)


def afficher(question, resultats):
    print("\nQuestion :", question)
    for rang, (document, distance) in enumerate(resultats, start=1):
        m = document.metadata
        print(f"  {rang}. [distance {distance:.3f}] {m['title_fr']} | {m['location_city']} | {m['daterange_fr']}")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv()
    if not os.path.isdir(DOSSIER_INDEX):
        print(f"Le dossier {DOSSIER_INDEX} n'existe pas : construisez d'abord l'index.")
        sys.exit(1)
    base = charger_index(DOSSIER_INDEX, MistralAIEmbeddings(model="mistral-embed"))
    print(f"Index chargé : {base.index.ntotal} vecteurs")

    questions = sys.argv[1:] or QUESTIONS_EXEMPLES
    for question in questions:
        afficher(question, rechercher(base, question))


if __name__ == "__main__":
    main()
