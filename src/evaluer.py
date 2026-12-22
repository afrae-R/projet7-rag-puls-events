"""Étape 4 : évalue le chatbot sur le jeu de test annoté (evaluation/jeu_de_test_annote.csv).

Pour chaque question, on compare la réponse du chatbot à ce que l'humain a annoté :
les évènements qui doivent être cités, une phrase attendue, une phrase interdite.
On obtient une classification « correcte / partiellement correcte / incorrecte »
(l'une des trois méthodes proposées par l'énoncé : la classification manuelle).

Ce classement automatique est un PREMIER TRI : il ne peut pas repérer une information
inventée (par exemple un genre musical absent de la description). C'est pourquoi le fichier de
résultats contient une colonne « verdict_humain » à remplir après relecture.

Usage :
    python -m src.evaluer
    python -m src.evaluer --k-futurs 8 --sortie evaluation/resultats_k8.csv
    python -m src.evaluer --jeu evaluation/jeu_de_test_final.csv --sortie evaluation/resultats_final.csv
"""
import argparse
import csv
import os
import re
import sys
import unicodedata

from dotenv import load_dotenv
from langchain_mistralai import MistralAIEmbeddings

from src.rag import EVENEMENTS_A_VENIR, EVENEMENTS_PASSES, construire_chaine, creer_llm, repondre
from src.rechercher import DOSSIER_INDEX, charger_index

FICHIER_TEST = os.path.join("evaluation", "jeu_de_test_annote.csv")
FICHIER_RESULTATS = os.path.join("evaluation", "resultats_evaluation.csv")
# Date fixe : le statut « à venir / déjà passé » d'un évènement dépend de la date du jour.
# Les réponses attendues ont été écrites pour cette date, donc on évalue toujours avec elle.
DATE_REFERENCE = "2026-12-13"

CORRECTE = "correcte"
PARTIELLE = "partiellement correcte"
INCORRECTE = "incorrecte"


def normaliser(texte):
    """Minuscules, sans accents, apostrophes simples : pour comparer « Évènement » et « evenement »."""
    texte = str(texte).replace("’", "'").replace("œ", "oe")
    texte = unicodedata.normalize("NFD", texte.lower())
    return "".join(c for c in texte if unicodedata.category(c) != "Mn")


def charger_jeu_de_test(chemin=FICHIER_TEST):
    """Lit le fichier CSV annoté et renvoie une liste de dictionnaires (une ligne = une question)."""
    with open(chemin, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def separer_titres(cellule):
    """Transforme « titre A || titre B » en liste de titres normalisés."""
    return [normaliser(t.strip()) for t in cellule.split("||") if t.strip()]


def classer(reponse, titres_attendus, seuil, phrase_attendue, phrase_interdite):
    """Classe une réponse. Renvoie (verdict, liste des titres trouvés, explication).

    Règles :
    - une phrase interdite présente dans la réponse -> incorrecte ;
    - on compte les titres attendus cités : au moins `seuil` -> bon ; au moins un -> partiel ; aucun -> raté ;
    - si une phrase attendue manque, la réponse est déclassée d'un cran.
    """
    texte = normaliser(reponse)
    titres = separer_titres(titres_attendus)
    trouves = [t for t in titres if t in texte]

    if phrase_interdite and re.search(normaliser(phrase_interdite), texte):
        return INCORRECTE, trouves, "contient une phrase interdite"

    if not titres:
        niveau = 2
    elif len(trouves) >= int(seuil or len(titres)):
        niveau = 2
    elif trouves:
        niveau = 1
    else:
        niveau = 0

    explication = f"{len(trouves)}/{len(titres)} évènements attendus cités" if titres else "aucun évènement attendu"
    if phrase_attendue and not re.search(normaliser(phrase_attendue), texte):
        niveau -= 1
        explication += " ; phrase attendue absente"
    return [INCORRECTE, PARTIELLE, CORRECTE][max(niveau, 0)], trouves, explication


def evaluer(chaine, cas, aujourdhui=DATE_REFERENCE):
    """Pose chaque question au chatbot et classe la réponse. Renvoie la liste des résultats."""
    resultats = []
    for ligne in cas:
        try:
            sortie = repondre(ligne["question"], chaine, aujourdhui)
            verdict, _trouves, explication = classer(
                sortie["reponse"], ligne["titres_attendus"], ligne["seuil"],
                ligne["phrase_attendue"], ligne["phrase_interdite"],
            )
        except Exception as erreur:  # une panne sur une question ne doit pas perdre les autres
            sortie = {"reponse": f"ERREUR : {type(erreur).__name__}", "sources": []}
            verdict, explication = INCORRECTE, "aucune réponse : une erreur est survenue"
        resultats.append({
            "id": ligne["id"], "categorie": ligne["categorie"], "question": ligne["question"],
            "reponse_obtenue": sortie["reponse"], "verdict_auto": verdict, "explication": explication,
            "evenements_fournis": " | ".join(f"{s['titre']} ({s['ville']})" for s in sortie["sources"]),
            "verdict_humain": "", "commentaire": "",
        })
    return resultats


def compter(resultats):
    """Compte les verdicts automatiques."""
    return {v: sum(1 for r in resultats if r["verdict_auto"] == v) for v in (CORRECTE, PARTIELLE, INCORRECTE)}


def enregistrer(resultats, chemin):
    """Écrit les résultats dans un fichier CSV (ouvrable avec Excel)."""
    dossier = os.path.dirname(chemin)
    if dossier:
        os.makedirs(dossier, exist_ok=True)
    with open(chemin, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(resultats[0].keys()))
        w.writeheader()
        w.writerows(resultats)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parseur = argparse.ArgumentParser(description="Évalue le chatbot sur le jeu de test annoté.")
    parseur.add_argument("--k-futurs", type=int, default=EVENEMENTS_A_VENIR)
    parseur.add_argument("--k-passes", type=int, default=EVENEMENTS_PASSES)
    parseur.add_argument("--sortie", default=FICHIER_RESULTATS)
    parseur.add_argument("--jeu", default=FICHIER_TEST, help="fichier CSV des questions annotées")
    args = parseur.parse_args()

    load_dotenv()
    if not os.path.isdir(DOSSIER_INDEX):
        print(f"Le dossier {DOSSIER_INDEX} n'existe pas : construisez d'abord l'index.")
        sys.exit(1)
    base = charger_index(DOSSIER_INDEX, MistralAIEmbeddings(model="mistral-embed"))
    chaine = construire_chaine(base, creer_llm(), args.k_futurs, args.k_passes)

    cas = charger_jeu_de_test(args.jeu)
    print(f"{len(cas)} questions, date de référence {DATE_REFERENCE}, "
          f"évènements fournis au modèle : {args.k_futurs} à venir + {args.k_passes} passés\n")
    resultats = evaluer(chaine, cas)
    for r in resultats:
        print(f"{r['id']} | {r['verdict_auto']:<22} | {r['explication']:<48} | {r['question']}")
    bilan = compter(resultats)
    print(f"\nBilan : {bilan[CORRECTE]} correcte(s), {bilan[PARTIELLE]} partiellement correcte(s), "
          f"{bilan[INCORRECTE]} incorrecte(s) sur {len(resultats)}")
    enregistrer(resultats, args.sortie)
    print(f"Résultats détaillés : {args.sortie}")


if __name__ == "__main__":
    main()
