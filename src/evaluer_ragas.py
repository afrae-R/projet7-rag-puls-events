"""Étape 4 (suite) : évalue le chatbot avec RAGAS, en plus de notre classement manuel.

Ragas est une bibliothèque qui NOTE un système RAG avec un modèle de langage « correcteur »
(ici un modèle Mistral). Pour chaque question, on lui donne :
  - la question ;
  - la réponse du chatbot ;
  - les fiches d'évènements que le chatbot a reçues (les « contextes ») ;
  - la réponse attendue, écrite à la main (colonne reponse_attendue du jeu de test).

Les quatre mesures (chacune entre 0 et 1, 1 = parfait) :
  - fidelite            (faithfulness) : tout ce que dit la réponse est-il appuyé par les fiches reçues ?
  - pertinence_reponse  (answer relevancy) : la réponse répond-elle à la question posée ?
  - precision_contexte  (context precision) : les fiches utiles sont-elles placées avant les fiches inutiles ?
  - rappel_contexte     (context recall) : les fiches reçues contiennent-elles de quoi écrire la réponse attendue ?

Précautions :
  - le correcteur est un modèle de langage : ses notes peuvent varier d'une exécution à l'autre ;
  - par défaut, le correcteur est le même modèle que le chatbot (mistral-small-2603) : un modèle
    a tendance à bien noter ses propres productions. Option --modele-juge pour en choisir un autre ;
  - une mesure peut être « vide » (aucune note) quand elle n'a pas de sens, par exemple la fidélité d'une
    réponse « Je n'ai rien trouvé » qui n'affirme rien : ces cas sont comptés à part, pas remplacés par 0.

Usage (dans Docker, avec la clé Mistral dans .env) :
    python -m src.evaluer_ragas --limite 2          # essai sur 2 questions : mesure aussi le nombre d'appels
    python -m src.evaluer_ragas                     # les 23 questions (14 de réglage + 9 neuves)
    python -m src.evaluer_ragas --dossier-index index_variantes/B_400_50 --sortie evaluation/ragas_B.csv
"""
import argparse
import csv
import math
import os
import sys
import warnings

# Ragas envoie par défaut des statistiques d'usage anonymes sur Internet : on le désactive AVANT l'import.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
warnings.filterwarnings("ignore", category=DeprecationWarning)

from dotenv import load_dotenv  # noqa: E402
from langchain_core.callbacks import BaseCallbackHandler  # noqa: E402

from src.evaluer import DATE_REFERENCE, FICHIER_TEST, charger_jeu_de_test, classer  # noqa: E402
from src.rag import MODELE_LLM, construire_chaine, creer_llm, repondre  # noqa: E402
from src.rechercher import DOSSIER_INDEX, charger_index  # noqa: E402

FICHIER_TEST_FINAL = os.path.join("evaluation", "jeu_de_test_final.csv")
FICHIER_SORTIE = os.path.join("evaluation", "resultats_ragas.csv")

# (nom lisible dans nos fichiers, nom de la colonne produite par Ragas)
MESURES = [
    ("fidelite", "faithfulness"),
    ("pertinence_reponse", "answer_relevancy"),
    ("precision_contexte", "llm_context_precision_with_reference"),
    ("rappel_contexte", "context_recall"),
]


class CompteurAppels(BaseCallbackHandler):
    """Compte les appels au modèle correcteur et les « tokens » (morceaux de texte facturés)."""

    def __init__(self):
        self.appels = 0
        self.tokens_entree = 0
        self.tokens_sortie = 0

    def on_llm_end(self, response, **kwargs):
        self.appels += 1
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                self.tokens_entree += int(usage.get("input_tokens", 0) or 0)
                self.tokens_sortie += int(usage.get("output_tokens", 0) or 0)


def _vide(valeur):
    return valeur is None or (isinstance(valeur, float) and math.isnan(valeur))


def moyenne(valeurs):
    """Moyenne en ignorant les notes absentes. Renvoie (moyenne ou None, nombre de notes, nombre total)."""
    presentes = [float(v) for v in valeurs if not _vide(v)]
    if not presentes:
        return None, 0, len(list(valeurs))
    return sum(presentes) / len(presentes), len(presentes), len(list(valeurs))


def recueillir(chaine, cas, aujourdhui=DATE_REFERENCE):
    """Pose chaque question au chatbot. Garde la réponse, les contextes et le classement manuel automatique."""
    echantillons = []
    for ligne in cas:
        try:
            sortie = repondre(ligne["question"], chaine, aujourdhui)
            verdict, _trouves, explication = classer(
                sortie["reponse"], ligne["titres_attendus"], ligne["seuil"],
                ligne["phrase_attendue"], ligne["phrase_interdite"],
            )
            erreur = ""
        except Exception as e:  # une panne sur une question ne doit pas perdre les autres
            sortie = {"reponse": "", "contextes": []}
            verdict, explication, erreur = "incorrecte", "aucune réponse : une erreur est survenue", type(e).__name__
        echantillons.append({
            "id": ligne["id"], "categorie": ligne["categorie"], "question": ligne["question"],
            "reponse": sortie["reponse"], "contextes": sortie.get("contextes", []),
            "reference": ligne["reponse_attendue"],
            "verdict_auto": verdict, "explication": explication, "erreur": erreur,
        })
    return echantillons


def additionner_utilisations(sorties, nom_modele):
    """Additionne les compteurs d'utilisation (tokens) de plusieurs appels envoyés ensemble.

    Pourquoi ce code existe : la mesure « pertinence de la réponse » demande 3 variantes d'une même
    question, donc 3 appels groupés. La bibliothèque langchain-mistralai (version 1.2.0) additionne alors
    les compteurs renvoyés par Mistral avec « += ». Or Mistral renvoie aussi des compteurs imbriqués
    (par exemple un dictionnaire de détails) : l'addition de deux dictionnaires provoque une erreur
    (TypeError) et la note reste vide. Ici on additionne seulement les nombres et on laisse de côté le reste.
    """
    total = {}
    for sortie in sorties:
        if sortie is None:
            continue
        for cle, valeur in (sortie.get("token_usage") or {}).items():
            if isinstance(valeur, bool) or not isinstance(valeur, (int, float)):
                continue
            total[cle] = total.get(cle, 0) + valeur
    return {"token_usage": total, "model_name": nom_modele}


def creer_juge(compteur, modele=MODELE_LLM):
    """Le modèle correcteur de Ragas : un modèle Mistral, température 0 (le plus régulier possible)."""
    from langchain_mistralai import ChatMistralAI
    from ragas.llms import LangchainLLMWrapper

    class ChatMistralCorrige(ChatMistralAI):
        """Même modèle, avec l'addition des compteurs réparée (voir additionner_utilisations)."""

        def _combine_llm_outputs(self, llm_outputs):
            return additionner_utilisations(llm_outputs, self.model)

    return LangchainLLMWrapper(ChatMistralCorrige(model=modele, temperature=0, callbacks=[compteur]))


def creer_embeddings_juge():
    """Les vecteurs utilisés par la mesure « pertinence de la réponse »."""
    from langchain_mistralai import MistralAIEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    return LangchainEmbeddingsWrapper(MistralAIEmbeddings(model="mistral-embed"))


def noter(echantillons, juge, embeddings, travailleurs=2):
    """Calcule les 4 mesures Ragas pour chaque question. Renvoie une liste de dictionnaires (même ordre)."""
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.metrics._answer_relevance import ResponseRelevancy
    from ragas.metrics._context_precision import LLMContextPrecisionWithReference
    from ragas.metrics._context_recall import LLMContextRecall
    from ragas.metrics._faithfulness import Faithfulness
    from ragas.run_config import RunConfig

    notes = [{nom: None for nom, _ in MESURES} for _ in echantillons]
    valides = [i for i, e in enumerate(echantillons) if not e["erreur"] and e["contextes"]]
    if not valides:
        return notes

    donnees = EvaluationDataset(samples=[
        SingleTurnSample(
            user_input=echantillons[i]["question"], response=echantillons[i]["reponse"],
            retrieved_contexts=echantillons[i]["contextes"], reference=echantillons[i]["reference"],
        ) for i in valides
    ])
    resultat = evaluate(
        donnees,
        metrics=[Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall()],
        llm=juge, embeddings=embeddings, show_progress=False, raise_exceptions=False,
        # peu de requêtes en parallèle : les comptes Mistral limitent le nombre de requêtes par seconde
        run_config=RunConfig(max_workers=travailleurs, timeout=180, max_retries=6),
    )
    tableau = resultat.to_pandas()
    for position, i in enumerate(valides):
        for nom, colonne in MESURES:
            valeur = tableau[colonne].iloc[position] if colonne in tableau.columns else None
            notes[i][nom] = None if _vide(valeur) else float(valeur)
    return notes


def evaluer_avec_ragas(chaine, cas, juge, embeddings, aujourdhui=DATE_REFERENCE, travailleurs=2):
    """Pose les questions puis les note. Renvoie une ligne de résultats par question."""
    echantillons = recueillir(chaine, cas, aujourdhui)
    notes = noter(echantillons, juge, embeddings, travailleurs)
    lignes = []
    for e, n in zip(echantillons, notes):
        ligne = {
            "id": e["id"], "categorie": e["categorie"], "question": e["question"],
            "reponse_obtenue": e["reponse"], "nombre_contextes": len(e["contextes"]),
            "verdict_auto": e["verdict_auto"], "explication": e["explication"], "erreur": e["erreur"],
        }
        ligne.update(n)
        lignes.append(ligne)
    return lignes


def resumer(lignes, prefixe=None):
    """Moyennes des 4 mesures (et nombre de notes présentes). prefixe : « H » (questions neuves) ou « Q » (réglage)."""
    choisies = [l for l in lignes if prefixe is None or l["id"].startswith(prefixe)]
    bilan = {}
    for nom, _ in MESURES:
        m, presentes, total = moyenne([l[nom] for l in choisies])
        bilan[nom] = {"moyenne": m, "notes": presentes, "questions": total}
    return bilan


def formater_bilan(bilan):
    morceaux = []
    for nom, _ in MESURES:
        b = bilan[nom]
        valeur = "  -  " if b["moyenne"] is None else f"{b['moyenne']:.2f}"
        morceaux.append(f"{nom} {valeur} ({b['notes']}/{b['questions']})")
    return " | ".join(morceaux)


def enregistrer(lignes, chemin):
    dossier = os.path.dirname(chemin)
    if dossier:
        os.makedirs(dossier, exist_ok=True)
    with open(chemin, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0].keys()))
        w.writeheader()
        w.writerows(lignes)


def charger_cas(fichiers, limite=None):
    cas = []
    for fichier in fichiers:
        cas.extend(charger_jeu_de_test(fichier))
    return cas[:limite] if limite else cas


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    lecteur = argparse.ArgumentParser(description="Évalue le chatbot avec Ragas.")
    lecteur.add_argument("--jeu", action="append", help="fichier CSV annoté (répétable). Défaut : les deux jeux")
    lecteur.add_argument("--dossier-index", default=DOSSIER_INDEX)
    lecteur.add_argument("--sortie", default=FICHIER_SORTIE)
    lecteur.add_argument("--limite", type=int, default=None, help="ne traiter que les N premières questions (essai)")
    lecteur.add_argument("--travailleurs", type=int, default=2, help="requêtes en parallèle vers Mistral")
    lecteur.add_argument("--modele-juge", default=MODELE_LLM)
    args = lecteur.parse_args()

    load_dotenv()
    if not os.getenv("MISTRAL_API_KEY") or os.getenv("MISTRAL_API_KEY") == "votre_cle_api_ici":
        print("La clé Mistral n'est pas renseignée dans le fichier .env.")
        sys.exit(1)
    if not os.path.isdir(args.dossier_index):
        print(f"Le dossier {args.dossier_index} n'existe pas : construisez d'abord l'index.")
        sys.exit(1)

    from langchain_mistralai import MistralAIEmbeddings
    base = charger_index(args.dossier_index, MistralAIEmbeddings(model="mistral-embed"))
    chaine = construire_chaine(base, creer_llm())
    cas = charger_cas(args.jeu or [FICHIER_TEST, FICHIER_TEST_FINAL], args.limite)
    print(f"{len(cas)} questions | index : {args.dossier_index} | correcteur : {args.modele_juge} | "
          f"date de référence {DATE_REFERENCE}\n")

    compteur = CompteurAppels()
    lignes = evaluer_avec_ragas(chaine, cas, creer_juge(compteur, args.modele_juge), creer_embeddings_juge(),
                                DATE_REFERENCE, args.travailleurs)
    for l in lignes:
        notes = " ".join("  -  " if l[n] is None else f"{l[n]:.2f}" for n, _ in MESURES)
        print(f"{l['id']} | {l['verdict_auto']:<22} | {notes} | {l['question'][:60]}")
    print("\nOrdre des notes : fidélité, pertinence, précision du contexte, rappel du contexte")
    print("TOUTES :", formater_bilan(resumer(lignes)))
    if any(l["id"].startswith("H") for l in lignes):
        print("NEUVES (H) :", formater_bilan(resumer(lignes, "H")))
    if any(l["id"].startswith("Q") for l in lignes):
        print("RÉGLAGE (Q) :", formater_bilan(resumer(lignes, "Q")))
    print(f"\nAppels au correcteur : {compteur.appels} | tokens envoyés : {compteur.tokens_entree} | "
          f"tokens reçus : {compteur.tokens_sortie}")
    enregistrer(lignes, args.sortie)
    print("Résultats détaillés :", args.sortie)


if __name__ == "__main__":
    main()
