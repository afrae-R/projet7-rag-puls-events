"""Étape 4 (suite) : compare plusieurs nombres de fiches données au modèle (le « top-k ») et choisit le meilleur.

Pourquoi : le chatbot donne à Mistral une liste de fiches (évènements retrouvés par Faiss). Trop peu de fiches :
le bon évènement risque de ne pas y être. Trop de fiches : le modèle reçoit du bruit, peut se tromper, et
chaque question envoie plus de texte (donc coûte plus). Plutôt que de garder 8 + 5 « parce que ça a marché »,
on MESURE.

Les configurations comparées. Chaque configuration donne k_futurs évènements à venir ou en cours, puis
k_passes évènements déjà passés. Le nom est le nombre total de fiches (au maximum).
  k05   3 + 2
  k08   5 + 3
  k10   6 + 4   (le « 10 » dont parle souvent la littérature)
  k13   8 + 5   (la configuration actuelle du chatbot)
  k20  12 + 8
  k33  20 + 13

On mesure d'abord la RÉCUPÉRATION (sans modèle de langage, presque gratuit) : parmi les fiches données, combien
des évènements attendus (colonne titres_attendus) y sont-ils ? Puis, pour quelques configurations, la qualité de
bout en bout avec RAGAS (4 mesures).

RÈGLE DE DÉCISION, fixée AVANT de voir les résultats de Ragas :
  1. on regarde la récupération : le rappel ne peut QU'AUGMENTER quand k augmente (plus de fiches = plus de
     chances d'y trouver l'évènement attendu). Il ne peut donc pas décider seul : il donnerait toujours le
     plus grand k. Il sert à écarter les configurations trop petites, qui perdent des évènements attendus ;
  2. la décision se prend sur la qualité de bout en bout (Ragas), qui mesure aussi le côté « bruit » :
     on garde les configurations à moins de 2 points de la meilleure moyenne Ragas ;
  3. à égalité, on prend la plus petite (moins de fiches : moins de texte envoyé, donc moins cher et moins de bruit).

Historique honnête : une première version de la règle appliquait la marge de 3 points au rappel seul. Après
avoir vu le rappel (et avant de voir les résultats Ragas), nous avons constaté que cette règle choisit
mécaniquement le plus grand k, et nous l'avons corrigée comme ci-dessus.

Usage (dans Docker, avec la clé Mistral dans .env) :
    python -m src.comparer_k mesurer                         # récupération : presque gratuit
    python -m src.comparer_k ragas --configs k05,k13,k33     # Ragas sur quelques configurations
    python -m src.comparer_k synthese                        # tableau final et configuration retenue
"""
import argparse
import os
import sys

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings

from src.comparer_decoupages import (
    _ecrire, _fmt, _lire, _nombre, mesurer_recuperation, resumer_recuperation,
)
from src.evaluer import DATE_REFERENCE, FICHIER_TEST
from src.evaluer_ragas import (
    FICHIER_TEST_FINAL, MESURES, CompteurAppels, charger_cas, creer_embeddings_juge, creer_juge,
    enregistrer as enregistrer_csv, evaluer_avec_ragas, formater_bilan, moyenne, resumer,
)
from src.rag import DOSSIER_INDEX, MODELE_LLM, construire_chaine, creer_llm
from src.rechercher import charger_index

DOSSIER_RESULTATS = "evaluation"
TOLERANCE_RAGAS = 0.02

# nom : (évènements à venir ou en cours, évènements déjà passés)
CONFIGURATIONS = {
    "k05": (3, 2),
    "k08": (5, 3),
    "k10": (6, 4),
    "k13": (8, 5),
    "k20": (12, 8),
    "k33": (20, 13),
}
CONFIGURATION_ACTUELLE = "k13"


class EmbeddingsMemorises(Embeddings):
    """Enveloppe d'un modèle d'embeddings : une même question n'est envoyée qu'une seule fois à Mistral.

    Pourquoi : pour comparer 6 réglages, on pose les mêmes questions 6 fois. Sans mémoire, cela ferait 6 fois
    plus de requêtes (plus lent, et on risque la limite de requêtes du compte Mistral). Les résultats sont
    identiques : pour un même texte, le modèle renvoie les mêmes nombres.
    """

    def __init__(self, embeddings):
        self._embeddings = embeddings
        self._questions = {}

    def embed_query(self, texte):
        if texte not in self._questions:
            self._questions[texte] = self._embeddings.embed_query(texte)
        return self._questions[texte]

    def embed_documents(self, textes):
        return self._embeddings.embed_documents(textes)

    @property
    def nombre_de_requetes(self):
        return len(self._questions)


def total_fiches(nom):
    futurs, passes = CONFIGURATIONS[nom]
    return futurs + passes


def construire_synthese(noms, dossier_resultats=DOSSIER_RESULTATS):
    """Rassemble récupération et Ragas dans un tableau (une ligne par configuration)."""
    recup = _lire(os.path.join(dossier_resultats, "k_recuperation.csv"))
    lignes = []
    for nom in noms:
        r = [{"id": l["id"], "rappel": float(l["rappel"]), "seuil_atteint": l["seuil_atteint"] == "True"}
             for l in recup if l["configuration"] == nom]
        tout, neuves, reglage = (resumer_recuperation(r, p) for p in (None, "H", "Q"))
        ragas = _lire(os.path.join(dossier_resultats, f"ragas_k_{nom}.csv"))
        ragas = [{**l, **{m: _nombre(l[m]) for m, _ in MESURES}} for l in ragas]
        moyennes = [moyenne([l[m] for l in ragas])[0] for m, _ in MESURES] if ragas else []
        moyennes = [m for m in moyennes if m is not None]
        lignes.append({
            # les clés « variante » et « chunks » sont celles que choisir_meilleure attend (ici : configuration, fiches)
            "variante": nom, "chunks": total_fiches(nom),
            "rappel": tout["rappel"], "rappel_neuves_H": neuves["rappel"], "rappel_reglage_Q": reglage["rappel"],
            "seuil_atteint": tout["seuil"],
            "ragas_moyen": (sum(moyennes) / len(moyennes)) if len(moyennes) == len(MESURES) else None,
            **{m: (moyenne([l[m] for l in ragas])[0] if ragas else None) for m, _ in MESURES},
        })
    return lignes


def choisir_configuration(lignes, tolerance_ragas=TOLERANCE_RAGAS):
    """Applique la règle de décision. `lignes` : une par configuration (variante, chunks = nombre de fiches, ragas_moyen).

    Renvoie (ligne choisie ou None, explication en français).
    """
    avec_ragas = [l for l in lignes if l.get("ragas_moyen") is not None]
    if not avec_ragas:
        return None, "Ragas n'est mesuré pour aucune configuration : pas de décision possible."
    meilleur = max(l["ragas_moyen"] for l in avec_ragas)
    gardees = [l for l in avec_ragas if l["ragas_moyen"] >= meilleur - tolerance_ragas]
    explication = [f"Ragas : meilleure moyenne = {meilleur:.2f} ; gardées (à moins de {tolerance_ragas:.2f}) : "
                   + ", ".join(l["variante"] for l in gardees)]
    choix = min(gardees, key=lambda l: l["chunks"])
    if len(gardees) > 1:
        explication.append(f"À égalité, la plus petite (moins de fiches) : {choix['variante']} ({choix['chunks']} fiches).")
    return choix, "\n".join(explication)


def afficher_synthese(lignes):
    entetes = ["variante", "chunks", "rappel", "rappel_neuves_H", "rappel_reglage_Q", "seuil_atteint", "ragas_moyen"] + [m for m, _ in MESURES]
    noms = {"variante": "configuration", "chunks": "fiches"}
    print(" | ".join(f"{noms.get(e, e)[:14]:<14}" for e in entetes))
    for l in lignes:
        print(" | ".join(f"{_fmt(l.get(e)):<14}" for e in entetes))


# ---------------------------------------------------------------- ligne de commande
def _noms(texte):
    noms = list(CONFIGURATIONS) if not texte else [n.strip() for n in texte.split(",")]
    inconnus = [n for n in noms if n not in CONFIGURATIONS]
    if inconnus:
        raise SystemExit(f"Configuration inconnue : {', '.join(inconnus)}. Choix : {', '.join(CONFIGURATIONS)}")
    return noms


def _preparer():
    load_dotenv()
    if not os.getenv("MISTRAL_API_KEY") or os.getenv("MISTRAL_API_KEY") == "votre_cle_api_ici":
        raise SystemExit("La clé Mistral n'est pas renseignée dans le fichier .env.")
    from langchain_mistralai import MistralAIEmbeddings
    return MistralAIEmbeddings(model="mistral-embed")


def commande_mesurer(args):
    embeddings = EmbeddingsMemorises(_preparer())
    cas = charger_cas([FICHIER_TEST, FICHIER_TEST_FINAL])
    base = charger_index(args.dossier_index, embeddings)
    lignes = [l for l in _lire(os.path.join(DOSSIER_RESULTATS, "k_recuperation.csv")) if l["configuration"] not in _noms(args.configs)]
    for nom in _noms(args.configs):
        futurs, passes = CONFIGURATIONS[nom]
        mesures = mesurer_recuperation(base, cas, DATE_REFERENCE, futurs, passes)
        lignes += [{"configuration": nom, **m} for m in mesures]
        tout = resumer_recuperation(mesures)
        print(f"{nom} ({futurs} + {passes} fiches) rappel {tout['rappel']:.2f} | seuil atteint {tout['seuil']:.2f} | {tout['questions']} questions")
    _ecrire(lignes, os.path.join(DOSSIER_RESULTATS, "k_recuperation.csv"))
    print(f"Questions envoyées à Mistral : {embeddings.nombre_de_requetes} (une seule fois chacune)")


def commande_ragas(args):
    embeddings = _preparer()
    cas = charger_cas([FICHIER_TEST, FICHIER_TEST_FINAL], args.limite)
    base = charger_index(args.dossier_index, embeddings)
    compteur = CompteurAppels()
    juge, emb_juge = creer_juge(compteur, args.modele_juge), creer_embeddings_juge()
    for nom in _noms(args.configs):
        futurs, passes = CONFIGURATIONS[nom]
        print(f"\n=== {nom} ({futurs} + {passes} fiches) : {len(cas)} questions ===")
        chaine = construire_chaine(base, creer_llm(), k_futurs=futurs, k_passes=passes)
        lignes = evaluer_avec_ragas(chaine, cas, juge, emb_juge, DATE_REFERENCE, args.travailleurs)
        print("   ", formater_bilan(resumer(lignes)))
        enregistrer_csv(lignes, os.path.join(DOSSIER_RESULTATS, f"ragas_k_{nom}.csv"))
    print(f"\nAppels au correcteur : {compteur.appels} | tokens envoyés : {compteur.tokens_entree} | "
          f"tokens reçus : {compteur.tokens_sortie}")


def commande_synthese(args):
    lignes = construire_synthese(_noms(args.configs))
    afficher_synthese(lignes)
    choix, explication = choisir_configuration(lignes)
    print("\nRègle de décision (voir l'en-tête du fichier comparer_k.py) :\n" + explication)
    print(f"\nConfiguration retenue : {choix['variante'] if choix else 'aucune'}")
    _ecrire([{k: ("" if v is None else v) for k, v in l.items()} for l in lignes],
            os.path.join(DOSSIER_RESULTATS, "comparaison_k.csv"))
    print("Tableau enregistré :", os.path.join(DOSSIER_RESULTATS, "comparaison_k.csv"))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    lecteur = argparse.ArgumentParser(description="Compare plusieurs nombres de fiches données au modèle (top-k).")
    sous = lecteur.add_subparsers(dest="commande", required=True)
    for nom, fonction, aide in [
        ("mesurer", commande_mesurer, "mesure la récupération (presque gratuit)"),
        ("ragas", commande_ragas, "évalue des configurations avec Ragas (appelle le correcteur)"),
        ("synthese", commande_synthese, "tableau final et configuration retenue"),
    ]:
        p = sous.add_parser(nom, help=aide)
        p.add_argument("--configs", default="", help="liste séparée par des virgules (défaut : toutes)")
        p.add_argument("--dossier-index", default=DOSSIER_INDEX)
        if nom == "ragas":
            p.add_argument("--limite", type=int, default=None, help="ne traiter que les N premières questions (essai)")
            p.add_argument("--travailleurs", type=int, default=1)
            p.add_argument("--modele-juge", default=MODELE_LLM)
        p.set_defaults(fonction=fonction)
    args = lecteur.parse_args()
    args.fonction(args)


if __name__ == "__main__":
    main()
