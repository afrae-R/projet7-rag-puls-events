"""Étape 3 (suite) : compare plusieurs techniques de découpage (chunking) et choisit la meilleure.

Pourquoi : le découpage décide de ce que Faiss peut retrouver. Un morceau trop petit perd le contexte ;
un morceau trop grand mélange plusieurs idées dans un seul vecteur. Plutôt que de garder 700 caractères
« parce que ça semble raisonnable », on MESURE.

Les 12 variantes comparées. Deux choses varient : la TECHNIQUE (comment on coupe) et la TAILLE
maximale d'un morceau de description, en caractères (voir techniques_decoupage.py pour le détail) :
  A_700_100, B_400_50, C_1000_150   technique récursive (LangChain), trois tailles (A = départ du projet)
  D_evenement_entier                pas de découpage : un évènement = un morceau
  N_400_50, N_700_100, N_1000_150   technique naïve : on coupe tous les N caractères, trois tailles
  P_400, P_700, P_1000              technique par phrases entières, regroupées jusqu'à la taille maximale
  SEM_p80, SEM_p95                  technique sémantique : on coupe où le sens change entre deux phrases
                                    (p80 : on coupe aux 20 % de frontières les plus marquées ; p95 : aux 5 %)

Pour chaque variante on construit un index séparé (dossier index_variantes/<nom>), puis on mesure :
  1. la RÉCUPÉRATION (sans modèle correcteur) : parmi les évènements donnés au modèle, combien de ceux
     que l'humain attendait (colonne titres_attendus) y sont-ils ? C'est objectif et presque gratuit ;
  2. la qualité de bout en bout avec RAGAS (4 mesures, voir evaluer_ragas.py) et notre classement automatique.

RÈGLE DE DÉCISION, fixée AVANT de voir les résultats (pour ne pas choisir ce qui nous arrange) :
  1. on garde les variantes dont le rappel des évènements attendus est à moins de 3 points du meilleur ;
  2. parmi elles, si Ragas a été mesuré pour toutes, on garde celles à moins de 2 points de la meilleure
     moyenne Ragas ;
  3. à égalité, on prend la plus simple : celle qui a le moins de morceaux.

Historique à dire dans le rapport : la règle ci-dessus a été fixée quand il n'y avait que 4 variantes (A à D).
Les 8 variantes N, P et SEM ont été ajoutées ensuite, à la demande du mentor (comparer plusieurs techniques),
APRÈS avoir vu les résultats de A à D, mais la règle n'a pas changé. Plus on compare de variantes, plus il est
probable que l'une d'elles gagne par hasard : un écart de quelques centièmes ne prouve rien.

Limite à dire dans le rapport : la consigne du chatbot et le nombre d'évènements donnés au modèle ont été
réglés avec la variante A sur les questions Q01 à Q14 ; cette variante part donc avec un léger avantage sur ces
questions. Les 9 questions neuves (H01 à H09) sont plus équitables mais peu nombreuses.

Usage (dans Docker, avec la clé Mistral dans .env) :
    python -m src.comparer_decoupages construire        # construit les index (quelques centimes par variante)
    python -m src.comparer_decoupages mesurer           # récupération : presque gratuit
    python -m src.comparer_decoupages ragas --limite 2  # essai Ragas sur 2 questions par variante
    python -m src.comparer_decoupages ragas             # Ragas complet (appelle beaucoup le correcteur)
    python -m src.comparer_decoupages synthese          # tableau final et variante choisie
    python -m src.comparer_decoupages ecart --a P_1000 --b D_evenement_entier   # l'écart entre deux variantes est-il solide ?
"""
import argparse
import csv
import math
import os
import random
import sys

import pandas as pd
from dotenv import load_dotenv

from src.construire_index import construire_index, documents_depuis_tableau, verifier_index
from src.decouper_evenements import FICHIER_ENTREE, decouper_tous
from src.evaluer import DATE_REFERENCE, FICHIER_TEST, normaliser, separer_titres
from src.evaluer_ragas import (
    FICHIER_TEST_FINAL, MESURES, CompteurAppels, charger_cas, creer_embeddings_juge, creer_juge,
    enregistrer as enregistrer_csv, evaluer_avec_ragas, formater_bilan, moyenne, resumer,
)
from src.rag import EVENEMENTS_A_VENIR, EVENEMENTS_PASSES, MODELE_LLM, construire_chaine, creer_llm, preparer_evenements
from src.techniques_decoupage import creer_decoupeur_technique
from src.rechercher import charger_index, detecter_villes, rechercher_avec_priorite, villes_de_la_base

DOSSIER_VARIANTES = "index_variantes"
DOSSIER_RESULTATS = "evaluation"

# nom : technique, taille maximale d'un morceau (caractères), chevauchement (caractères), percentile (sémantique)
VARIANTES = {
    "A_700_100": {"technique": "recursive", "taille": 700, "chevauchement": 100, "percentile": None,
                  "description": "récursive, 700 caractères, chevauchement 100 (variante de départ)"},
    "B_400_50": {"technique": "recursive", "taille": 400, "chevauchement": 50, "percentile": None,
                 "description": "récursive, 400 caractères, chevauchement 50"},
    "C_1000_150": {"technique": "recursive", "taille": 1000, "chevauchement": 150, "percentile": None,
                   "description": "récursive, 1000 caractères, chevauchement 150"},
    "D_evenement_entier": {"technique": "entier", "taille": 100000, "chevauchement": 0, "percentile": None,
                           "description": "pas de découpage : un évènement = un morceau (variante retenue)"},
    "N_400_50": {"technique": "naive", "taille": 400, "chevauchement": 50, "percentile": None,
                 "description": "naïve (taille fixe), 400 caractères, chevauchement 50"},
    "N_700_100": {"technique": "naive", "taille": 700, "chevauchement": 100, "percentile": None,
                  "description": "naïve (taille fixe), 700 caractères, chevauchement 100"},
    "N_1000_150": {"technique": "naive", "taille": 1000, "chevauchement": 150, "percentile": None,
                   "description": "naïve (taille fixe), 1000 caractères, chevauchement 150"},
    "P_400": {"technique": "phrases", "taille": 400, "chevauchement": 0, "percentile": None,
              "description": "phrases entières regroupées jusqu'à 400 caractères"},
    "P_700": {"technique": "phrases", "taille": 700, "chevauchement": 0, "percentile": None,
              "description": "phrases entières regroupées jusqu'à 700 caractères"},
    "P_1000": {"technique": "phrases", "taille": 1000, "chevauchement": 0, "percentile": None,
               "description": "phrases entières regroupées jusqu'à 1000 caractères"},
    "SEM_p80": {"technique": "semantique", "taille": 1500, "chevauchement": 0, "percentile": 80,
                "description": "sémantique : coupe aux 20 % de frontières de sens les plus marquées (max 1500 car.)"},
    "SEM_p95": {"technique": "semantique", "taille": 1500, "chevauchement": 0, "percentile": 95,
                "description": "sémantique : coupe aux 5 % de frontières de sens les plus marquées (max 1500 car.)"},
}

TOLERANCE_RAPPEL = 0.03
TOLERANCE_RAGAS = 0.02


def _chemin(nom, suffixe):
    return os.path.join(DOSSIER_RESULTATS, f"{suffixe}_{nom}.csv" if nom else f"{suffixe}.csv")


def construire_variante(nom, propre, embeddings, dossier_base=DOSSIER_VARIANTES, afficher=print):
    """Découpe, vectorise et indexe une variante. Renvoie ses statistiques."""
    v = VARIANTES[nom]
    decoupeur = creer_decoupeur_technique(
        v["technique"], v["taille"], v["chevauchement"], embeddings=embeddings, percentile=v["percentile"])
    if hasattr(decoupeur, "calibrer"):  # technique sémantique : seuil de coupure calculé sur tout le jeu de données
        seuil = decoupeur.calibrer([str(d) for d in propre["description"].dropna()])
        afficher(f"   seuil de coupure sémantique (percentile {v['percentile']}) : {seuil}")
    chunks = decouper_tous(propre, decoupeur)
    documents = documents_depuis_tableau(chunks)
    base = construire_index(documents, embeddings, afficher=afficher)
    verifier_index(base, len(documents))
    dossier = os.path.join(dossier_base, nom)
    os.makedirs(dossier, exist_ok=True)
    base.save_local(dossier)
    longueurs = chunks["texte"].str.len()
    return {
        "variante": nom, "technique": v["technique"], "taille": v["taille"], "chevauchement": v["chevauchement"],
        "chunks": len(chunks), "longueur_moyenne": round(float(longueurs.mean())), "longueur_max": int(longueurs.max()),
    }


def mesurer_recuperation(base, cas, aujourdhui=DATE_REFERENCE, k_futurs=EVENEMENTS_A_VENIR, k_passes=EVENEMENTS_PASSES):
    """Pour chaque question : les évènements attendus font-ils partie de ceux donnés au modèle ?

    Même chemin que le chatbot (ville détectée, évènements à venir d'abord), mais SANS appeler le modèle de langage.
    """
    villes_connues = villes_de_la_base(base)
    lignes = []
    for ligne in cas:
        attendus = separer_titres(ligne["titres_attendus"])
        if not attendus:  # question sans évènement attendu (hors sujet, rien à trouver) : rien à mesurer ici
            continue
        villes = detecter_villes(ligne["question"], villes_connues)
        resultats = rechercher_avec_priorite(base, ligne["question"], aujourdhui, k_futurs, k_passes, villes)
        titres = [normaliser(f["titre"]) for f in preparer_evenements(resultats, aujourdhui)]
        trouves = [t for t in attendus if any(t in titre for titre in titres)]
        seuil = int(ligne["seuil"] or len(attendus))
        lignes.append({
            "id": ligne["id"], "attendus": len(attendus), "retrouves": len(trouves),
            "rappel": len(trouves) / len(attendus), "seuil_atteint": len(trouves) >= seuil,
        })
    return lignes


def resumer_recuperation(lignes, prefixe=None):
    """Rappel moyen et part des questions où le seuil d'évènements attendus est atteint."""
    choisies = [l for l in lignes if prefixe is None or l["id"].startswith(prefixe)]
    if not choisies:
        return {"questions": 0, "rappel": None, "seuil": None}
    return {
        "questions": len(choisies),
        "rappel": sum(l["rappel"] for l in choisies) / len(choisies),
        "seuil": sum(1 for l in choisies if l["seuil_atteint"]) / len(choisies),
    }


def choisir_meilleure(lignes, tolerance_rappel=TOLERANCE_RAPPEL, tolerance_ragas=TOLERANCE_RAGAS):
    """Applique la règle de décision. `lignes` : une par variante, avec variante, chunks, rappel, ragas_moyen.

    Renvoie (ligne choisie ou None, explication en français).
    """
    candidats = [l for l in lignes if l.get("rappel") is not None]
    if not candidats:
        return None, "Aucune mesure de récupération disponible."
    explication = []
    meilleur = max(l["rappel"] for l in candidats)
    en_tete = [l for l in candidats if l["rappel"] >= meilleur - tolerance_rappel]
    explication.append(f"1. Rappel : meilleur = {meilleur:.2f} ; gardées (à moins de {tolerance_rappel:.2f}) : "
                       + ", ".join(l["variante"] for l in en_tete))
    if len(en_tete) > 1 and all(l.get("ragas_moyen") is not None for l in en_tete):
        meilleur_ragas = max(l["ragas_moyen"] for l in en_tete)
        en_tete = [l for l in en_tete if l["ragas_moyen"] >= meilleur_ragas - tolerance_ragas]
        explication.append(f"2. Ragas : meilleure moyenne = {meilleur_ragas:.2f} ; gardées (à moins de {tolerance_ragas:.2f}) : "
                           + ", ".join(l["variante"] for l in en_tete))
    elif len(en_tete) > 1:
        explication.append("2. Ragas non mesuré pour toutes les variantes restantes : étape ignorée.")
    choix = min(en_tete, key=lambda l: l["chunks"])
    if len(en_tete) > 1:
        explication.append(f"3. À égalité, la plus simple (moins de morceaux) : {choix['variante']} ({choix['chunks']} morceaux).")
    return choix, "\n".join(explication)


def _ecrire(lignes, chemin):
    if not lignes:
        return
    os.makedirs(os.path.dirname(chemin) or ".", exist_ok=True)
    with open(chemin, "w", encoding="utf-8-sig", newline="") as f:
        colonnes = list(dict.fromkeys(cle for ligne in lignes for cle in ligne))  # les anciennes lignes n'ont pas « technique »
        w = csv.DictWriter(f, fieldnames=colonnes, restval="")
        w.writeheader()
        w.writerows(lignes)


def _lire(chemin):
    if not os.path.isfile(chemin):
        return []
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _nombre(texte):
    return None if texte in (None, "", "None") else float(texte)


def construire_synthese(noms, dossier_resultats=DOSSIER_RESULTATS):
    """Rassemble statistiques, récupération et Ragas dans un tableau (une ligne par variante)."""
    stats = {l["variante"]: l for l in _lire(os.path.join(dossier_resultats, "decoupages_statistiques.csv"))}
    recup = _lire(os.path.join(dossier_resultats, "decoupages_recuperation.csv"))
    lignes = []
    for nom in noms:
        s = stats.get(nom, {})
        r = [{"id": l["id"], "rappel": float(l["rappel"]), "seuil_atteint": l["seuil_atteint"] == "True"}
             for l in recup if l["variante"] == nom]
        tout, neuves, reglage = (resumer_recuperation(r, p) for p in (None, "H", "Q"))
        ragas = _lire(os.path.join(dossier_resultats, f"ragas_{nom}.csv"))
        ragas = [{**l, **{m: _nombre(l[m]) for m, _ in MESURES}} for l in ragas]
        moyennes = [moyenne([l[m] for l in ragas])[0] for m, _ in MESURES] if ragas else []
        moyennes = [m for m in moyennes if m is not None]
        lignes.append({
            "variante": nom, "technique": VARIANTES[nom]["technique"], "chunks": int(s["chunks"]) if s else None,
            "longueur_moyenne": s.get("longueur_moyenne"),
            "rappel": tout["rappel"], "rappel_neuves_H": neuves["rappel"], "rappel_reglage_Q": reglage["rappel"],
            "seuil_atteint": tout["seuil"],
            "ragas_moyen": (sum(moyennes) / len(moyennes)) if len(moyennes) == len(MESURES) else None,
            **{m: (moyenne([l[m] for l in ragas])[0] if ragas else None) for m, _ in MESURES},
        })
    return lignes


def _fmt(v):
    return "  -  " if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))


def afficher_synthese(lignes):
    entetes = ["variante", "technique", "chunks", "rappel", "rappel_neuves_H", "rappel_reglage_Q", "seuil_atteint", "ragas_moyen"] + [m for m, _ in MESURES]
    print(" | ".join(f"{e[:14]:<14}" for e in entetes))
    for l in lignes:
        print(" | ".join(f"{_fmt(l.get(e)):<14}" for e in entetes))


def ecart_apparie(notes_a, notes_b, essais=5000, graine=0):
    """Compare deux variantes QUESTION PAR QUESTION et dit si l'écart est solide ou probablement dû au hasard.

    notes_a, notes_b : dictionnaires {identifiant de question : {mesure : note ou None}}.
    Pour chaque mesure (et pour la moyenne des quatre), on calcule l'écart A moins B sur les questions notées
    des deux côtés, puis une fourchette à 95 % par rééchantillonnage (bootstrap) : on retire au hasard, avec
    remise, autant de questions qu'il y en a, 5 000 fois, et on garde les 95 % centraux des écarts moyens.
    Si la fourchette contient 0, on ne peut pas affirmer que A et B diffèrent. La graine fixe le hasard :
    deux exécutions donnent exactement le même résultat.
    """
    noms = [m for m, _ in MESURES]
    resultats = {}
    for mesure in noms + ["moyenne_des_4"]:
        ecarts = []
        for identifiant in notes_a:
            if identifiant not in notes_b:
                continue
            if mesure == "moyenne_des_4":
                a = [notes_a[identifiant].get(m) for m in noms]
                b = [notes_b[identifiant].get(m) for m in noms]
                if None in a or None in b:
                    continue
                ecarts.append(sum(a) / len(a) - sum(b) / len(b))
            else:
                a, b = notes_a[identifiant].get(mesure), notes_b[identifiant].get(mesure)
                if a is not None and b is not None:
                    ecarts.append(a - b)
        n = len(ecarts)
        if n == 0:
            resultats[mesure] = {"n": 0, "ecart_moyen": None, "erreur_type": None, "ic95_bas": None, "ic95_haut": None}
            continue
        moyenne_ecarts = sum(ecarts) / n
        erreur = None
        bas = haut = moyenne_ecarts
        if n >= 2:
            ecart_type = math.sqrt(sum((e - moyenne_ecarts) ** 2 for e in ecarts) / (n - 1))
            erreur = ecart_type / math.sqrt(n)
            hasard = random.Random(graine)
            tirages = sorted(sum(hasard.choice(ecarts) for _ in range(n)) / n for _ in range(essais))
            bas, haut = tirages[int(0.025 * essais)], tirages[int(0.975 * essais) - 1]
        resultats[mesure] = {"n": n, "ecart_moyen": moyenne_ecarts, "erreur_type": erreur, "ic95_bas": bas, "ic95_haut": haut}
    return resultats


def lire_notes_ragas(nom, dossier_resultats=DOSSIER_RESULTATS):
    """Notes Ragas d'une variante : {identifiant de question : {mesure : note ou None}}."""
    lignes = _lire(os.path.join(dossier_resultats, f"ragas_{nom}.csv"))
    if not lignes:
        raise SystemExit(f"Aucun résultat Ragas pour {nom} : lancez d'abord la commande ragas pour cette variante.")
    return {l["id"]: {m: _nombre(l[m]) for m, _ in MESURES} for l in lignes}


def afficher_ecarts(nom_a, nom_b, resultats):
    print(f"Écart {nom_a} moins {nom_b}, question par question (fourchette à 95 %) :")
    for mesure, r in resultats.items():
        if r["n"] == 0:
            print(f"  {mesure:<22} aucune question notée des deux côtés")
            continue
        fourchette = f"[{r['ic95_bas']:+.3f} ; {r['ic95_haut']:+.3f}]"
        verdict = "écart solide" if (r["ic95_bas"] > 0 or r["ic95_haut"] < 0) else "peut être dû au hasard (la fourchette contient 0)"
        print(f"  {mesure:<22} n={r['n']:<3} écart moyen {r['ecart_moyen']:+.3f}  fourchette {fourchette}  {verdict}")


# ---------------------------------------------------------------- ligne de commande
def _noms(texte):
    noms = list(VARIANTES) if not texte else [n.strip() for n in texte.split(",")]
    inconnus = [n for n in noms if n not in VARIANTES]
    if inconnus:
        raise SystemExit(f"Variante inconnue : {', '.join(inconnus)}. Choix : {', '.join(VARIANTES)}")
    return noms


def _preparer():
    load_dotenv()
    if not os.getenv("MISTRAL_API_KEY") or os.getenv("MISTRAL_API_KEY") == "votre_cle_api_ici":
        raise SystemExit("La clé Mistral n'est pas renseignée dans le fichier .env.")
    from langchain_mistralai import MistralAIEmbeddings
    return MistralAIEmbeddings(model="mistral-embed")


def _cas():
    return charger_cas([FICHIER_TEST, FICHIER_TEST_FINAL])


def commande_construire(args):
    embeddings = _preparer()
    propre = pd.read_csv(FICHIER_ENTREE)
    anciennes = {l["variante"]: l for l in _lire(os.path.join(DOSSIER_RESULTATS, "decoupages_statistiques.csv"))}
    for nom in _noms(args.variantes):
        print(f"\n=== {nom} : {VARIANTES[nom]['description']} ===")
        anciennes[nom] = construire_variante(nom, propre, embeddings, args.dossier)
        print("   ", anciennes[nom])
    _ecrire(list(anciennes.values()), os.path.join(DOSSIER_RESULTATS, "decoupages_statistiques.csv"))


def commande_mesurer(args):
    embeddings = _preparer()
    cas = _cas()
    lignes = [l for l in _lire(os.path.join(DOSSIER_RESULTATS, "decoupages_recuperation.csv")) if l["variante"] not in _noms(args.variantes)]
    for nom in _noms(args.variantes):
        base = charger_index(os.path.join(args.dossier, nom), embeddings)
        mesures = mesurer_recuperation(base, cas)
        lignes += [{"variante": nom, **m} for m in mesures]
        tout = resumer_recuperation(mesures)
        print(f"{nom:<20} rappel {tout['rappel']:.2f} | seuil atteint {tout['seuil']:.2f} | {tout['questions']} questions")
    _ecrire(lignes, os.path.join(DOSSIER_RESULTATS, "decoupages_recuperation.csv"))


def commande_ragas(args):
    embeddings = _preparer()
    cas = charger_cas([FICHIER_TEST, FICHIER_TEST_FINAL], args.limite)
    compteur = CompteurAppels()
    juge, emb_juge = creer_juge(compteur, args.modele_juge), creer_embeddings_juge()
    for nom in _noms(args.variantes):
        print(f"\n=== {nom} : {len(cas)} questions ===")
        base = charger_index(os.path.join(args.dossier, nom), embeddings)
        chaine = construire_chaine(base, creer_llm())
        lignes = evaluer_avec_ragas(chaine, cas, juge, emb_juge, DATE_REFERENCE, args.travailleurs)
        print("   ", formater_bilan(resumer(lignes)))
        enregistrer_csv(lignes, os.path.join(DOSSIER_RESULTATS, f"ragas_{nom}.csv"))
    print(f"\nAppels au correcteur : {compteur.appels} | tokens envoyés : {compteur.tokens_entree} | "
          f"tokens reçus : {compteur.tokens_sortie}")


def commande_synthese(args):
    noms = _noms(args.variantes)
    lignes = construire_synthese(noms)
    afficher_synthese(lignes)
    choix, explication = choisir_meilleure(lignes)
    print("\nRègle de décision (fixée à l'avance) :\n" + explication)
    print(f"\nVariante retenue : {choix['variante'] if choix else 'aucune'}")
    _ecrire([{k: ("" if v is None else v) for k, v in l.items()} for l in lignes],
            os.path.join(DOSSIER_RESULTATS, "comparaison_decoupages.csv"))
    print("Tableau enregistré :", os.path.join(DOSSIER_RESULTATS, "comparaison_decoupages.csv"))


def commande_ecart(args):
    for nom in (args.a, args.b):
        if nom not in VARIANTES:
            raise SystemExit(f"Variante inconnue : {nom}. Choix : {', '.join(VARIANTES)}")
    resultats = ecart_apparie(lire_notes_ragas(args.a), lire_notes_ragas(args.b))
    afficher_ecarts(args.a, args.b, resultats)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    lecteur = argparse.ArgumentParser(description="Compare plusieurs techniques de découpage.")
    sous = lecteur.add_subparsers(dest="commande", required=True)
    for nom, fonction, aide in [
        ("construire", commande_construire, "construit les index des variantes (appelle Mistral, quelques centimes)"),
        ("mesurer", commande_mesurer, "mesure la récupération (presque gratuit)"),
        ("ragas", commande_ragas, "évalue chaque variante avec Ragas (appelle beaucoup le correcteur)"),
        ("synthese", commande_synthese, "tableau final et variante retenue"),
    ]:
        p = sous.add_parser(nom, help=aide)
        p.add_argument("--variantes", default="", help="liste séparée par des virgules (défaut : toutes)")
        p.add_argument("--dossier", default=DOSSIER_VARIANTES)
        if nom == "ragas":
            p.add_argument("--limite", type=int, default=None, help="ne traiter que les N premières questions (essai)")
            p.add_argument("--travailleurs", type=int, default=2)
            p.add_argument("--modele-juge", default=MODELE_LLM)
        p.set_defaults(fonction=fonction)
    p = sous.add_parser("ecart", help="compare deux variantes question par question (l'écart est-il solide ?)")
    p.add_argument("--a", required=True, help="première variante, par exemple P_1000")
    p.add_argument("--b", required=True, help="seconde variante, par exemple D_evenement_entier")
    p.set_defaults(fonction=commande_ecart)
    args = lecteur.parse_args()
    args.fonction(args)


if __name__ == "__main__":
    main()
