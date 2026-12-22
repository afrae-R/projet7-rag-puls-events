"""Test fonctionnel de l'API : envoie de VRAIES demandes HTTP à l'API lancée et vérifie les réponses.

À la différence des tests de tests/ (faux système, sans serveur), ce script teste l'API telle qu'elle
fonctionne réellement : serveur lancé, vrai index, vrai modèle Mistral.

Usage (deux terminaux, depuis la racine du projet) :
    Terminal 1 :  python -m src.api                 (lance l'API ; laissez-la tourner)
    Terminal 2 :  python api_test.py                (lance les vérifications)
                  python api_test.py --avec-rebuild  (teste aussi /rebuild : environ 40 s et quelques centimes)

Coût du test sans --avec-rebuild : une seule question envoyée à Mistral (moins d'un centime).
"""
import argparse
import os
import sys

import httpx
from dotenv import load_dotenv

QUESTION_TEST = "Je cherche un concert à Nice"


def lancer_verifications(url, avec_rebuild, cle_rebuild):
    """Exécute chaque vérification et renvoie la liste des échecs."""
    echecs = []

    def verifier(nom, condition, detail=""):
        print(f"  [{'OK' if condition else 'ÉCHEC'}] {nom}" + (f" : {detail}" if detail and not condition else ""))
        if not condition:
            echecs.append(nom)

    with httpx.Client(base_url=url, timeout=120) as client:
        # 1. Le serveur répond et le système est chargé
        reponse = client.get("/health")
        verifier("GET /health répond 200", reponse.status_code == 200, reponse.text)
        verifier("le système est prêt (statut « ok »)", reponse.json().get("statut") == "ok", reponse.text)

        # 2. Une vraie question
        reponse = client.post("/ask", json={"question": QUESTION_TEST})
        verifier("POST /ask répond 200", reponse.status_code == 200, reponse.text[:200])
        if reponse.status_code == 200:
            corps = reponse.json()
            verifier("la réponse est un texte non vide", bool(corps.get("reponse", "").strip()))
            verifier("les sources sont une liste d'évènements", isinstance(corps.get("sources"), list) and len(corps["sources"]) > 0)
            verifier("chaque source a un titre et un lien", all(s.get("titre") and s.get("lien") for s in corps["sources"]))
            print(f"\n  Question : {QUESTION_TEST}\n  Réponse  : {corps['reponse'][:300].replace(chr(10), ' ')}...\n")

        # 3. Les erreurs sont gérées proprement (pas de plantage, un code clair)
        verifier("question vide refusée (422)", client.post("/ask", json={"question": ""}).status_code == 422)
        verifier("question faite d'espaces refusée (422)", client.post("/ask", json={"question": "   "}).status_code == 422)
        verifier("champ « question » absent refusé (422)", client.post("/ask", json={}).status_code == 422)
        verifier("mauvaise méthode refusée (405)", client.get("/ask").status_code == 405)

        # 4. /rebuild est protégé
        sans_cle = client.post("/rebuild").status_code
        verifier("/rebuild sans clé refusé (401 ou 403)", sans_cle in (401, 403), str(sans_cle))
        fausse_cle = client.post("/rebuild", headers={"X-API-Key": "mauvaise-cle"}).status_code
        verifier("/rebuild avec une mauvaise clé refusé (401 ou 403)", fausse_cle in (401, 403), str(fausse_cle))

        # 5. Documentation Swagger
        verifier("la documentation /docs est disponible", client.get("/docs").status_code == 200)

        # 6. (option) vraie reconstruction
        if avec_rebuild:
            if not cle_rebuild:
                verifier("REBUILD_API_KEY est définie dans .env", False, "à ajouter dans le fichier .env")
            else:
                print("  Reconstruction en cours (environ 40 secondes)...")
                reponse = client.post("/rebuild", headers={"X-API-Key": cle_rebuild}, timeout=900)
                verifier("/rebuild avec la bonne clé répond 200", reponse.status_code == 200, reponse.text[:200])
                if reponse.status_code == 200:
                    bilan = reponse.json()
                    verifier("le bilan indique des chunks indexés", bilan.get("chunks", 0) > 0, str(bilan))
                    print(f"  Bilan : {bilan}")
                    reponse = client.post("/ask", json={"question": QUESTION_TEST})
                    verifier("/ask fonctionne après la reconstruction", reponse.status_code == 200, reponse.text[:200])
    return echecs


def main():
    lecteur = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    lecteur.add_argument("--url", default="http://127.0.0.1:8000", help="adresse de l'API (par défaut : http://127.0.0.1:8000)")
    lecteur.add_argument("--avec-rebuild", action="store_true", help="teste aussi /rebuild avec la vraie clé du fichier .env")
    arguments = lecteur.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv()
    print(f"Test de l'API : {arguments.url}\n")
    try:
        echecs = lancer_verifications(arguments.url, arguments.avec_rebuild, os.getenv("REBUILD_API_KEY"))
    except httpx.ConnectError:
        print("Impossible de joindre l'API. L'avez-vous lancée dans un autre terminal avec : python -m src.api ?")
        sys.exit(2)

    print()
    if echecs:
        print(f"{len(echecs)} vérification(s) en échec.")
        sys.exit(1)
    print("Toutes les vérifications sont réussies.")


if __name__ == "__main__":
    main()
