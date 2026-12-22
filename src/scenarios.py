"""Étape 4 : teste le chatbot sur plusieurs scénarios (cas faciles et cas difficiles).

Usage :
    python -m src.scenarios
"""
import os
import sys

from dotenv import load_dotenv
from langchain_mistralai import MistralAIEmbeddings

from src.rag import construire_chaine, creer_llm, repondre
from src.rechercher import DOSSIER_INDEX, charger_index

SCENARIOS = [
    ("Évènements à venir", "Quelles expositions puis-je voir à Menton ?"),
    ("Évènements à venir", "Une activité pour occuper des enfants à Antibes"),
    ("Demande vague", "Que faire à Grasse ?"),
    ("Aucune réponse possible", "Je voudrais assister à un match de hockey sur glace à Cannes"),
    ("Hors sujet", "Quel est le prix d'un appartement à Nice ?"),
    ("Simple salutation", "Bonjour"),
    ("Ville absente de la base", "Un concert de rock à Marseille"),
]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv()
    if not os.path.isdir(DOSSIER_INDEX):
        print(f"Le dossier {DOSSIER_INDEX} n'existe pas : construisez d'abord l'index.")
        sys.exit(1)
    base = charger_index(DOSSIER_INDEX, MistralAIEmbeddings(model="mistral-embed"))
    chaine = construire_chaine(base, creer_llm())

    for numero, (type_scenario, question) in enumerate(SCENARIOS, start=1):
        resultat = repondre(question, chaine)
        print(f"\n=== Scénario {numero} ({type_scenario}) ===")
        print("Question :", question)
        print("Réponse :\n" + resultat["reponse"])
        print("Évènements fournis :", " | ".join(f"{s['titre']} ({s['ville']})" for s in resultat["sources"]))


if __name__ == "__main__":
    main()
