"""Étape 5 : l'API REST qui expose le système RAG (FastAPI).

Une API REST est un programme qui reste allumé et attend des demandes envoyées par HTTP
(le même protocole que les pages web). Une demande contient une adresse (la « route »), une méthode
(GET pour lire, POST pour envoyer des données) et parfois un contenu. Le programme répond avec du JSON.

Routes :
    GET  /health   dit si le système est prêt (index chargé ou non)
    GET  /metadata décrit la base : évènements, villes, période couverte, modèles, découpage, date de construction
    POST /ask      reçoit une question, renvoie la réponse et les sources
    POST /rebuild  reconstruit la base vectorielle (protégée par une clé)
    GET  /docs     documentation interactive Swagger, générée automatiquement par FastAPI

Lancer l'API (depuis la racine du projet) :
    python -m src.api
puis ouvrir http://127.0.0.1:8000/docs dans le navigateur.

Organisation : la logique du RAG reste dans src/rag.py et src/reconstruire.py. Ce fichier ne contient
que la « couche HTTP » : il reçoit les demandes, vérifie leur forme, appelle le RAG, renvoie le résultat.
"""
import hmac
import logging
import os
import threading
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Security
from fastapi.security import APIKeyHeader
from langchain_mistralai import MistralAIEmbeddings
from pydantic import BaseModel, Field, field_validator

from src.construire_index import DOSSIER_INDEX
from src.metadonnees import calculer_metadonnees
from src.rag import construire_chaine, creer_llm, repondre
from src.reconstruire import reconstruire
from src.rechercher import charger_index

journal = logging.getLogger("puls_events.api")

LONGUEUR_MAX_QUESTION = 500  # au-delà, une question est presque sûrement une erreur (et coûterait plus cher)

# ---------------------------------------------------------------------------------------------
# Formes des données échangées (« schémas »). FastAPI vérifie automatiquement les données reçues
# et décrit ces formes dans la documentation /docs.
# ---------------------------------------------------------------------------------------------


class Question(BaseModel):
    """Ce que l'utilisateur envoie à /ask."""
    question: str = Field(
        ..., min_length=1, max_length=LONGUEUR_MAX_QUESTION,
        description="La question posée en français, par exemple : Je cherche un concert de jazz à Nice.",
        examples=["Je cherche un concert de jazz à Nice"],
    )

    @field_validator("question")
    @classmethod
    def refuser_question_vide(cls, valeur):
        valeur = valeur.strip()  # "   " (que des espaces) compte comme vide
        if not valeur:
            raise ValueError("La question ne doit pas être vide.")
        return valeur


class Source(BaseModel):
    """Un évènement retrouvé dans la base pour répondre à la question."""
    titre: str | None = None
    ville: str | None = None
    date: str | None = None
    lien: str | None = None
    distance: float = Field(description="Plus la distance est petite, plus l'évènement est proche de la question.")


class ReponseQuestion(BaseModel):
    """Ce que /ask renvoie."""
    reponse: str
    sources: list[Source]


class OptionsReconstruction(BaseModel):
    """Ce que l'on peut préciser à /rebuild."""
    actualiser_donnees: bool = Field(
        default=False,
        description="False : reconstruit l'index à partir des données déjà téléchargées. "
                    "True : télécharge d'abord de nouveau les évènements depuis Open Agenda.",
    )


class BilanReconstruction(BaseModel):
    evenements: int
    chunks: int
    donnees_actualisees: bool
    duree_secondes: float


class Sante(BaseModel):
    statut: str = Field(description="« ok » si le système peut répondre, « index_absent » sinon.")
    chunks_indexes: int | None = None


class PeriodeCouverte(BaseModel):
    premier_debut: str | None = Field(default=None, description="Date de début de l'évènement le plus ancien (AAAA-MM-JJ).")
    derniere_fin: str | None = Field(default=None, description="Date de fin de l'évènement le plus tardif (AAAA-MM-JJ).")


class StatutsEvenements(BaseModel):
    a_venir: int
    en_cours: int
    deja_passes: int


class ModelesUtilises(BaseModel):
    embedding: str = Field(description="Modèle qui transforme les textes en vecteurs.")
    generation: str = Field(description="Modèle qui choisit les évènements et écrit l'introduction.")


class DecoupageUtilise(BaseModel):
    technique: str
    taille_max_caracteres: int


class FichesDonneesAuModele(BaseModel):
    a_venir_ou_en_cours: int
    passes: int


class Metadonnees(BaseModel):
    """Ce que /metadata renvoie : une description de la base interrogée."""
    evenements: int = Field(description="Nombre d'évènements distincts dans la base.")
    chunks: int = Field(description="Nombre de morceaux de texte indexés (un évènement peut en avoir plusieurs).")
    villes: list[str]
    nombre_de_villes: int
    periode: PeriodeCouverte
    date_du_jour: str = Field(description="Date de référence (Paris) utilisée pour calculer les statuts.")
    statuts: StatutsEvenements
    modeles: ModelesUtilises
    decoupage: DecoupageUtilise
    fiches_donnees_au_modele: FichesDonneesAuModele
    index_construit_le: str | None = Field(default=None, description="Date de construction de l'index (UTC, ISO 8601).")


# ---------------------------------------------------------------------------------------------
# Chargement du système RAG
# ---------------------------------------------------------------------------------------------


def charger_chaine():
    """Charge l'index Faiss et assemble la chaîne RAG. Renvoie (chaine, nombre_de_chunks)."""
    load_dotenv()
    if not os.path.isdir(DOSSIER_INDEX):
        raise FileNotFoundError(f"Le dossier {DOSSIER_INDEX} n'existe pas : construisez d'abord l'index.")
    base = charger_index(DOSSIER_INDEX, MistralAIEmbeddings(model="mistral-embed"))
    return construire_chaine(base, creer_llm()), int(base.index.ntotal)


def charger_metadonnees():
    """Lit l'index (fichiers locaux, aucun appel à Mistral) et calcule la description de la base."""
    load_dotenv()
    base = charger_index(DOSSIER_INDEX, MistralAIEmbeddings(model="mistral-embed"))
    return calculer_metadonnees(base, dossier_index=DOSSIER_INDEX)


class Etat:
    """Ce que l'API garde en mémoire : la chaîne RAG, chargée UNE fois (pas à chaque question)."""

    def __init__(self):
        self.chaine = None
        self.chunks = None
        self.metadonnees = None
        self.verrou_reconstruction = threading.Lock()  # empêche deux reconstructions en même temps


cle_api = APIKeyHeader(
    name="X-API-Key", auto_error=False,
    description="Clé qui autorise /rebuild : la valeur de REBUILD_API_KEY dans le fichier .env.",
)


def creer_application(fabrique_chaine=None, reconstructeur=None, fabrique_metadonnees=None):
    """Crée l'application. Les paramètres permettent aux tests de remplacer le vrai RAG par un faux.

    Sans fabrique_metadonnees, les métadonnées sont lues dans le vrai index seulement si la vraie chaîne est
    utilisée : un test qui fournit une fausse chaîne ne doit pas aller lire le dossier index_faiss.
    """
    if fabrique_metadonnees is None and fabrique_chaine is None:
        fabrique_metadonnees = charger_metadonnees
    fabrique_chaine = fabrique_chaine or charger_chaine
    reconstructeur = reconstructeur or (lambda actualiser: reconstruire(actualiser=actualiser, afficher=journal.info))
    etat = Etat()

    def recharger_metadonnees():
        """Recalcule la description de la base. Un échec n'empêche pas le système de répondre."""
        if fabrique_metadonnees is None:
            etat.metadonnees = None
            return
        try:
            etat.metadonnees = fabrique_metadonnees()
        except Exception as erreur:
            etat.metadonnees = None
            journal.error("Les métadonnées n'ont pas pu être calculées : %s", type(erreur).__name__)

    @asynccontextmanager
    async def demarrage(_application):
        # Exécuté une seule fois, au lancement du serveur.
        try:
            etat.chaine, etat.chunks = fabrique_chaine()
            journal.info("Système RAG chargé (%s chunks).", etat.chunks)
            recharger_metadonnees()
        except Exception as erreur:
            # Le serveur démarre quand même : /health et /rebuild restent utilisables pour réparer.
            journal.error("Le système RAG n'a pas pu être chargé : %s", type(erreur).__name__)
        yield

    application = FastAPI(
        title="Puls-Events : API du système RAG",
        description="Pose une question sur les évènements culturels des Alpes-Maritimes et reçoit une réponse "
                    "construite à partir de la base Open Agenda.",
        version="1.0.0",
        lifespan=demarrage,
    )
    application.state.etat = etat

    @application.get("/health", response_model=Sante, summary="Le système est-il prêt ?")
    def sante():
        if etat.chaine is None:
            return Sante(statut="index_absent")
        return Sante(statut="ok", chunks_indexes=etat.chunks)

    @application.get("/metadata", response_model=Metadonnees, summary="Décrire la base interrogée",
                     responses={503: {"description": "Le système n'est pas chargé (index absent)."}})
    def metadonnees():
        """Décrit ce que le système connaît : nombre d'évènements et de villes, période couverte, statuts,
        modèles, découpage et date de construction de l'index. Aucun appel à Mistral : réponse immédiate."""
        if etat.chaine is None or etat.metadonnees is None:
            raise HTTPException(
                status_code=503,
                detail="Le système n'est pas prêt : l'index est absent ou n'a pas pu être chargé.",
            )
        return etat.metadonnees

    @application.post("/ask", response_model=ReponseQuestion, summary="Poser une question",
                      responses={503: {"description": "Le système n'est pas chargé (index absent)."},
                                 500: {"description": "Erreur interne pendant le traitement."}})
    def poser_question(corps: Question):
        """Reçoit `{"question": "..."}` et renvoie la réponse du système avec les sources utilisées."""
        if etat.chaine is None:
            raise HTTPException(
                status_code=503,
                detail="Le système n'est pas prêt : l'index est absent ou n'a pas pu être chargé. "
                       "Reconstruisez-le avec /rebuild ou avec python -m src.reconstruire.",
            )
        try:
            return repondre(corps.question, etat.chaine)
        except Exception:
            journal.exception("Erreur pendant le traitement d'une question")  # le détail reste dans les journaux
            raise HTTPException(status_code=500, detail="Une erreur est survenue pendant le traitement de la question.")

    def verifier_cle(cle):
        """Contrôle d'accès de /rebuild. La clé attendue est lue dans l'environnement à chaque appel."""
        attendue = os.getenv("REBUILD_API_KEY")
        if not attendue:
            raise HTTPException(
                status_code=403,
                detail="La route /rebuild est désactivée : aucune clé REBUILD_API_KEY n'est définie dans le fichier .env.",
            )
        # compare_digest compare sans révéler (par le temps de calcul) combien de caractères sont corrects
        if not cle or not hmac.compare_digest(cle.encode(), attendue.encode()):
            raise HTTPException(status_code=401, detail="Clé d'accès absente ou invalide (en-tête X-API-Key).")

    @application.post("/rebuild", response_model=BilanReconstruction, summary="Reconstruire la base vectorielle",
                      responses={401: {"description": "Clé absente ou invalide."},
                                 403: {"description": "Route désactivée (aucune clé configurée)."},
                                 409: {"description": "Une reconstruction est déjà en cours."}})
    def reconstruire_base(options: OptionsReconstruction | None = None, cle: str | None = Security(cle_api)):
        """Reconstruit l'index Faiss puis le recharge, sans redémarrer l'API. Peut durer une à deux minutes
        (et utilise l'API Mistral : quelques centimes). Pendant ce temps, /ask continue de répondre avec l'ancien index."""
        verifier_cle(cle)
        options = options or OptionsReconstruction()
        if not etat.verrou_reconstruction.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Une reconstruction est déjà en cours.")
        try:
            try:
                bilan = reconstructeur(options.actualiser_donnees)
            except Exception:
                journal.exception("La reconstruction a échoué")
                raise HTTPException(
                    status_code=500,
                    detail="La reconstruction a échoué. L'ancien index n'a pas été modifié.",
                )
            try:
                etat.chaine, etat.chunks = fabrique_chaine()  # on ne remplace l'ancienne chaîne qu'une fois la nouvelle prête
                recharger_metadonnees()
            except Exception:
                journal.exception("Rechargement impossible après reconstruction")
                raise HTTPException(
                    status_code=500,
                    detail="L'index a été reconstruit mais son rechargement a échoué : redémarrez l'API.",
                )
            return bilan
        finally:
            etat.verrou_reconstruction.release()

    return application


app = creer_application()  # l'objet que uvicorn lance : « uvicorn src.api:app »


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run("src.api:app", host="127.0.0.1", port=8000)
