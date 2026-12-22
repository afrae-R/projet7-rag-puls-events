# Image Docker de l'API Puls-Events (système RAG).
# Une « image » est un modèle figé : un petit système Linux avec Python, nos bibliothèques et notre code.
# Un « conteneur » est une image en train de tourner.

# 1. Point de départ : Linux + Python 3.13 (version avec laquelle les tests ont été validés)
FROM python:3.13-slim

# Python affiche ses messages tout de suite (utile pour lire les journaux) et ne crée pas de fichiers .pyc
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# 2. Dossier de travail dans le conteneur
WORKDIR /app

# 3. Bibliothèques. On copie d'abord SEULEMENT la liste : tant qu'elle ne change pas,
#    Docker réutilise cette étape (longue) au lieu de la refaire à chaque modification du code.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# 3 bis. Bibliothèques de l'évaluation avec Ragas, dans une étape séparée : si seule cette liste change,
#        Docker ne refait pas l'étape précédente. Ragas envoie par défaut des statistiques d'usage
#        sur Internet : on le désactive.
COPY requirements-eval.txt .
RUN pip install --no-cache-dir -r requirements-eval.txt
ENV RAGAS_DO_NOT_TRACK=true

# 4. Notre code. La clé Mistral (.env), les données (data/) et l'index (index_faiss/) ne sont PAS copiés
#    dans l'image (voir .dockerignore) : ils sont fournis au lancement, par docker-compose.yml.
COPY src ./src
COPY tests ./tests
COPY evaluation ./evaluation
COPY api_test.py pytest.ini ./

# 5. Port sur lequel l'API écoute
EXPOSE 8000

# 6. Vérification de santé : Docker appelle /health toutes les 30 secondes
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

# 7. Commande lancée au démarrage du conteneur.
#    --host 0.0.0.0 : indispensable dans un conteneur, sinon l'API n'est joignable que de l'intérieur.
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
