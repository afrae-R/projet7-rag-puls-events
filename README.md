# Projet 7 : assistant de recommandation d'évènements culturels (POC RAG)

Preuve de concept (POC) réalisée pour **Puls-Events** : un chatbot qui répond à des questions sur des évènements culturels des **Alpes-Maritimes**, grâce à un système **RAG** (Retrieval-Augmented Generation) construit avec **LangChain**, **Mistral** et une base vectorielle **Faiss**. Les données viennent de l'API **Open Agenda** (jeu de données « Événements Publics - OpenAgenda »).

Le système est exposé par une **API REST (FastAPI)** et livré dans un **conteneur Docker**.

## Sommaire

1. [Principe du système](#principe-du-système)
2. [Technologies](#technologies)
3. [Structure du dépôt](#structure-du-dépôt)
4. [Démarrage rapide avec Docker (recommandé)](#démarrage-rapide-avec-docker-recommandé)
5. [Installation sans Docker](#installation-sans-docker)
6. [Les données et l'index](#les-données-et-lindex)
7. [Le chatbot](#le-chatbot)
8. [L'API](#lapi)
9. [Évaluation](#évaluation)
10. [Évaluation avec Ragas](#évaluation-avec-ragas)
11. [Comparaison des techniques de découpage](#comparaison-des-techniques-de-découpage)
12. [Tests](#tests)
13. [Limites connues](#limites-connues)

## Principe du système

Le chemin d'une question :

1. L'utilisateur pose une question en français.
2. Le code détecte une éventuelle **ville** dans la question.
3. La question est transformée en vecteur (`mistral-embed`) et **Faiss** retrouve les chunks les plus proches. Les évènements à venir sont prioritaires.
4. Les évènements retrouvés sont présentés au modèle de langage (`mistral-small-2603`, température 0) sous forme de fiches **numérotées**.
5. Le modèle ne fait que deux choses : écrire une courte introduction et **choisir les numéros** des évènements pertinents.
6. Le **code** (et non le modèle) écrit ensuite tous les faits : titres, dates, statut (à venir, en cours, terminé), lieux et liens. Le modèle ne peut donc pas inventer un titre, une date ou un lien.

## Technologies

- Python 3.13 dans Docker (Python 3.14.3 pour l'environnement local Windows)
- LangChain (`langchain-community`, `langchain-mistralai`)
- Mistral : `mistral-embed` (vecteurs de 1 024 dimensions) et `mistral-small-2603` (génération)
- Faiss (`faiss-cpu`), index exact `IndexFlatL2`
- Ragas (version 0.4.4) pour l'évaluation automatique du système RAG
- FastAPI et Uvicorn pour l'API
- Docker et Docker Compose
- `python-dotenv` (lecture du fichier `.env`), `requests`, `pandas`
- `pytest` pour les tests

## Structure du dépôt

```
projet7-rag-puls-events/
├── README.md                 Ce fichier
├── requirements.txt          Environnement complet de développement (versions exactes)
├── requirements-api.txt      Dépendances installées dans l'image Docker (versions exactes)
├── requirements-eval.txt     Dépendances de l'évaluation Ragas, installées dans l'image Docker (versions exactes)
├── Dockerfile                Recette de l'image Docker (chaque étape est commentée)
├── docker-compose.yml        Lancement de l'API (port 8000, volumes data et index_faiss)
├── .dockerignore             Fichiers exclus de l'image (dont .env)
├── .gitignore                Fichiers exclus de Git (clé d'API, données, index)
├── .env.example              Modèle du fichier .env (sans clé réelle)
├── pytest.ini                Réglages de pytest
├── api_test.py               Test fonctionnel de l'API en fonctionnement
├── data/                     Données brutes, nettoyées, chunks (générées, non versionnées)
├── index_faiss/              Base vectorielle Faiss (générée, non versionnée)
├── index_variantes/          Index des variantes de découpage comparées (générés, non versionnés)
├── evaluation/               Jeux de test annotés et résultats d'évaluation
├── docs/                     Rapport technique, diagrammes UML (composants, séquences, classes), résumé des tests
├── notebooks/                Notebook d'exploration et de visualisation
├── src/
│   ├── recuperer_evenements.py   Étape 2 : collecte Open Agenda
│   ├── nettoyer_evenements.py    Étape 2 : nettoyage, filtre des agendas non culturels
│   ├── decouper_evenements.py    Étape 3 : découpage en chunks
│   ├── construire_index.py       Étape 3 : vectorisation et index Faiss
│   ├── rechercher.py             Étape 3 : recherche dans l'index
│   ├── rag.py                    Étape 4 : chaîne RAG (chatbot)
│   ├── scenarios.py              Étape 4 : scénarios de démonstration
│   ├── evaluer.py                Étape 4 : évaluation sur le jeu de test (classement correcte / partielle / incorrecte)
│   ├── evaluer_ragas.py          Étape 4 : évaluation avec Ragas (fidélité, pertinence, précision et rappel du contexte)
│   ├── techniques_decoupage.py   Étape 3 : les techniques de découpage (naïve, par phrases, sémantique)
│   ├── comparer_decoupages.py    Étape 3 : comparaison de 12 variantes de découpage (5 techniques) et choix de la meilleure
│   ├── comparer_k.py             Étape 4 : comparaison du nombre de fiches données au modèle (top-k)
│   ├── api.py                    Étape 5 : API FastAPI (/health, /metadata, /ask, /rebuild)
│   ├── metadonnees.py            Étape 5 : calcul de la description de la base (/metadata)
│   └── reconstruire.py           Étape 5 : reconstruction de l'index en une commande
└── tests/                    Tests unitaires
```

## Démarrage rapide avec Docker (recommandé)

Docker garantit les mêmes versions de bibliothèques sur toutes les machines. C'est la méthode à utiliser pour la démonstration.

**Prérequis :** Docker Desktop installé et démarré, une connexion internet, une clé d'API Mistral.

### 1. Récupérer le projet et créer le fichier `.env`

```
git clone https://github.com/afrae-R/projet7-rag-puls-events.git
cd projet7-rag-puls-events
```

Copier `.env.example` en `.env`, puis le remplir avec vos propres valeurs :

```
MISTRAL_API_KEY=votre_cle_mistral
REBUILD_API_KEY=une_valeur_secrete_de_votre_choix
```

- `MISTRAL_API_KEY` : votre clé Mistral. Le compte doit être autorisé à utiliser l'API (un compte « mode gratuit » peut échouer avec l'erreur 402).
- `REBUILD_API_KEY` : le mot de passe qui protège la route `/rebuild`. Si elle n'est pas définie, `/rebuild` est désactivée.

Le fichier `.env` est ignoré par Git et par Docker : **ne jamais l'ajouter au dépôt**, et ne jamais écrire une clé dans le code.

### 2. Construire l'image

```
docker compose build
```

### 3. Construire l'index (première fois seulement)

L'index n'est pas versionné. Cette commande télécharge les évènements depuis Open Agenda, les nettoie, les découpe, les vectorise et construit l'index (environ une minute, coût d'environ 4 centimes d'euro chez Mistral) :

```
docker compose run --rm api python -m src.reconstruire --actualiser
```

### 4. Lancer l'API

```
docker compose up
```

L'API est alors disponible sur `http://localhost:8000`. La documentation interactive (Swagger) est sur `http://localhost:8000/docs`.

### 5. Vérifier que tout fonctionne

Dans un second terminal :

```
curl http://localhost:8000/health
```

Réponse attendue : `{"statut":"ok","chunks_indexes":1312}` (le nombre varie selon la date de collecte).

Le script `api_test.py` enchaîne une série de vérifications sur l'API en fonctionnement (santé, une vraie question, entrées invalides, protection de `/rebuild`, Swagger). L'option `--avec-rebuild` teste aussi la reconstruction réelle (elle appelle Mistral).

## Installation sans Docker

Réservée au développement. Prérequis : Python 3.13 ou plus récent.

Sous Windows :

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Sous macOS ou Linux :

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

**Attention, Windows avec « Contrôle intelligent des applications » activé.** Cette protection de Windows (Smart App Control) peut bloquer le fichier compilé de Faiss (`_swigfaiss`) avec le message « Une stratégie de contrôle d'application a bloqué ce fichier ». Dans ce cas, `import faiss` échoue et les scripts qui utilisent l'index ne fonctionnent pas hors Docker. La solution adoptée est d'exécuter ces commandes dans Docker, sans modifier ce réglage de sécurité.

Les versions de `SQLAlchemy` (2.0.43), `pydantic` et `pydantic-core` sont fixées volontairement dans `requirements.txt` : des versions plus récentes contiennent des fichiers compilés que ce même contrôle peut bloquer.

## Les données et l'index

**Zone :** département des Alpes-Maritimes. **Période :** évènements qui se terminent il y a moins d'un an, ou plus tard.

Les étapes, dans l'ordre (dans Docker, préfixer par `docker compose run --rm api` ; sans Docker, lancer depuis le dossier du projet avec l'interpréteur du `.venv`) :

```
python -m src.recuperer_evenements     # collecte Open Agenda
python -m src.nettoyer_evenements      # nettoyage, filtre, doublons
python -m src.decouper_evenements      # découpage en chunks
python -m src.construire_index         # vectorisation et index Faiss
```

La commande `python -m src.reconstruire [--actualiser]` enchaîne tout cela et remplace l'index existant. Sans `--actualiser`, elle réutilise les données déjà téléchargées.

Chiffres de l'exécution de référence (décembre 2026) :

- 2 817 évènements récupérés ;
- 1 700 exclus : certains agendas Open Agenda ne sont pas culturels (liste `AGENDAS_EXCLUS` dans `src/nettoyer_evenements.py`) ;
- 3 doublons supprimés (même titre, même date de début et même lieu) ;
- **1 114 évènements** conservés, découpés en **1 312 chunks** : on regroupe des phrases entières jusqu'à 1 000 caractères au plus (technique « par phrases », variante `P_1000`). 150 évènements ont une description assez longue pour être coupés en plusieurs chunks ; les autres tiennent en un seul. Chaque chunk commence par un en-tête (titre, dates, lieu) ; longueur moyenne 678 caractères, maximum 1 649. Ce choix résulte de la comparaison de douze variantes (voir la section « Comparaison des techniques de découpage »). Lors d'une recherche, on ne garde que le meilleur chunk de chaque évènement.

Ces nombres changent avec la date d'exécution et les mises à jour d'Open Agenda.

L'index est exact (`IndexFlatL2`) car le volume reste petit. Les index approximatifs (IVF, HNSW) ne seraient utiles que pour des volumes beaucoup plus grands.

## Le chatbot

Mode conversation (l'index doit exister ; tapez « quitter » pour arrêter) :

```
docker compose run --rm api python -m src.rag
```

Une seule question :

```
docker compose run --rm api python -m src.rag "Quelles expositions à Menton ?"
```

Scénarios de démonstration (cas faciles, vagues, hors sujet, ville absente) :

```
docker compose run --rm api python -m src.scenarios
```

Comportements voulus :

- les évènements à venir passent avant les évènements terminés ;
- hors sujet ou aucun évènement pertinent : le chatbot le dit au lieu d'inventer ;
- la date du jour est calculée à l'heure de Paris, même dans un conteneur réglé sur UTC.

## L'API

| Route | Rôle |
| --- | --- |
| `GET /health` | État du service et nombre de chunks indexés |
| `GET /metadata` | Description de la base : nombre d'évènements, de chunks et de villes, période couverte, statuts (à venir, en cours, passés), modèles utilisés, découpage, date de construction de l'index. Aucun appel à Mistral |
| `POST /ask` | Pose une question. Corps : `{"question": "..."}` (1 à 500 caractères). Retourne `reponse` et `sources` (titre, ville, date, lien, distance) |
| `POST /rebuild` | Reconstruit l'index. Protégée par l'en-tête `X-API-Key` |
| `GET /docs` | Documentation Swagger interactive |

Exemples :

```
curl http://localhost:8000/metadata
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d "{\"question\": \"Je cherche un concert à Nice\"}"
```

Choix de conception :

- la chaîne RAG est chargée **une seule fois** au démarrage, pas à chaque question ;
- si l'index est absent, le serveur démarre quand même : `/health` indique `index_absent` et `/ask` et `/metadata` répondent 503 ;
- pas de pagination : `/ask` renvoie au plus 13 sources et `/metadata` une seule description ;
- `/ask` : question vide ou trop longue → 422 ; erreur interne → message générique (le détail reste dans les journaux, jamais dans la réponse) ;
- `/rebuild` : clé absente ou fausse → 401 ; route désactivée si `REBUILD_API_KEY` n'est pas définie → 403 ; reconstruction déjà en cours → 409 ; en cas d'échec, l'ancien index reste en place ; après succès, la nouvelle chaîne est rechargée sans redémarrer le serveur ;
- aucune clé n'apparaît dans les réponses.

Exemple de reconstruction :

```
curl -X POST http://localhost:8000/rebuild -H "X-API-Key: <votre REBUILD_API_KEY>"
```

Sans Docker : `python -m src.api` lance le serveur sur `127.0.0.1:8000`.

## Évaluation

Deux jeux de questions annotées sont dans `evaluation/` :

- `jeu_de_test_annote.csv` (14 questions, Q01 à Q14) : jeu **de réglage**, utilisé pour améliorer la consigne du modèle. Il est donc biaisé en faveur du système ;
- `jeu_de_test_final.csv` (9 questions, H01 à H09) : jeu **de validation**, passé une seule fois après le gel du chatbot. C'est lui qui donne le chiffre du rapport.

```
docker compose run --rm api python -m src.evaluer
```

Relecture humaine des 9 questions neuves (H01 à H09), plus sévère que le verdict automatique, faite le 22 décembre 2026 sur les réponses de la variante de production (les statuts sont calculés à la date de référence fixe du 13 décembre 2026) : **5 correctes** (H01, H04, H05, H07, H09), **4 partielles** (H02, H03, H06, H08), **0 incorrecte**. Les réponses partielles viennent d'évènements en trop (par exemple une conférence et un rallye photo proposés pour « un atelier » à Cannes, H03), d'évènements manquants (H08 : 4 des 8 expositions attendues) ou, pour H02, d'une phrase d'introduction que la base ne confirme pas. Le verdict automatique donne 9 correctes sur 9, car il ne regarde que les titres attendus : il est plus indulgent que la relecture.

Les résultats varient légèrement d'une exécution à l'autre : le modèle n'est pas parfaitement déterministe.

## Évaluation avec Ragas

Ragas note le système avec un modèle correcteur (un modèle Mistral). Pour chaque question, il reçoit la question, la réponse du chatbot, les fiches d'évènements que le chatbot a reçues et la réponse attendue écrite à la main. Quatre mesures, chacune entre 0 et 1 (1 = parfait) :

| Mesure | Question posée |
| --- | --- |
| Fidélité (*faithfulness*) | Tout ce que dit la réponse est-il appuyé par les fiches reçues ? |
| Pertinence de la réponse (*answer relevancy*) | La réponse répond-elle à la question ? |
| Précision du contexte (*context precision*) | Les fiches utiles sont-elles placées avant les fiches inutiles ? |
| Rappel du contexte (*context recall*) | Les fiches reçues permettent-elles d'écrire la réponse attendue ? |

```
docker compose run --rm api python -m src.evaluer_ragas --limite 2   # essai sur 2 questions, affiche le nombre d'appels
docker compose run --rm api python -m src.evaluer_ragas              # les 23 questions
```

Précautions : le correcteur est un modèle de langage, donc ses notes varient légèrement d'une exécution à l'autre. Par défaut il s'agit du même modèle que le chatbot, ce qui peut le rendre indulgent (option `--modele-juge` pour en choisir un autre). Une mesure peut être vide quand elle n'a pas de sens (par exemple la fidélité d'une réponse « Je n'ai rien trouvé ») : ces cas sont comptés à part et jamais remplacés par un zéro. Les statistiques d'usage que Ragas envoie par défaut sont désactivées.

## Comparaison des techniques de découpage

Le découpage décide de ce que Faiss peut retrouver. Deux choses varient : la **technique** (comment on coupe) et la **taille** des morceaux. Douze variantes sont comparées, chacune avec son propre index :

| Technique | Principe | Variantes |
| --- | --- | --- |
| Récursive (LangChain) | coupe à la fin d'un paragraphe, sinon d'une phrase, sinon entre deux mots | `A_700_100` (départ du projet), `B_400_50`, `C_1000_150` |
| Évènement entier | aucun découpage : un évènement = un morceau | `D_evenement_entier` |
| Naïve (taille fixe) | coupe tous les N caractères, sans regarder le texte | `N_400_50`, `N_700_100`, `N_1000_150` |
| Par phrases | regroupe des phrases entières jusqu'à la taille maximale | `P_400`, `P_700`, `P_1000` (**variante retenue**) |
| Sémantique | calcule le vecteur de chaque phrase et coupe là où le sens change le plus (`p80` : les 20 % de frontières les plus marquées ; `p95` : les 5 %) | `SEM_p80`, `SEM_p95` |

Les nombres dans les noms sont la taille maximale d'un morceau de description et le chevauchement, en caractères. Le code des techniques est dans `src/techniques_decoupage.py`.

```
docker compose run --rm api python -m src.comparer_decoupages construire --variantes N_400_50,N_700_100,N_1000_150,P_400,P_700,P_1000   # sans modèle : quelques centimes
docker compose run --rm api python -m src.comparer_decoupages construire --variantes SEM_p80,SEM_p95     # vectorise aussi chaque phrase
docker compose run --rm api python -m src.comparer_decoupages mesurer        # récupération des évènements attendus (toutes les variantes)
docker compose run --rm api python -m src.comparer_decoupages ragas --limite 2   # essai Ragas
docker compose run --rm api python -m src.comparer_decoupages ragas --variantes P_700 --travailleurs 1   # Ragas, une variante à la fois
docker compose run --rm api python -m src.comparer_decoupages synthese       # tableau final et variante retenue
```

Deux niveaux de mesure : (1) la **récupération**, sans modèle correcteur : parmi les évènements donnés au modèle, combien de ceux que l'humain attendait (colonne `titres_attendus`) s'y trouvent ; (2) la qualité de bout en bout avec Ragas. La règle de choix a été fixée dans le code avant de voir les résultats des variantes A à D, et elle n'a pas changé quand les huit autres variantes (naïve, phrases, sémantique) ont été ajoutées : on garde les variantes à moins de 3 points du meilleur rappel, puis celles à moins de 2 points de la meilleure moyenne Ragas, puis la plus simple (moins de morceaux). Les résultats sont dans `evaluation/comparaison_decoupages.csv`.

Résultats des douze variantes (23 questions, correcteur Ragas = `mistral-small-2603`). Entre parenthèses : longueur moyenne d'un chunk en caractères.

| Variante | Chunks (long. moy.) | Rappel des titres attendus | Fidélité | Pertinence | Précision du contexte | Rappel du contexte | Moyenne Ragas |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A_700_100 | 1 624 (582) | 0,82 | 0,76 | 0,55 | 0,55 | 0,44 | 0,57 |
| B_400_50 | 2 469 (434) | 0,82 | 0,80 | 0,58 | 0,57 | 0,39 | 0,59 |
| C_1000_150 | 1 327 (680) | 0,84 | 0,86 | 0,45 | 0,56 | 0,51 | 0,60 |
| D_evenement_entier | 1 114 (773) | 0,84 | 0,77 | 0,57 | 0,60 | 0,45 | 0,60 |
| N_400_50 | 2 274 (480) | 0,76 | 0,80 | 0,62 | 0,52 | 0,41 | 0,59 |
| N_700_100 | 1 593 (616) | 0,84 | 0,82 | 0,55 | 0,53 | 0,44 | 0,59 |
| N_1000_150 | 1 316 (700) | 0,84 | 0,78 | 0,52 | 0,56 | 0,47 | 0,58 |
| P_400 | 2 363 (443) | 0,82 | 0,78 | 0,47 | 0,53 | 0,51 | 0,57 |
| P_700 | 1 591 (586) | 0,82 | 0,68 | 0,58 | 0,64 | 0,42 | 0,58 |
| **P_1000 (retenue)** | 1 312 (678) | 0,84 | 0,77 | 0,62 | 0,62 | 0,48 | 0,62 |
| SEM_p80 | 1 917 (510) | 0,84 | 0,78 | 0,54 | 0,56 | 0,46 | 0,58 |
| SEM_p95 | 1 361 (659) | 0,84 | 0,77 | 0,55 | 0,61 | 0,42 | 0,59 |

**Application de la règle.** Étape 1 : le meilleur rappel des titres est 0,84 ; seule `N_400_50` (0,76) est écartée. Étape 2 : la meilleure moyenne Ragas est 0,62 (`P_1000`) ; seule `P_1000` est à moins de 0,02. `D` (0,60) est à 0,022 et se trouve écartée de justesse. **`P_1000` est donc la variante de production.**

Lecture honnête : toutes les variantes obtiennent entre 0,57 et 0,62, et les écarts sont petits devant la variabilité du correcteur (la fidélité de D est passée de 0,86 à 0,77 entre deux exécutions). Une comparaison question par question entre `P_1000` et `D` donne un écart moyen de +0,035 sur la moyenne des quatre mesures (20 questions), avec un intervalle à 95 % de -0,03 à +0,10 : il contient zéro, donc **l'avantage de `P_1000` n'est pas statistiquement établi**. Nous avons appliqué la règle écrite à l'avance plutôt que de la changer après coup. La technique sémantique, la plus coûteuse (un vecteur par phrase), n'apporte aucun gain mesurable. La question Q02 n'est retrouvée par aucune des douze variantes : son problème est la recherche, pas le découpage.

```
docker compose run --rm api python -m src.comparer_decoupages ecart --a P_1000 --b D_evenement_entier
``` Aucune variante n'est nettement supérieure. La règle de décision désigne **D**, parce que B, C et D sont à moins de 0,02 de la meilleure moyenne et que D est la plus simple (le moins de chunks). Contrepartie : les fiches données au modèle sont plus longues (773 caractères en moyenne contre 582), donc un peu plus de texte est envoyé à chaque question. Quelques notes de précision restent vides quand le correcteur répond dans un format que Ragas ne sait pas lire ; elles sont comptées à part, jamais remplacées par un zéro.

Limite : la consigne du chatbot et le nombre d'évènements donnés au modèle ont été réglés avec la variante A sur les questions Q01 à Q14, qui part donc avec un léger avantage sur ces questions. Les 9 questions neuves (H01 à H09) sont plus équitables mais peu nombreuses.

### Techniques ajoutées (naïve, phrases, sémantique)

Les huit variantes N, P et SEM ont été ajoutées **après** avoir vu les résultats de A à D, à la demande du mentor qui voulait comparer plusieurs techniques. La règle de choix n'a pas été modifiée. Avec douze variantes, il est plus probable que l'une gagne par hasard : un écart de quelques centièmes ne prouve rien. La variante `N_400_50` a été mesurée une seconde fois en entier, car sa première exécution était incomplète (sept appels refusés temporairement par l'API Mistral).

Résultats de la variante de production `P_1000` sur les 23 questions, par jeu de questions :

| Jeu | Fidélité | Pertinence | Précision du contexte | Rappel du contexte |
| --- | --- | --- | --- | --- |
| 23 questions | 0,77 | 0,62 | 0,62 | 0,48 |
| H01 à H09 (neuves) | 0,87 | 0,71 | 0,76 | 0,63 |
| Q01 à Q14 (réglage) | 0,71 | 0,56 | 0,51 | 0,38 |

Le rappel des évènements attendus est de 0,84 (0,93 sur H, 0,77 sur Q). Le verdict automatique donne 21 réponses correctes et 2 incorrectes (Q02, Q07) sur 23.

## Comparaison du nombre de fiches données au modèle (top-k)

Le chatbot donne à Mistral une liste de fiches : les `k_futurs` meilleurs évènements à venir ou en cours, puis les `k_passes` meilleurs évènements déjà passés (réglages `EVENEMENTS_A_VENIR = 8` et `EVENEMENTS_PASSES = 5` dans `src/rag.py`, soit 13 fiches au plus). Mistral choisit ensuite, parmi elles, celles qui répondent à la question : le nombre d'évènements affichés varie donc de 0 à 13. Trop peu de fiches : le bon évènement risque de ne pas y être. Trop de fiches : plus de bruit pour le modèle et plus de texte envoyé à chaque question.

Six configurations sont comparées (nom = nombre total de fiches) : `k05` (3 + 2), `k08` (5 + 3), `k10` (6 + 4), `k13` (8 + 5, configuration actuelle), `k20` (12 + 8), `k33` (20 + 13).

```
docker compose run --rm api python -m src.comparer_k mesurer                       # récupération, presque gratuit
docker compose run --rm api python -m src.comparer_k ragas --configs k05,k13,k33   # Ragas sur quelques configurations
docker compose run --rm api python -m src.comparer_k synthese --configs k05,k13,k33
```

Règle de décision, fixée avant de voir les résultats de Ragas : le rappel des évènements attendus ne peut qu'augmenter quand k augmente, donc il ne peut pas décider seul (il donnerait toujours le plus grand k) ; il sert à repérer les configurations trop petites. La décision se prend sur la qualité de bout en bout mesurée par Ragas : on garde les configurations à moins de 0,02 de la meilleure moyenne, puis, à égalité, la plus petite (moins de texte envoyé, donc moins cher et moins de bruit). Historique : une première version appliquait une marge de 0,03 au rappel seul ; nous l'avons corrigée après avoir vu le rappel, mais avant de voir les résultats Ragas, en constatant qu'elle choisissait mécaniquement le plus grand k.

**Attention : cette comparaison a été mesurée avec l'index de la variante D (un évènement = un chunk), avant le passage à `P_1000`, et n'a pas été refaite.** Résultat de la récupération (17 questions avec évènements attendus) :

| Configuration | Fiches | Rappel | Questions où le seuil est atteint |
| --- | --- | --- | --- |
| k05 (3 + 2) | 5 | 0,55 | 0,59 |
| k08 (5 + 3) | 8 | 0,69 | 0,71 |
| k10 (6 + 4) | 10 | 0,71 | 0,71 |
| k13 (8 + 5, actuelle) | 13 | 0,84 | 0,94 |
| k20 (12 + 8) | 20 | 0,89 | 0,94 |
| k33 (20 + 13) | 33 | 0,93 | 0,94 |

Lecture : avec 10 fiches seulement, 71 % des questions atteignent leur seuil ; à 13 fiches on passe à 94 % et cette part ne progresse plus ensuite. Au-delà de 13, on gagne un peu de rappel mais on envoie davantage de texte au modèle.

## Tests

```
docker compose run --rm api python -m pytest -q
```

Un résumé des résultats est dans `docs/resultats_tests.md`. Les tests couvrent le nettoyage, le découpage (toutes les techniques), l'index, la recherche, la chaîne RAG, l'API (avec une fausse chaîne, sans appel à Mistral) et la reconstruction de l'index (avec de faux vecteurs). Aucun test n'appelle Mistral ni ne consomme de crédit.

Sur un Windows où le contrôle intelligent des applications bloque Faiss, les tests qui chargent Faiss échouent hors Docker ; ils passent tous dans Docker.

## Limites connues

- **Sélection par le modèle :** le choix des évènements pertinents peut inclure un évènement en trop ou en oublier un (compromis entre précision et rappel).
- **Statut au jour près :** un évènement du jour est traité à la granularité de la journée, pas de l'heure.
- **Villes mal orthographiées** non reconnues.
- **Données :** orthographes de villes variables, environ 3,4 % d'évènements sans département (donc potentiellement manqués), quelques évènements non culturels restants. Environ 96 % des évènements de la base sont déjà passés.
- **Pas de filtre par date dans la recherche :** une question « ce week-end » dépend de la compréhension du modèle.
- **Pas d'historique de conversation :** chaque question est traitée seule.
- **Tutoiement ou vouvoiement :** l'introduction écrite par le modèle varie d'une exécution à l'autre.
- **Connexion internet nécessaire :** Mistral est appelé à chaque question (vectorisation de la question et génération).
- **Réglages mesurés sur un index précédent :** le nombre de fiches (13) a été comparé avec la variante D ; il n'a pas été remesuré avec `P_1000`.
- **Jeu de réglage biaisé :** seul le jeu de validation (H01 à H09) sert de mesure.
- **Ragas :** le correcteur est un modèle de langage (notes variables, indulgence possible envers un modèle de la même famille) ; la version de Ragas est figée car ses classes utilisées sont signalées comme dépréciées ; il ne s'installe que dans Docker.
- **Limite de l'API Open Agenda :** 10 000 résultats par requête. La zone en contient environ 2 800 ; un changement de zone ou de période demanderait de vérifier cette limite.
- **Coûts indicatifs :** environ 4 centimes d'euro par reconstruction complète, moins d'un centime par série de questions de test.

Les fichiers `explore_*.py` à la racine sont des scripts d'exploration de l'API, utilisés au début pour choisir les filtres.
