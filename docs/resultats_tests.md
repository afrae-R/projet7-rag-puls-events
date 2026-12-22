# Résumé des résultats de tests

Date : 22 décembre 2026. Variante de production : découpage par phrases, 1 000 caractères (`P_1000`), 13 fiches données au modèle.

## 1. Tests automatiques (pytest)

Commande : `docker compose run --rm api python -m pytest -q`

Résultat : **210 réussis, 0 échec** (8 avertissements de bibliothèques tierces, sans lien avec le projet).

Aucun test n'appelle Mistral ni ne consomme de crédit : le modèle et les vecteurs sont remplacés par de faux objets.

| Fichier | Tests | Ce qui est vérifié |
| --- | --- | --- |
| test_recuperation.py | 5 | Collecte Open Agenda |
| test_nettoyage.py | 11 | Nettoyage, doublons, agendas non culturels |
| test_decoupage.py | 9 | Découpage de production (phrases, 1 000 caractères) |
| test_techniques_decoupage.py | 30 | Techniques naïve, par phrases, sémantique |
| test_index.py | 5 | Construction de l'index Faiss |
| test_recherche.py | 23 | Recherche, ville, évènements à venir puis passés, un chunk par évènement |
| test_rag.py | 29 | Chaîne RAG : numéros inconnus ou répétés, statuts, hors sujet |
| test_api.py | 28 | Routes /health, /metadata, /ask, /rebuild ; erreurs 401, 403, 409, 422, 503 |
| test_metadonnees.py | 12 | Contenu de /metadata (villes regroupées, statuts, période) |
| test_reconstruire.py | 6 | Reconstruction sûre de l'index |
| test_evaluation.py | 12 | Évaluation sur le jeu annoté |
| test_evaluer_ragas.py | 9 | Évaluation Ragas |
| test_comparer_decoupages.py | 22 | Comparaison des douze variantes, règle de décision, écart apparié |
| test_comparer_k.py | 8 | Comparaison du nombre de fiches |
| test_environnement.py | 1 | Environnement |

## 2. Évaluation du chatbot sur 23 questions annotées (variante de production)

Verdict automatique : 21 réponses correctes, 2 incorrectes (Q02, Q07). Les 9 questions neuves (H01 à H09) sont toutes correctes selon ce verdict. Relecture humaine, plus sévère (22 décembre 2026) : 5 correctes (H01, H04, H05, H07, H09), 4 partielles (H02, H03, H06, H08), 0 incorrecte.

Aucun titre, date ou lien inventé dans les tests : ces éléments sont copiés depuis la base par le code.

| Jeu de questions | Fidélité | Pertinence | Précision du contexte | Rappel du contexte |
| --- | --- | --- | --- | --- |
| 23 questions | 0,77 | 0,62 | 0,62 | 0,48 |
| H01 à H09 (neuves) | 0,87 | 0,71 | 0,76 | 0,63 |
| Q01 à Q14 (réglage) | 0,71 | 0,56 | 0,51 | 0,38 |

Rappel des évènements attendus parmi les fiches données au modèle : 0,84 (H : 0,93 ; Q : 0,77).

Limites : jeu réduit (23 questions), notes du correcteur Ragas variables d'une exécution à l'autre, correcteur de la même famille que le chatbot. Détails et analyse dans le rapport technique (sections 7 et 8).

## 3. Comparaison de douze variantes de découpage

Moyenne Ragas : de 0,57 à 0,62. Retenue par la règle écrite à l'avance : `P_1000` (0,62). Écart avec `D` (un évènement = un chunk) : +0,035, intervalle à 95 % de -0,03 à +0,10, donc non significatif. Tableau complet dans le README et dans le rapport technique (section 3).
