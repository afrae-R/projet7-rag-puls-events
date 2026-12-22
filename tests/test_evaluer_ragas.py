"""Tests de l'évaluation Ragas avec un FAUX correcteur : sans internet, sans coût.

Le faux correcteur répond du JSON valide d'après le schéma demandé par Ragas : les notes n'ont aucun sens,
on vérifie seulement que toute la chaîne (questions, contextes, 4 mesures, résumé) fonctionne.
"""
import json
import math
import os
import re

import pytest
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult, LLMResult
from langchain_core.runnables import RunnableLambda

from src import evaluer_ragas as er
from src import rag
from src.rag import ReponseChoisie


def test_la_statistique_d_usage_de_ragas_est_desactivee():
    assert os.environ["RAGAS_DO_NOT_TRACK"].lower() == "true"


def test_moyenne_ignore_les_notes_absentes():
    assert er.moyenne([1.0, None, 0.5, float("nan")]) == (0.75, 2, 4)
    assert er.moyenne([None, None]) == (None, 0, 2)


def _ligne(identifiant, **notes):
    base = {nom: None for nom, _ in er.MESURES}
    base.update(notes)
    return {"id": identifiant, **base}


def test_resumer_separe_questions_neuves_et_de_reglage():
    lignes = [_ligne("Q01", fidelite=1.0), _ligne("Q02", fidelite=0.0), _ligne("H01", fidelite=0.5), _ligne("H02")]
    assert er.resumer(lignes)["fidelite"] == {"moyenne": 0.5, "notes": 3, "questions": 4}
    assert er.resumer(lignes, "H")["fidelite"] == {"moyenne": 0.5, "notes": 1, "questions": 2}
    assert er.resumer(lignes, "Q")["pertinence_reponse"]["moyenne"] is None


def test_le_compteur_additionne_appels_et_tokens():
    compteur = er.CompteurAppels()
    message = AIMessage(content="x", usage_metadata={"input_tokens": 10, "output_tokens": 3, "total_tokens": 13})
    resultat = LLMResult(generations=[[ChatGeneration(message=message)]])
    compteur.on_llm_end(resultat)
    compteur.on_llm_end(resultat)
    assert (compteur.appels, compteur.tokens_entree, compteur.tokens_sortie) == (2, 20, 6)


# ---------- chaîne RAG factice ----------
def _base():
    documents = [
        Document(
            page_content=f"Titre : Concert {i}\nDates : Samedi {i} juin\nLieu : Théâtre, Nice",
            metadata={
                "uid": i, "title_fr": f"Concert {i}", "location_city": "Nice", "daterange_fr": f"Samedi {i} juin",
                "canonicalurl": f"http://evenement/{i}",
                "firstdate_begin": "2027-03-01 18:00:00+00:00", "lastdate_end": "2027-03-01 20:00:00+00:00",
            },
        ) for i in range(4)
    ]
    return FAISS.from_documents(documents, DeterministicFakeEmbedding(size=16))


def _chaine():
    faux_llm = RunnableLambda(lambda _prompt: ReponseChoisie(introduction="Voici des concerts.", evenements=[1, 2]))
    return rag.construire_chaine(_base(), faux_llm, k_futurs=3, k_passes=1)


def _cas(identifiant, question="Un concert à Nice ?"):
    return {
        "id": identifiant, "categorie": "test", "question": question, "reponse_attendue": "Des concerts à Nice.",
        "titres_attendus": "Concert 1", "seuil": "1", "phrase_attendue": "", "phrase_interdite": "",
    }


def test_recueillir_garde_reponse_contextes_et_classement():
    (e,) = er.recueillir(_chaine(), [_cas("H01")], aujourdhui="2026-12-12")
    assert e["reponse"].startswith("Voici des concerts.")
    assert len(e["contextes"]) == 3 and e["contextes"][0].startswith("[Évènement 1]")
    assert e["reference"] == "Des concerts à Nice."
    assert e["erreur"] == "" and e["verdict_auto"] in ("correcte", "partiellement correcte", "incorrecte")


def test_recueillir_survit_a_une_panne_sur_une_question():
    class Panne:
        def invoke(self, _):
            raise RuntimeError("panne")
    (e,) = er.recueillir(Panne(), [_cas("H01")])
    assert e["erreur"] == "RuntimeError" and e["verdict_auto"] == "incorrecte" and e["contextes"] == []


# ---------- Ragas complet avec un faux correcteur ----------
def _exemple(schema, defs):
    if "$ref" in schema:
        return _exemple(defs[schema["$ref"].split("/")[-1]], defs)
    if "anyOf" in schema:
        return next(_exemple(s, defs) for s in schema["anyOf"] if s.get("type") != "null")
    genre = schema.get("type")
    if genre == "object":
        return {k: _exemple(v, defs) for k, v in schema.get("properties", {}).items()}
    if genre == "array":
        return [_exemple(schema.get("items", {}), defs)]
    return {"integer": 1, "number": 1, "boolean": True}.get(genre, "texte")


class FauxJuge(BaseChatModel):
    @property
    def _llm_type(self):
        return "faux"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        texte = "\n".join(str(m.content) for m in messages)
        trouve = re.search(r"JSON Schema:\s*(\{.*\})\s*(?:\n|$)", texte, re.S)
        sortie = {}
        if trouve:
            schema, _ = json.JSONDecoder().raw_decode(trouve.group(1))
            sortie = _exemple(schema, schema.get("$defs", {}))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(sortie)))])


class FauxesVecteurs(Embeddings):
    def embed_documents(self, textes):
        return [[float(len(t) % 7 + 1), 1.0, 0.5] for t in textes]

    def embed_query(self, texte):
        return self.embed_documents([texte])[0]


def test_ragas_donne_les_quatre_mesures_et_ignore_une_question_en_panne():
    pytest.importorskip("ragas")
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    class UnSurDeux:
        """Chaîne factice : la deuxième question tombe en panne."""
        def __init__(self):
            self.vraie, self.n = _chaine(), 0

        def invoke(self, entree):
            self.n += 1
            if self.n == 2:
                raise RuntimeError("panne")
            return self.vraie.invoke(entree)

    lignes = er.evaluer_avec_ragas(
        UnSurDeux(), [_cas("H01"), _cas("H02")], LangchainLLMWrapper(FauxJuge()),
        LangchainEmbeddingsWrapper(FauxesVecteurs()), aujourdhui="2026-12-12", travailleurs=1,
    )
    assert [l["id"] for l in lignes] == ["H01", "H02"]
    for nom, _ in er.MESURES:
        note = lignes[0][nom]
        assert note is not None and 0.0 <= note <= 1.0 and not math.isnan(note), nom
        assert lignes[1][nom] is None, nom      # panne : pas de note, pas de 0 inventé
    assert lignes[1]["erreur"] == "RuntimeError" and lignes[0]["nombre_contextes"] == 3


def test_enregistrer_ecrit_un_csv(tmp_path):
    chemin = tmp_path / "sous" / "ragas.csv"
    er.enregistrer([{"id": "Q01", "fidelite": 0.5}], str(chemin))
    assert chemin.read_text(encoding="utf-8-sig").splitlines() == ["id,fidelite", "Q01,0.5"]


def test_additionner_utilisations_ignore_les_compteurs_imbriques():
    """Mistral renvoie parfois un dictionnaire dans les compteurs : on additionne seulement les nombres."""
    from src.evaluer_ragas import additionner_utilisations

    sorties = [
        {"token_usage": {"prompt_tokens": 10, "total_tokens": 15, "details": {"cache": 0}}},
        None,
        {"token_usage": {"prompt_tokens": 5, "total_tokens": 7, "details": {"cache": 1}}},
    ]
    assert additionner_utilisations(sorties, "m") == {
        "token_usage": {"prompt_tokens": 15, "total_tokens": 22}, "model_name": "m"}
