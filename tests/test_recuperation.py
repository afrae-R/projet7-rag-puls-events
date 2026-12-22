"""Tests de la récupération. On n'appelle PAS le vrai site : on utilise une fausse API."""
from datetime import date

import pytest

from src import recuperer_evenements as rec


class FausseReponse:
    """Imite la réponse d'une API, pour tester sans internet."""

    def __init__(self, contenu):
        self.contenu = contenu

    def raise_for_status(self):
        pass

    def json(self):
        return self.contenu


def _fausse_api(monkeypatch, total, tailles_pages):
    """Remplace requests.get : renvoie successivement des pages de tailles données."""
    pages = iter(tailles_pages)
    appels = []

    def faux_get(url, params=None, timeout=None):
        appels.append(params)
        taille = next(pages)
        return FausseReponse({"total_count": total, "results": [{"uid": i} for i in range(taille)]})

    monkeypatch.setattr(rec.requests, "get", faux_get)
    return appels


def test_date_limite_format_et_valeur():
    assert rec.date_limite(0) == date.today().isoformat()
    assert len(rec.date_limite()) == 10  # AAAA-MM-JJ


def test_construire_filtre_contient_departement_et_date():
    filtre = rec.construire_filtre("Alpes-Maritimes", "2025-12-07")
    assert "Alpes-Maritimes" in filtre
    assert "2025-12-07" in filtre


def test_recuperer_evenements_lit_toutes_les_pages(monkeypatch):
    appels = _fausse_api(monkeypatch, total=150, tailles_pages=[100, 50])
    evenements = rec.recuperer_evenements()
    assert len(evenements) == 150
    assert [a["offset"] for a in appels] == [0, 100]  # on décale bien de 100 à chaque page


def test_recuperer_evenements_detecte_un_total_incoherent(monkeypatch):
    _fausse_api(monkeypatch, total=150, tailles_pages=[100, 20])  # il en manque 30
    with pytest.raises(ValueError):
        rec.recuperer_evenements()


def test_recuperer_evenements_refuse_plus_de_10000(monkeypatch):
    _fausse_api(monkeypatch, total=20000, tailles_pages=[100])
    with pytest.raises(ValueError):
        rec.recuperer_evenements()
