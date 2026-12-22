"""Étape 2 (partie « Récupérer ») : télécharge les évènements Open Agenda.

On garde uniquement les évènements d'un département, récents ou à venir
(c'est-à-dire qui se terminent moins d'un an avant aujourd'hui, ou plus tard).
Le résultat « brut » (non nettoyé) est enregistré dans un fichier CSV.
"""
import os
from datetime import date, timedelta

import pandas as pd
import requests

URL = (
    "https://public.opendatasoft.com/api/explore/v2.1/catalog/"
    "datasets/evenements-publics-openagenda/records"
)
DEPARTEMENT = "Alpes-Maritimes"
TAILLE_PAGE = 100          # nombre maximum d'évènements par demande
LIMITE_API = 10000         # l'API ne permet pas d'aller au-delà de 10 000 résultats
DOSSIER_DATA = "data"
FICHIER_SORTIE = os.path.join(DOSSIER_DATA, "evenements_alpes_maritimes_brut.csv")

# Les colonnes utiles pour le chatbot (les autres, comme les images, sont laissées de côté)
COLONNES = [
    "uid", "slug", "canonicalurl", "title_fr", "description_fr",
    "longdescription_fr", "conditions_fr", "keywords_fr", "daterange_fr",
    "firstdate_begin", "lastdate_end", "updatedat",
    "location_name", "location_address", "location_city",
    "location_postalcode", "location_department", "location_region",
]


def date_limite(jours=365):
    """Renvoie la date d'il y a `jours` jours, au format AAAA-MM-JJ."""
    return (date.today() - timedelta(days=jours)).isoformat()


def construire_filtre(departement, limite):
    """Construit la condition envoyée à l'API (département + évènements récents)."""
    return f"location_department = '{departement}' AND lastdate_end >= date'{limite}'"


def recuperer_evenements(departement=DEPARTEMENT, limite=None):
    """Télécharge tous les évènements du département, page par page."""
    if limite is None:
        limite = date_limite()
    filtre = construire_filtre(departement, limite)

    evenements = []
    total_annonce = None
    decalage = 0  # « offset » : combien d'évènements on saute avant de lire la page

    while True:
        parametres = {
            "where": filtre,
            "select": ", ".join(COLONNES),
            "order_by": "uid",
            "limit": TAILLE_PAGE,
            "offset": decalage,
        }
        reponse = requests.get(URL, params=parametres, timeout=60)
        reponse.raise_for_status()
        donnees = reponse.json()

        if total_annonce is None:
            total_annonce = donnees["total_count"]
            if total_annonce > LIMITE_API:
                raise ValueError(
                    f"{total_annonce} évènements : au-delà de la limite de l'API "
                    f"({LIMITE_API}). Il faut filtrer plus précisément."
                )

        page = donnees["results"]
        evenements.extend(page)
        print(f"  {len(evenements)} / {total_annonce} évènements récupérés")

        if len(page) < TAILLE_PAGE:  # dernière page : elle n'est pas pleine
            break
        decalage += TAILLE_PAGE

    # Vérification : a-t-on reçu autant d'évènements que l'API en annonçait ?
    if len(evenements) != total_annonce:
        raise ValueError(
            f"Reçu {len(evenements)} évènements, mais l'API en annonçait {total_annonce}."
        )
    return evenements


def main():
    print(f"Récupération des évènements : {DEPARTEMENT}, depuis le {date_limite()}")
    evenements = recuperer_evenements()
    tableau = pd.DataFrame(evenements)

    os.makedirs(DOSSIER_DATA, exist_ok=True)
    tableau.to_csv(FICHIER_SORTIE, index=False, encoding="utf-8-sig")
    print(f"\nTerminé : {len(tableau)} lignes, {len(tableau.columns)} colonnes")
    print("Fichier enregistré :", FICHIER_SORTIE)


if __name__ == "__main__":
    main()
