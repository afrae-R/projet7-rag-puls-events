"""Étape 3 (suite) : les techniques de découpage (chunking) que l'on compare.

Un « découpeur » est un objet qui possède une méthode split_text(texte) et qui renvoie une liste de
morceaux de texte. Tous les découpeurs de ce fichier ont la même méthode, donc le reste du programme
(decouper_evenements.py) peut les utiliser sans rien changer.

Les techniques :

  naïve (taille fixe)  On coupe tous les N caractères, sans regarder le texte. Un mot ou une phrase peut
                       être coupé en deux. Un chevauchement répète la fin d'un morceau au début du suivant.
  récursive            Technique de LangChain (voir decouper_evenements.creer_decoupeur) : on essaie de couper
                       à la fin d'un paragraphe, sinon d'une ligne, sinon d'une phrase, sinon entre deux mots.
  par phrases          On sépare le texte en phrases entières, puis on regroupe des phrases voisines tant que
                       le morceau reste sous la taille maximale. Une phrase n'est jamais coupée.
  sémantique           On calcule le vecteur (mistral-embed) de chaque phrase, puis on coupe là où deux phrases
                       voisines se ressemblent le moins, donc là où le sujet change.
  évènement entier     Pas de découpage : un évènement = un morceau (la structure du jeu de données).

Limite connue du découpage en phrases : la fin d'une phrase est repérée par un point, un point
d'exclamation ou d'interrogation suivi d'un espace. Une abréviation comme « M. Dupont » est donc coupée à
tort. Ce défaut est rare dans nos descriptions et touche seulement la technique « par phrases » et la
technique sémantique.
"""
import re

import numpy as np

from src.decouper_evenements import creer_decoupeur

# Fin de phrase : . ! ? ou … suivi d'un espace, ou bien un retour à la ligne.
_FIN_DE_PHRASE = re.compile(r"(?<=[.!?…])\s+|\n+")


def decouper_en_phrases(texte):
    """Sépare un texte en phrases (sans les espaces autour). Un texte vide donne une liste vide."""
    if not texte or not str(texte).strip():
        return []
    phrases = [p.strip() for p in _FIN_DE_PHRASE.split(str(texte))]
    return [p for p in phrases if re.search(r"\w", p)]  # on ignore ce qui ne contient aucune lettre ni chiffre


def regrouper_phrases(phrases, taille):
    """Regroupe des phrases voisines en morceaux de `taille` caractères au plus.

    Une phrase plus longue que `taille` reste seule dans son morceau : on ne coupe jamais une phrase.
    """
    morceaux, courant = [], ""
    for phrase in phrases:
        if courant and len(courant) + 1 + len(phrase) > taille:
            morceaux.append(courant)
            courant = phrase
        else:
            courant = f"{courant} {phrase}" if courant else phrase
    if courant:
        morceaux.append(courant)
    return morceaux


class DecoupeurNaif:
    """Coupe tous les `taille` caractères, sans tenir compte des mots ni des phrases."""

    def __init__(self, taille, chevauchement=0):
        if taille <= 0 or not 0 <= chevauchement < taille:
            raise ValueError("La taille doit être positive et le chevauchement plus petit que la taille.")
        self.taille = taille
        self.chevauchement = chevauchement

    def split_text(self, texte):
        texte = "" if texte is None else str(texte)
        pas = self.taille - self.chevauchement
        morceaux = []
        debut = 0
        while debut < len(texte):
            morceau = texte[debut:debut + self.taille].strip()
            if morceau:
                morceaux.append(morceau)
            if debut + self.taille >= len(texte):  # le dernier morceau atteint la fin du texte
                break
            debut += pas
        return morceaux


class DecoupeurPhrases:
    """Regroupe des phrases entières jusqu'à une taille maximale."""

    def __init__(self, taille):
        if taille <= 0:
            raise ValueError("La taille doit être positive.")
        self.taille = taille

    def split_text(self, texte):
        return regrouper_phrases(decouper_en_phrases(texte), self.taille)


class DecoupeurSemantique:
    """Coupe là où le sens change entre deux phrases voisines.

    Principe :
      1. on sépare le texte en phrases et on calcule le vecteur de chacune (mistral-embed) ;
      2. pour chaque paire de phrases voisines, on calcule une « distance » : 1 moins la ressemblance
         (cosinus). Plus elle est grande, plus le sujet change entre les deux phrases ;
      3. on coupe aux endroits où la distance dépasse un seuil. Le seuil est le `percentile` de toutes les
         distances du jeu de données (par exemple 90 : on coupe aux 10 % de frontières les plus marquées) ;
      4. un morceau qui dépasse `taille_max` est recoupé par phrases.

    Le seuil est calculé une fois pour tout le jeu de données (méthode calibrer), pas évènement par
    évènement : sinon un texte parfaitement cohérent serait coupé quand même, au moins une fois.
    Les vecteurs des phrases sont gardés en mémoire pour ne les demander qu'une fois à Mistral.
    """

    def __init__(self, embeddings, percentile=90, taille_max=1500):
        if not 0 < percentile < 100:
            raise ValueError("Le percentile doit être strictement entre 0 et 100.")
        self.embeddings = embeddings
        self.percentile = percentile
        self.taille_max = taille_max
        self.seuil = None
        self._vecteurs = {}  # phrase -> vecteur

    def _vecteurs_de(self, phrases):
        manquantes = sorted({p for p in phrases if p not in self._vecteurs})
        if manquantes:
            for phrase, vecteur in zip(manquantes, self.embeddings.embed_documents(manquantes)):
                self._vecteurs[phrase] = np.asarray(vecteur, dtype=float)
        return [self._vecteurs[p] for p in phrases]

    def _distances(self, phrases):
        """Distance entre chaque phrase et la suivante (une valeur de moins que de phrases)."""
        vecteurs = self._vecteurs_de(phrases)
        distances = []
        for a, b in zip(vecteurs, vecteurs[1:]):
            norme = np.linalg.norm(a) * np.linalg.norm(b)
            distances.append(1.0 - float(np.dot(a, b) / norme) if norme else 1.0)
        return distances

    def calibrer(self, textes):
        """Fixe le seuil de coupure à partir de tous les textes du jeu de données."""
        toutes = []
        for texte in textes:
            phrases = decouper_en_phrases(texte)
            if len(phrases) >= 2:
                toutes.extend(self._distances(phrases))
        self.seuil = float(np.percentile(toutes, self.percentile)) if toutes else None
        return self.seuil

    def split_text(self, texte):
        phrases = decouper_en_phrases(texte)
        if len(phrases) < 2:
            return phrases
        if self.seuil is None:  # pas de calibrage préalable : on se base sur ce seul texte
            self.calibrer([texte])
        distances = self._distances(phrases)
        groupes, courant = [], [phrases[0]]
        for phrase, distance in zip(phrases[1:], distances):
            if distance > self.seuil:
                groupes.append(courant)
                courant = [phrase]
            else:
                courant.append(phrase)
        groupes.append(courant)
        morceaux = []
        for groupe in groupes:
            morceaux.extend(regrouper_phrases(groupe, self.taille_max))  # recoupe un groupe trop long, par phrases
        return morceaux


TECHNIQUES = ("recursive", "naive", "phrases", "semantique", "entier")


def creer_decoupeur_technique(technique, taille=None, chevauchement=0, embeddings=None, percentile=None):
    """Fabrique le découpeur d'une technique. `embeddings` n'est nécessaire que pour « semantique »."""
    if technique in ("recursive", "entier"):
        return creer_decoupeur(taille, chevauchement)
    if technique == "naive":
        return DecoupeurNaif(taille, chevauchement)
    if technique == "phrases":
        return DecoupeurPhrases(taille)
    if technique == "semantique":
        if embeddings is None:
            raise ValueError("La technique sémantique a besoin du modèle d'embedding.")
        return DecoupeurSemantique(embeddings, percentile=percentile, taille_max=taille)
    raise ValueError(f"Technique inconnue : {technique}. Choix : {', '.join(TECHNIQUES)}")
