"""Garde-fous sur les bibliothèques installées : détectent un environnement (ou une image Docker) incompatible
AVANT qu'il ne fasse planter l'API à la première question."""


def test_tokenizers_possede_encode_batch():
    """langchain-mistralai appelle Tokenizer.encode_batch à chaque question. La version 1.0.0 de « tokenizers »
    l'a supprimée : l'API répondait alors « erreur interne ». Si ce test échoue, il faut figer tokenizers à 0.23.3."""
    from tokenizers import Tokenizer
    assert hasattr(Tokenizer, "encode_batch")
