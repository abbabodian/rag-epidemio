"""
Tests de la base vectorielle avec des embeddings FACTICES (vecteurs
aléatoires de la bonne dimension), pour vérifier le câblage stockage /
recherche sans dépendre d'un accès réseau à Hugging Face. La qualité
sémantique réelle des embeddings MiniLM/CLIP est hors du périmètre de
ce test (cf. chapitre 5 du mémoire pour l'évaluation qualitative).
"""

import random

from vectordb.store import BaseVectorielle

DIM_TEXTE = 384
DIM_IMAGE = 512


def vecteur_aleatoire(dim: int, graine: int) -> list[float]:
    rnd = random.Random(graine)
    return [rnd.uniform(-1, 1) for _ in range(dim)]


def test_indexation_et_recherche_texte(tmp_path):
    base = BaseVectorielle(dossier=tmp_path)
    base.indexer_chunk(
        chunk_id="c1", embedding=vecteur_aleatoire(DIM_TEXTE, 1),
        contenu="Le taux d'attaque à Touba est de 23 pour 100 000 habitants.",
        metadonnees={"document": "sitrep15", "page": 4, "type": "texte"},
        type_chunk="texte",
    )
    resultat = base.rechercher_texte(vecteur_aleatoire(DIM_TEXTE, 1), k=1)
    assert resultat["ids"][0] == ["c1"]
    assert "Touba" in resultat["documents"][0][0]


def test_indexation_et_recherche_image(tmp_path):
    base = BaseVectorielle(dossier=tmp_path)
    base.indexer_chunk(
        chunk_id="img1", embedding=vecteur_aleatoire(DIM_IMAGE, 2),
        contenu="data/traites/sitrep15/images/p7_carte.png",
        metadonnees={"document": "sitrep15", "page": 7, "type": "image"},
        type_chunk="image",
    )
    resultat = base.rechercher_image(vecteur_aleatoire(DIM_IMAGE, 2), k=1)
    assert resultat["ids"][0] == ["img1"]


def test_recherche_sur_base_vide_ne_leve_pas_exception(tmp_path):
    base = BaseVectorielle(dossier=tmp_path)
    resultat = base.rechercher_texte(vecteur_aleatoire(DIM_TEXTE, 3), k=4)
    assert resultat["ids"][0] == []


def test_document_deja_indexe(tmp_path):
    base = BaseVectorielle(dossier=tmp_path)
    assert not base.document_deja_indexe("sitrep15")
    base.indexer_chunk(
        chunk_id="c1", embedding=vecteur_aleatoire(DIM_TEXTE, 1), contenu="texte",
        metadonnees={"document": "sitrep15", "page": 1, "type": "texte"},
        type_chunk="texte",
    )
    assert base.document_deja_indexe("sitrep15")
    assert not base.document_deja_indexe("autre_rapport")


def test_compter(tmp_path):
    base = BaseVectorielle(dossier=tmp_path)
    base.indexer_chunk(
        chunk_id="c1", embedding=vecteur_aleatoire(DIM_TEXTE, 1), contenu="texte",
        metadonnees={"document": "d", "page": 1, "type": "texte"}, type_chunk="texte",
    )
    base.indexer_chunk(
        chunk_id="img1", embedding=vecteur_aleatoire(DIM_IMAGE, 2), contenu="chemin.png",
        metadonnees={"document": "d", "page": 1, "type": "image"}, type_chunk="image",
    )
    assert base.compter() == {"texte": 1, "image": 1}
