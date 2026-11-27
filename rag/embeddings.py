"""
Génération des embeddings texte et image (chapitre 3.3 du mémoire).

Deux modèles distincts :
  - texte / tableaux : sentence-transformers all-MiniLM-L6-v2 (384 dim)
  - images            : CLIP ViT-B/32, via sentence-transformers (512 dim)

Les deux vivent dans des espaces vectoriels différents : ils sont donc
stockés dans deux collections ChromaDB séparées (cf. vectordb/store.py)
et interrogés séparément, puis leurs résultats sont fusionnés au moment
du retrieval (cf. rag/retrieval.py). Pour interroger la collection image
à partir d'une question posée en texte, on utilise l'encodeur TEXTE de
CLIP (même espace que ses embeddings d'image), et non MiniLM.

Les modèles sont chargés au premier appel puis mis en cache (lru_cache) :
le premier appel nécessite une connexion internet (téléchargement depuis
Hugging Face) ; les appels suivants réutilisent le cache local du modèle.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PIL import Image
from sentence_transformers import SentenceTransformer

MODELE_TEXTE = "all-MiniLM-L6-v2"
MODELE_CLIP = "clip-ViT-B-32"


@lru_cache(maxsize=1)
def _modele_texte() -> SentenceTransformer:
    return SentenceTransformer(MODELE_TEXTE)


@lru_cache(maxsize=1)
def _modele_clip() -> SentenceTransformer:
    return SentenceTransformer(MODELE_CLIP)


def embedder_texte(texte: str) -> list[float]:
    """Embedding MiniLM d'un texte ou d'un tableau (markdown)."""
    return _modele_texte().encode(texte, normalize_embeddings=True).tolist()


def embedder_image(chemin: str | Path) -> list[float]:
    """Embedding CLIP d'une image (carte, graphique, infographie)."""
    img = Image.open(chemin).convert("RGB")
    return _modele_clip().encode(img, normalize_embeddings=True).tolist()


def embedder_requete_pour_images(question: str) -> list[float]:
    """Embedding CLIP (encodeur texte) d'une question, comparable aux
    embeddings d'images CLIP — permet de retrouver des images pertinentes
    à partir d'une question posée en langage naturel."""
    return _modele_clip().encode(question, normalize_embeddings=True).tolist()
