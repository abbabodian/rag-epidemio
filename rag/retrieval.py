"""
Recherche par similarité combinée texte + image — le "retrieval" du RAG
(chapitre 3.2 du mémoire, diagramme de séquence, étapes 2-3).

Interroge les deux collections de la base vectorielle et fusionne les
résultats en un contexte multimodal unique, trié par pertinence.
"""

from __future__ import annotations

from dataclasses import dataclass

from rag.embeddings import embedder_requete_pour_images, embedder_texte
from vectordb.store import BaseVectorielle


@dataclass
class Passage:
    id: str
    type: str  # "texte" | "tableau" | "image"
    contenu: str
    document: str
    page: int
    distance: float  # cosine distance : plus petit = plus pertinent


def rechercher(
    base: BaseVectorielle, question: str, k_texte: int = 4, k_image: int = 2
) -> list[Passage]:
    """Retourne les passages texte/tableau ET image les plus pertinents
    pour une question, fusionnés en une seule liste triée par pertinence."""
    passages: list[Passage] = []

    if k_texte > 0:
        res_texte = base.rechercher_texte(embedder_texte(question), k=k_texte)
        passages += _vers_passages(res_texte)

    if k_image > 0:
        res_image = base.rechercher_image(embedder_requete_pour_images(question), k=k_image)
        passages += _vers_passages(res_image)

    passages.sort(key=lambda p: p.distance)
    return passages


def _vers_passages(resultat_chroma: dict) -> list[Passage]:
    if not resultat_chroma["ids"][0]:
        return []
    out = []
    for i, cid in enumerate(resultat_chroma["ids"][0]):
        meta = resultat_chroma["metadatas"][0][i]
        out.append(
            Passage(
                id=cid,
                type=meta.get("type", "texte"),
                contenu=resultat_chroma["documents"][0][i],
                document=meta.get("document", "?"),
                page=int(meta.get("page", 0)),
                distance=resultat_chroma["distances"][0][i],
            )
        )
    return out
