"""
Orchestration du pipeline RAG : ingestion (extraction -> chunking ->
embeddings -> indexation) et interrogation (retrieval -> génération).

Point d'entrée unique réutilisé par l'API (app/main.py) et l'interface
Streamlit (interface/streamlit_app.py), pour ne pas dupliquer la logique
entre les deux façades.
"""

from __future__ import annotations

import logging
from pathlib import Path

from ingestion.extracteur import ExtracteurPDF
from rag.chunking import chunker_elements
from rag.embeddings import embedder_image, embedder_texte
from rag.retrieval import rechercher
from vectordb.store import BaseVectorielle

logger = logging.getLogger(__name__)


def ingerer_document(
    chemin_pdf: str, base: BaseVectorielle, dossier_traites: str = "data/traites"
) -> dict:
    """Extrait, découpe, vectorise et indexe un rapport PDF. Idempotent :
    un document déjà indexé n'est pas retraité."""
    document = Path(chemin_pdf).stem

    if base.document_deja_indexe(document):
        return {"document": document, "statut": "deja_indexe", "chunks_ajoutes": 0}

    sortie = Path(dossier_traites) / document
    elements = ExtracteurPDF(sortie).extraire(chemin_pdf)
    chunks = chunker_elements(elements, document=document)

    for chunk in chunks:
        embedding = (
            embedder_image(chunk.contenu) if chunk.type == "image" else embedder_texte(chunk.contenu)
        )
        base.indexer_chunk(
            chunk_id=chunk.id,
            embedding=embedding,
            contenu=chunk.contenu,
            type_chunk=chunk.type,
            metadonnees={
                "document": chunk.document,
                "page": chunk.page,
                "type": chunk.type,
            },
        )

    logger.info("%s : %d chunks indexés", document, len(chunks))
    return {"document": document, "statut": "indexe", "chunks_ajoutes": len(chunks)}


def interroger(question: str, base: BaseVectorielle, k_texte: int = 4, k_image: int = 2) -> dict:
    """Recherche les passages pertinents puis génère une réponse sourcée."""
    from models.vlm import generer_reponse  # import tardif : évite d'imposer

    # `requests` aux appelants qui ne font que de l'ingestion (ex. tests).

    passages = rechercher(base, question, k_texte=k_texte, k_image=k_image)
    if not passages:
        return {
            "reponse": "Aucun passage pertinent trouvé dans le corpus indexé pour cette question.",
            "sources": [],
        }

    reponse = generer_reponse(question, passages)
    sources = [
        {"document": p.document, "page": p.page, "type": p.type, "extrait": p.contenu}
        for p in passages
    ]
    return {"reponse": reponse, "sources": sources}
