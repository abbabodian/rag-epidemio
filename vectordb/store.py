"""
Base vectorielle ChromaDB (chapitre 4.5 du mémoire).

Deux collections, une par espace vectoriel (texte/tableaux via MiniLM,
images via CLIP — cf. rag/embeddings.py). Base embarquée, persistée sur
disque, sans serveur séparé à administrer.
"""

from __future__ import annotations

import os
from pathlib import Path

import chromadb

CHROMA_DIR = os.environ.get("CHROMA_PERSIST_DIR", "vectordb/chroma")
COLLECTION_TEXTE = "chunks_texte"
COLLECTION_IMAGE = "chunks_image"


class BaseVectorielle:
    def __init__(self, dossier: str | Path = CHROMA_DIR):
        Path(dossier).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(dossier))
        self.texte = self._client.get_or_create_collection(
            COLLECTION_TEXTE, metadata={"hnsw:space": "cosine"}
        )
        self.image = self._client.get_or_create_collection(
            COLLECTION_IMAGE, metadata={"hnsw:space": "cosine"}
        )

    # -- Indexation -----------------------------------------------------------

    def indexer_chunk(
        self,
        chunk_id: str,
        embedding: list[float],
        contenu: str,
        metadonnees: dict,
        type_chunk: str,
    ) -> None:
        collection = self.texte if type_chunk in ("texte", "tableau") else self.image
        collection.add(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[contenu],
            metadatas=[metadonnees],
        )

    # -- Recherche --------------------------------------------------------------

    def rechercher_texte(self, embedding: list[float], k: int = 4) -> dict:
        n = self.texte.count()
        if n == 0:
            return _resultat_vide()
        return self.texte.query(query_embeddings=[embedding], n_results=min(k, n))

    def rechercher_image(self, embedding: list[float], k: int = 4) -> dict:
        n = self.image.count()
        if n == 0:
            return _resultat_vide()
        return self.image.query(query_embeddings=[embedding], n_results=min(k, n))

    # -- Utilitaires --------------------------------------------------------------

    def compter(self) -> dict:
        return {"texte": self.texte.count(), "image": self.image.count()}

    def document_deja_indexe(self, document: str) -> bool:
        res = self.texte.get(where={"document": document}, limit=1)
        if res["ids"]:
            return True
        res = self.image.get(where={"document": document}, limit=1)
        return len(res["ids"]) > 0

    def obtenir(self, chunk_id: str) -> dict | None:
        for collection in (self.texte, self.image):
            res = collection.get(ids=[chunk_id])
            if res["ids"]:
                return {"contenu": res["documents"][0], "metadonnees": res["metadatas"][0]}
        return None


def _resultat_vide() -> dict:
    return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
