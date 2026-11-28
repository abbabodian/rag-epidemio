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

    def lister_documents(self) -> list[dict]:
        """Agrège les chunks par document (nom, nb texte, nb image)."""
        agg: dict[str, dict] = {}
        for collection, typ in ((self.texte, "texte"), (self.image, "image")):
            try:
                res = collection.get(include=["metadatas"])
            except Exception:
                continue
            for md in res.get("metadatas") or []:
                nom = (md or {}).get("document", "?")
                e = agg.setdefault(nom, {"document": nom, "texte": 0, "image": 0})
                e[typ] += 1
        return sorted(agg.values(), key=lambda x: x["document"])

    def supprimer_document(self, document: str) -> dict:
        """Retire tous les chunks d'un document des deux collections."""
        avant = self.compter()
        self.texte.delete(where={"document": document})
        self.image.delete(where={"document": document})
        apres = self.compter()
        supprimes = (avant["texte"] - apres["texte"]) + (avant["image"] - apres["image"])
        return {"document": document, "chunks_supprimes": supprimes}

    def reinitialiser(self) -> dict:
        """Vide entièrement la base (supprime puis recrée les deux collections)."""
        self._client.delete_collection(COLLECTION_TEXTE)
        self._client.delete_collection(COLLECTION_IMAGE)
        self.texte = self._client.get_or_create_collection(
            COLLECTION_TEXTE, metadata={"hnsw:space": "cosine"}
        )
        self.image = self._client.get_or_create_collection(
            COLLECTION_IMAGE, metadata={"hnsw:space": "cosine"}
        )
        return {"statut": "réinitialisé", "index": self.compter()}


def _resultat_vide() -> dict:
    return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}