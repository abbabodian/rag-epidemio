"""
API REST du système RAG multimodal (chapitre 4.6 du mémoire).

Endpoints :
  POST /ingest          indexer un nouveau rapport PDF (texte + images)
  POST /query           poser une question en langage naturel
  GET  /sources/{id}    récupérer la source (texte ou image) d'un chunk
  GET  /health          état du service
  GET  /documents       lister les documents indexés (admin)
  DELETE /documents     supprimer un document (admin)
  POST /admin/reinitialiser  vider le corpus (admin)
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag.pipeline import ingerer_document, interroger
from vectordb.store import BaseVectorielle

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

app = FastAPI(
    title="RAG Multimodal — Veille sanitaire",
    description=(
        "API du système RAG multimodal pour l'analyse de rapports "
        "épidémiologiques (mémoire de Licence, ISI Dakar)."
    ),
    version="0.1.0",
)

_base = BaseVectorielle()

TAILLE_MAX_UPLOAD = 50 * 1024 * 1024  # 50 Mo


class QuestionEntree(BaseModel):
    question: str = Field(..., min_length=1, description="Question en langage naturel")
    k_texte: int = Field(4, ge=0, le=10)
    k_image: int = Field(2, ge=0, le=10)


@app.get("/health")
def health() -> dict:
    return {"statut": "ok", "index": _base.compter()}


@app.post("/ingest")
async def ingest(fichier: UploadFile = File(...)) -> dict:
    nom = Path(fichier.filename or "rapport.pdf").name  # neutralise tout chemin
    if not nom.lower().endswith(".pdf"):
        raise HTTPException(400, "Seuls les fichiers PDF sont acceptés.")

    contenu = await fichier.read()
    if len(contenu) > TAILLE_MAX_UPLOAD:
        raise HTTPException(400, "Fichier trop volumineux (max 50 Mo).")

    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        chemin_tmp = Path(tmp_dir) / nom
        chemin_tmp.write_bytes(contenu)
        try:
            return ingerer_document(str(chemin_tmp), _base)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e


@app.post("/query")
def query(entree: QuestionEntree) -> dict:
    try:
        return interroger(entree.question, _base, k_texte=entree.k_texte, k_image=entree.k_image)
    except Exception as e:
        # Ne jamais renvoyer la trace complète au client (exigence sécurité,
        # chapitre 4.8 du mémoire) : message générique + journalisation serveur.
        logging.getLogger(__name__).exception("Échec de la génération de réponse")
        raise HTTPException(503, "Le modèle vision-langage est indisponible.") from e


@app.get("/sources/{chunk_id}")
def get_source(chunk_id: str):
    resultat = _base.obtenir(chunk_id)
    if resultat is None:
        raise HTTPException(404, "Source introuvable.")

    if resultat["metadonnees"].get("type") == "image":
        chemin = resultat["contenu"]
        if Path(chemin).is_file():
            return FileResponse(chemin)

    return resultat


@app.get("/documents")
def documents() -> dict:
    """Liste les documents indexés (administration)."""
    return {"documents": _base.lister_documents()}


@app.delete("/documents")
def supprimer_document(document: str) -> dict:
    """Supprime un document du corpus (administration)."""
    return _base.supprimer_document(document)


@app.post("/admin/reinitialiser")
def reinitialiser() -> dict:
    """Vide entièrement le corpus (administration)."""
    return _base.reinitialiser()