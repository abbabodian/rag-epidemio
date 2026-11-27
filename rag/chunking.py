"""
Découpage des éléments extraits en chunks prêts à être vectorisés.

Les tableaux et les images sont déjà des unités atomiques (un tableau ou
une image = un chunk). Seul le texte, potentiellement long, est redécoupé
en segments de taille limitée avec un léger chevauchement, pour respecter
la fenêtre d'entrée des modèles d'embeddings et du modèle génératif.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import uuid4

from ingestion.extracteur import ElementExtrait

TAILLE_CHUNK = 800  # caractères
CHEVAUCHEMENT = 120  # caractères


@dataclass
class Chunk:
    id: str
    type: str  # "texte" | "tableau" | "image"
    contenu: str  # texte, tableau markdown, ou chemin de l'image
    document: str  # nom du document source (sans extension)
    page: int
    metadonnees: dict = field(default_factory=dict)


def _decouper_texte(
    texte: str, taille: int = TAILLE_CHUNK, chevauchement: int = CHEVAUCHEMENT
) -> list[str]:
    """Découpe un texte long en segments, en essayant de couper sur une
    fin de phrase ou un saut de ligne plutôt qu'au milieu d'un mot."""
    if len(texte) <= taille:
        return [texte] if texte.strip() else []

    segments = []
    debut = 0
    while debut < len(texte):
        fin = min(debut + taille, len(texte))
        if fin < len(texte):
            coupure = max(texte.rfind(". ", debut, fin), texte.rfind("\n", debut, fin))
            if coupure > debut + taille // 2:
                fin = coupure + 1
        segment = texte[debut:fin].strip()
        if segment:
            segments.append(segment)
        debut = fin - chevauchement if fin < len(texte) else fin
    return segments


def chunker_elements(elements: list[ElementExtrait], document: str) -> list[Chunk]:
    """Transforme les éléments extraits d'un document en chunks indexables."""
    chunks: list[Chunk] = []
    for el in elements:
        if el.type == "texte":
            for segment in _decouper_texte(el.contenu):
                chunks.append(
                    Chunk(
                        id=str(uuid4()),
                        type="texte",
                        contenu=segment,
                        document=document,
                        page=el.page,
                        metadonnees=dict(el.metadonnees),
                    )
                )
        else:  # tableau ou image : unité atomique, un seul chunk
            chunks.append(
                Chunk(
                    id=str(uuid4()),
                    type=el.type,
                    contenu=el.contenu,
                    document=document,
                    page=el.page,
                    metadonnees=dict(el.metadonnees),
                )
            )
    return chunks
