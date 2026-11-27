"""
Extraction multimodale d'un rapport PDF épidémiologique.

Sépare trois familles d'éléments, chacun rattaché à sa page d'origine :
  - texte    : blocs de texte hors tableaux
  - tableau  : tableaux détectés, convertis en Markdown
  - image    : images matricielles (cartes, graphiques, infographies)
               + rendu de page en secours pour les graphiques vectoriels

Pile : PyMuPDF (fitz) pour texte/tableaux/images, Tesseract via
pytesseract pour l'OCR des éléments visuels (texte des légendes,
titres de cartes...), réutilisé plus tard pour la recherche hybride.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import fitz  # PyMuPDF
import pytesseract
from PIL import Image

logger = logging.getLogger(__name__)

# --- Garde-fous -------------------------------------------------------------
TAILLE_MAX_PDF = 50 * 1024 * 1024        # 50 Mo
LARGEUR_MIN_IMAGE = 120                  # px : filtre les logos / icônes
HAUTEUR_MIN_IMAGE = 120
SEUIL_DESSINS_VECTORIELS = 40            # nb de tracés à partir duquel on
                                         # suppose un graphique vectoriel
SEUIL_TEXTE_PAGE_GRAPHIQUE = 200         # une page avec plus de texte que ça
                                         # n'est pas "juste un graphique",
                                         # même si elle a beaucoup de tracés
                                         # (ex. tableau avec grille de lignes) —
                                         # cf. mémoire §5.5 Limites : ce seuil
                                         # a été calibré sur MIS38.pdf (155 p.),
                                         # qui produisait 57 faux positifs avant
                                         # ce correctif (rendu pleine page +
                                         # OCR sur de simples pages de texte,
                                         # extraction de plusieurs minutes)


@dataclass
class ElementExtrait:
    """Unité de contenu extraite du PDF ; deviendra un Chunk en brique 2."""
    type: str                            # "texte" | "tableau" | "image"
    contenu: str                         # texte brut, tableau Markdown,
                                         # ou chemin du fichier image
    page: int                            # numérotation humaine (1-based)
    metadonnees: dict = field(default_factory=dict)


class ExtracteurPDF:
    def __init__(self, dossier_sortie: str | Path, ocr_actif: bool = True):
        """
        ocr_actif : si False, aucun OCR n'est exécuté (extraction nettement
        plus rapide sur les gros documents). Les images sont quand même
        extraites et indexées via leur embedding CLIP (brique 2) ; seul le
        texte OCR complémentaire des légendes/cartes est alors absent.
        Recommandé : True pour un développement ciblé, False pour une
        première extraction rapide d'un corpus volumineux.
        """
        self.dossier_sortie = Path(dossier_sortie)
        self.dossier_images = self.dossier_sortie / "images"
        self.dossier_images.mkdir(parents=True, exist_ok=True)
        self.ocr_actif = ocr_actif

    # -- API publique ---------------------------------------------------------

    def extraire(self, chemin_pdf: str | Path) -> list[ElementExtrait]:
        chemin_pdf = Path(chemin_pdf)
        self._valider_fichier(chemin_pdf)

        elements: list[ElementExtrait] = []
        try:
            with fitz.open(chemin_pdf) as doc:
                for i, page in enumerate(doc):
                    numero = i + 1
                    zones_tableaux = self._extraire_tableaux(page, numero, elements)
                    self._extraire_texte(page, numero, zones_tableaux, elements)
                    self._extraire_images(doc, page, numero, chemin_pdf.stem, elements)
        except (RuntimeError, ValueError, fitz.FileDataError):
            raise ValueError("Fichier PDF invalide ou corrompu.") from None

        logger.info(
            "%s : %d éléments extraits (%d texte, %d tableaux, %d images)",
            chemin_pdf.name, len(elements),
            sum(e.type == "texte" for e in elements),
            sum(e.type == "tableau" for e in elements),
            sum(e.type == "image" for e in elements),
        )
        return elements

    # -- Validation (exigence sécurité : ne jamais se fier au nom du fichier) --

    @staticmethod
    def _valider_fichier(chemin: Path) -> None:
        if chemin.suffix.lower() != ".pdf":
            raise ValueError("Extension non autorisée : seul le PDF est accepté.")
        if not chemin.is_file():
            raise ValueError("Fichier introuvable.")
        if chemin.stat().st_size > TAILLE_MAX_PDF:
            raise ValueError("Fichier trop volumineux (max 50 Mo).")
        with open(chemin, "rb") as f:
            if f.read(5) != b"%PDF-":                 # nombre magique
                raise ValueError("Contenu invalide : ce n'est pas un vrai PDF.")

    # -- Tableaux ---------------------------------------------------------------

    @staticmethod
    def _est_vrai_tableau(tab) -> bool:
        """Écarte les "faux tableaux" : PyMuPDF prend parfois un simple titre
        de section (ex. « 4.4. Lutte contre le vecteur ») pour un tableau,
        produisant un en-tête sans aucune ligne de données. Indexés tels
        quels, ces fragments quasi vides remontent en tête de recherche et le
        modèle de génération se contente de les recopier au lieu de répondre
        (cf. mémoire §5.5, Limites). On ne garde donc un tableau que s'il a au
        moins 2 colonnes et au moins deux cellules de données non vides en
        dehors de la ligne d'en-tête ; sinon la zone est laissée à
        l'extraction de texte, qui en récupère le contenu normalement."""
        if tab.col_count < 2 or tab.row_count < 2:
            return False
        try:
            lignes = tab.extract()
        except Exception:
            return False
        if not isinstance(lignes, list) or len(lignes) < 2:
            return False

        lignes_donnees = lignes[1:]                   # on ignore l'en-tête
        cellules_pleines = 0
        for ligne in lignes_donnees:
            if not isinstance(ligne, (list, tuple)):
                continue
            for cellule in ligne:
                if cellule and str(cellule).strip():
                    cellules_pleines += 1
        return cellules_pleines >= 2

    def _extraire_tableaux(self, page, numero: int,
                           elements: list[ElementExtrait]) -> list[fitz.Rect]:
        zones = []
        for tab in page.find_tables().tables:
            if not self._est_vrai_tableau(tab):
                continue                               # faux tableau : laissé au texte
            zones.append(fitz.Rect(tab.bbox))
            elements.append(ElementExtrait(
                type="tableau",
                contenu=tab.to_markdown(),
                page=numero,
                metadonnees={"nb_lignes": tab.row_count,
                             "nb_colonnes": tab.col_count},
            ))
        return zones

    # -- Texte (hors zones de tableaux, pour éviter les doublons) ---------------

    def _extraire_texte(self, page, numero: int, zones_tableaux: list[fitz.Rect],
                        elements: list[ElementExtrait]) -> None:
        blocs = []
        for b in page.get_text("blocks"):
            if b[6] != 0:                              # 0 = bloc de texte
                continue
            rect = fitz.Rect(b[:4])
            if any(rect.intersects(z) for z in zones_tableaux):
                continue                               # déjà capturé en tableau
            if b[4].strip():
                blocs.append(b[4].strip())
        if blocs:
            elements.append(ElementExtrait(
                type="texte", contenu="\n".join(blocs), page=numero,
            ))

    # -- Images (matricielles + secours vectoriel) -------------------------------

    def _extraire_images(self, doc, page, numero: int, prefixe: str,
                         elements: list[ElementExtrait]) -> None:
        retenues = 0
        for idx, info in enumerate(page.get_images(full=True)):
            try:
                data = doc.extract_image(info[0])      # info[0] = xref
            except Exception:
                logger.warning("Image PDF non exploitable sur la page %s ; ignorée.", numero)
                continue
            if not isinstance(data, dict) or not data.get("image"):
                continue

            largeur = int(data.get("width") or 0)
            hauteur = int(data.get("height") or 0)
            if largeur < LARGEUR_MIN_IMAGE or hauteur < HAUTEUR_MIN_IMAGE:
                continue                               # logo, icône, puce...

            ext = data.get("ext") or "png"
            chemin = self.dossier_images / f"{prefixe}_p{numero}_{idx}.{ext}"
            chemin.write_bytes(data["image"])
            elements.append(ElementExtrait(
                type="image", contenu=str(chemin), page=numero,
                metadonnees={"largeur": largeur, "hauteur": hauteur,
                             "texte_ocr": self._ocr(data["image"])},
            ))
            retenues += 1

        # Secours : graphiques dessinés en vectoriel (invisibles pour get_images).
        # Une page avec beaucoup de tracés MAIS aussi beaucoup de texte n'est
        # pas un graphique : c'est typiquement une page de tableau, dont les
        # lignes de grille comptent comme autant de "dessins". On ne rend la
        # page entière que si elle a peu de texte extractible en plus de ses
        # nombreux tracés — sans ce second critère, ce garde-fou se déclenche
        # à tort sur toute page tabulaire (constaté sur 57/155 pages de
        # MIS38.pdf avant correctif : extraction alors très lente).
        if retenues == 0 and len(page.get_drawings()) >= SEUIL_DESSINS_VECTORIELS:
            texte_page = len(page.get_text().strip())
            if texte_page <= SEUIL_TEXTE_PAGE_GRAPHIQUE:
                chemin = self.dossier_images / f"{prefixe}_p{numero}_rendu.png"
                page.get_pixmap(dpi=150).save(str(chemin))
                elements.append(ElementExtrait(
                    type="image", contenu=str(chemin), page=numero,
                    metadonnees={"rendu_page": True,
                                 "texte_ocr": self._ocr(chemin.read_bytes())},
                ))

    def _ocr(self, image_bytes: bytes) -> str:
        if not self.ocr_actif:
            return ""
        try:
            img = Image.open(io.BytesIO(image_bytes))
            return pytesseract.image_to_string(img, lang="fra+eng").strip()
        except Exception:                              # Tesseract absent / langue manquante
            logger.warning("OCR indisponible pour une image ; texte OCR vide.")
            return ""


# -- Point d'entrée CLI : python -m ingestion.extracteur data/brut/xxx.pdf -------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Extraction multimodale d'un PDF")
    parser.add_argument("pdf", help="Chemin du rapport PDF")
    parser.add_argument("--sortie", default="data/traites")
    parser.add_argument("--sans-ocr", action="store_true",
                         help="Désactive l'OCR (extraction plus rapide sur les gros corpus)")
    args = parser.parse_args()

    sortie = Path(args.sortie) / Path(args.pdf).stem
    elements = ExtracteurPDF(sortie, ocr_actif=not args.sans_ocr).extraire(args.pdf)

    (sortie / "elements.json").write_text(
        json.dumps([asdict(e) for e in elements], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n{len(elements)} éléments -> {sortie / 'elements.json'}")
    for t in ("texte", "tableau", "image"):
        print(f"  {t:8} : {sum(e.type == t for e in elements)}")