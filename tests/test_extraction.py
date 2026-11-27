from pathlib import Path

import pytest

from ingestion.extracteur import ExtracteurPDF

PDFS = sorted(Path("data/brut").glob("*.pdf"))


@pytest.mark.parametrize("pdf", PDFS, ids=lambda p: p.name)
def test_extraction_multimodale(tmp_path, pdf):
    """Chaque rapport du corpus doit produire des éléments typés et paginés."""
    elements = ExtracteurPDF(tmp_path).extraire(pdf)
    assert elements, "aucun élément extrait"
    types = {e.type for e in elements}
    assert "texte" in types
    assert all(e.page >= 1 for e in elements)
    assert all(e.contenu for e in elements)


@pytest.mark.skipif(
    not Path("data/brut/SITREP-Dengue-Senegal-15.pdf").exists(),
    reason="PDF de test absent",
)
def test_sitrep_dengue_contient_des_visuels(tmp_path):
    """Le SITREP dengue contient carte, pyramide des âges, infographie :
    l'extraction doit produire des éléments de type image."""
    elements = ExtracteurPDF(tmp_path).extraire(
        Path("data/brut/SITREP-Dengue-Senegal-15.pdf")
    )
    assert any(e.type == "image" for e in elements)


def test_rejet_fichier_deguise(tmp_path):
    faux = tmp_path / "rapport.pdf"    # bonne extension, mauvais contenu
    faux.write_bytes(b"pas un pdf")
    with pytest.raises(ValueError):
        ExtracteurPDF(tmp_path).extraire(faux)
