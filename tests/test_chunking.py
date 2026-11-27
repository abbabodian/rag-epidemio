from ingestion.extracteur import ElementExtrait
from rag.chunking import chunker_elements, _decouper_texte


def test_texte_court_reste_un_seul_chunk():
    segments = _decouper_texte("Un texte court.")
    assert segments == ["Un texte court."]


def test_texte_long_est_decoupe_avec_chevauchement():
    texte = ("Ceci est une phrase de test. " * 100).strip()
    segments = _decouper_texte(texte, taille=200, chevauchement=30)
    assert len(segments) > 1
    assert all(len(s) <= 220 for s in segments)  # marge pour la coupe sur phrase


def test_tableau_et_image_restent_des_unites_atomiques():
    elements = [
        ElementExtrait(type="tableau", contenu="| a | b |\n|---|---|\n|1|2|", page=3),
        ElementExtrait(type="image", contenu="data/traites/x/images/p3_0.png", page=3),
    ]
    chunks = chunker_elements(elements, document="rapport_test")
    assert len(chunks) == 2
    assert {c.type for c in chunks} == {"tableau", "image"}
    assert all(c.document == "rapport_test" for c in chunks)


def test_texte_long_produit_plusieurs_chunks_relies_au_document():
    long_texte = "Phrase. " * 300
    elements = [ElementExtrait(type="texte", contenu=long_texte, page=1)]
    chunks = chunker_elements(elements, document="rapport_test")
    assert len(chunks) > 1
    assert all(c.type == "texte" and c.document == "rapport_test" for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)  # tous les ids sont uniques
