from rag.pipeline import ingerer_document
from rag.retrieval import rechercher
from vectordb.store import BaseVectorielle

DOSSIER_TEST = "vectordb/chroma_test"
PDF = "data/brut/SITREP-Dengue-Senegal-15.pdf"
QUESTION = "Quels districts ont le taux d'attaque le plus élevé ?"

base = BaseVectorielle(dossier=DOSSIER_TEST)
print("AVANT:", base.compter())
print("INGESTION:", ingerer_document(PDF, base))
print("APRES:", base.compter())

print("--- RECHERCHE ---")
for p in rechercher(base, QUESTION, k_texte=4, k_image=2):
    apercu = p.contenu if p.type == "image" else p.contenu[:120].replace("\n", " ")
    print(f"{p.type} | {p.document} | p{p.page} | dist {p.distance:.4f} | {apercu}")