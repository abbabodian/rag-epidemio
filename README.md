# Système RAG Multimodal pour l'analyse de rapports épidémiologiques

Application développée dans le cadre du mémoire de Licence Professionnelle
Data Science, Intelligence Artificielle et Big Data (Institut Supérieur
d'Informatique, Dakar) : *Conception d'un système RAG Multimodal pour
l'analyse de rapports épidémiologiques — Application à la veille sanitaire
et à la médecine tropicale.*

## État d'avancement

| Brique | Contenu | Statut |
|---|---|---|
| 1 | Extraction multimodale du PDF (texte, tableaux, images, page d'origine) | ✅ livrée |
| 2 | Chunking + embeddings (MiniLM texte, CLIP image) | ✅ livrée |
| 3 | Indexation ChromaDB | ✅ livrée |
| 4 | Retrieval par similarité (top-k) | ✅ livrée |
| 5 | Génération LLaVA/Ollama avec citation des sources | ✅ livrée |
| 6 | API FastAPI (`/ingest`, `/query`, `/sources/{id}`, `/health`) | ✅ livrée |
| 7 | Interface Streamlit | ✅ livrée |
| 8 | Dockerisation | ✅ livrée |

Toutes les briques du pipeline sont fonctionnelles de bout en bout. Les
briques 2 à 5 nécessitent une connexion internet au premier lancement
(téléchargement des modèles MiniLM/CLIP depuis Hugging Face, une seule
fois) et Ollama installé en local avec le modèle `llava` pour la brique 5.

## Corpus de test (`data/brut/`)

- `SITREP-Dengue-Senegal-15.pdf` — rapport de situation, épidémie de dengue,
  Sénégal 2018 (OMS / MSAS / Institut Pasteur de Dakar / CDC). Document de
  développement principal : carte choroplèthe, pyramide des âges,
  infographie chronologique, tableaux de taux d'attaque.
- `MIS38.pdf` — Enquête des Indicateurs du Paludisme au Sénégal (EIPS)
  2020-2021 (PNLP / ICF / USAID). Document volumineux, riche en tableaux :
  test de robustesse et de généralisation au paludisme (corpus cible).
- `Situation-FVR-Mpox-2025-11-04.pdf` — point de situation Mpox / Fièvre de
  la Vallée du Rift, Sénégal, 4 novembre 2025 (MSAS). Test de
  généralisation à d'autres maladies à potentiel épidémique.

## Prérequis système

- Python 3.11
- Tesseract OCR avec les packs de langue français et anglais :
  - Debian/Ubuntu : `sudo apt install tesseract-ocr tesseract-ocr-fra`
  - macOS : `brew install tesseract tesseract-lang`
  - Windows : installeur UB-Mannheim, puis ajouter Tesseract au PATH
- Vérifier : `tesseract --version` (noter la version pour la reproductibilité)

- Ollama, avec le modèle LLaVA installé (requis pour interroger le
  corpus — pas pour l'extraction ni l'indexation) :
  - Installer Ollama : https://ollama.com/download
  - `ollama pull llava`
  - `ollama serve` (ou lancement automatique selon l'OS)

## Installation

```bash
python3.11 -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Le premier appel aux modèles d'embeddings (MiniLM, CLIP) télécharge
automatiquement leurs poids depuis Hugging Face (~500 Mo au total) ;
les appels suivants réutilisent le cache local (`~/.cache/`).

## Utilisation

### 1. Extraction seule (débogage / inspection)

```bash
python -m ingestion.extracteur data/brut/SITREP-Dengue-Senegal-15.pdf
# --sans-ocr pour une extraction plus rapide sur un gros document
# (ex. MIS38.pdf, 155 pages) sans le texte OCR complémentaire des visuels

# Résultat : data/traites/<nom-du-rapport>/elements.json
#            data/traites/<nom-du-rapport>/images/*.png|jpeg
```

Chaque élément extrait porte : `type` (texte / tableau / image), `contenu`
(texte brut, tableau Markdown ou chemin de l'image), `page` d'origine et
des métadonnées (dimensions, texte OCR pour les visuels).

### 2. Interface complète (recommandé pour tester l'application)

```bash
python -m streamlit run interface\streamlit_app.py --server.fileWatcherType none
```

Ouvre `http://localhost:8501` : onglet **Indexer un rapport** pour charger
un PDF (ou utiliser directement ceux de `data/brut/`), onglet **Poser une
question** pour interroger le corpus indexé et voir la réponse avec ses
sources (texte, tableau ou image).

### 3. API REST seule

```bash
uvicorn app.main:app --reload
```

Documentation interactive générée automatiquement : `http://localhost:8000/docs`

```bash
# Indexer un rapport
curl -X POST http://localhost:8000/ingest -F "fichier=@data/brut/SITREP-Dengue-Senegal-15.pdf"

# Poser une question
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" \
     -d '{"question": "Quels districts ont le taux d'\''attaque le plus élevé ?"}'
```

### 4. Avec Docker (API + interface + Ollama, tout-en-un)

```bash
docker compose -f docker/docker-compose.yml up --build
# Au premier lancement uniquement :
docker compose -f docker/docker-compose.yml exec ollama ollama pull llava
```

Interface sur `http://localhost:8501`, API sur `http://localhost:8000`.

## Modèle vision-langage : local ou distant

Par défaut (`VLM_BACKEND=ollama` dans `.env`), l'application utilise LLaVA
en local via Ollama — c'est le choix justifié au chapitre 3.3 du mémoire
(coût nul, fonctionnement hors ligne, aucune donnée transmise à un tiers).

Un second backend optionnel est disponible pour le développement :
`VLM_BACKEND=openrouter` interroge un modèle multimodal distant via
[OpenRouter](https://openrouter.ai) (API compatible OpenAI, clé dans
`OPENROUTER_API_KEY`), par défaut `z-ai/glm-5.3-flash` — le modèle connu
un temps sous le nom de code *Ox Alpha* pendant sa phase de
prévisualisation "stealth" sur OpenRouter.

**Avant d'utiliser ce second backend sur de vraies données :** il envoie le
texte et les images du contexte récupéré à un service tiers, ce qui
contredit la justification de confidentialité du chapitre 3.3 et
l'exigence du chapitre 4.8 du mémoire. À réserver au développement, ou à
documenter explicitement comme un choix assumé si vous l'adoptez en
définitif.

## Tests

```bash
pytest tests/ -v
```

- `test_extraction.py` : extraction sur tous les PDF de `data/brut/`,
  détection des visuels sur le SITREP dengue, rejet d'un fichier déguisé.
- `test_chunking.py` : découpage du texte, unités atomiques pour
  tableaux/images.
- `test_vectordb.py` : indexation et recherche dans ChromaDB, avec des
  embeddings factices (pas d'accès réseau requis pour ces tests).

## Configuration

Copier `.env.example` vers `.env` (non commité) et ajuster si besoin.
Aucun secret n'est stocké dans le code.

## Structure du projet

```
projet-rag-epidemio/
├── app/          # code applicatif (API, services)        [brique 6]
├── data/
│   ├── brut/     # rapports PDF sources
│   └── traites/  # éléments extraits (JSON + images)
├── ingestion/    # extraction texte/images/tableaux       [brique 1]
├── rag/          # chunking, embeddings, retrieval        [briques 2-4]
├── models/       # configuration des modèles VLM/LLM      [brique 5]
├── vectordb/     # base vectorielle (ChromaDB)            [brique 3]
├── tests/        # tests unitaires
├── docker/       # Dockerfile, docker-compose.yml         [brique 8]
└── README.md
```

-----
## Questions de démonstration

> Astuce : mettre le nom de la maladie (**dengue**, **FVR**, **paludisme/EIPS**) dans la
> question pour orienter la recherche vers le bon rapport. Garder le curseur **Images = 0**
> pour les questions texte ; ne le monter qu'à 1 pour la question visuelle.

### SITREP Dengue – Sénégal (rapport n°15, 2018)
- **Quels sont les trois districts les plus touchés par l'épidémie de dengue ?**
  → Touba, Richard-Toll et Fatick (taux d'attaque de 23, 18 et 16 cas pour 100 000 habitants).
- **Combien de régions et de districts sont en épidémie de dengue ?**
  → 23 districts sur 76 (30 %) et 8 régions sur 14 (57 %).
- **Quels sérotypes de dengue circulent au Sénégal ?**
  → Dengue 1 (Fatick), Dengue 2 (Saint-Louis) et Dengue 3 (Diourbel).
- **Combien de décès l'épidémie de dengue a-t-elle causés ?**
  → 1 décès, soit une létalité de 0,3 % parmi les cas confirmés.
- **Quelles mesures de lutte contre le vecteur ont été prises contre la dengue ?**
  → Destruction des gîtes larvaires, pulvérisation, distribution de MILDA, larvicides.

### Fièvre de la Vallée du Rift & Mpox (Ministère de la Santé, nov. 2025)
- **Combien de cas de Fièvre de la Vallée du Rift ont été confirmés au Sénégal ?**
  → 391 cas confirmés, dont 29 décès et 317 guéris.
- **Quelle région est la plus touchée par la Fièvre de la Vallée du Rift ?**
  → La région de Saint-Louis, avec 302 cas.
- **Combien de cas de Mpox ont été enregistrés et où ?**
  → 7 cas confirmés et 2 cas probables, tous dans la région de Dakar, tous guéris.
- **Quand le premier cas de Mpox a-t-il été confirmé au Sénégal ?**
  → Le 22 août 2025.

### Enquête paludisme EIPS 2020-2021 (MIS38)
- **Quels sont les objectifs de l'enquête EIPS 2020-2021 sur le paludisme ?**
  → Évaluer l'accès aux moustiquaires (MII), estimer la prévalence du paludisme et de
    l'anémie chez les enfants de 6-59 mois, et mesurer la prévalence de la fièvre.
- **Combien de ménages ont été enquêtés dans l'EIPS 2020-2021 ?**
  → 5 175 ménages (207 districts de recensement).
- **Depuis quand les tests de diagnostic rapide (TDR) du paludisme sont-ils gratuits ?**
  → Depuis 2007, dans les structures publiques de santé.
- **En quelle année le Programme National de Lutte contre le Paludisme (PNLP) a-t-il été créé ?**
  → En 1995.

### Question visuelle (multimodale) — mettre Images = 1
- **Quelles sont les mesures de prévention contre la dengue ?**
  → Le système remonte l'infographie officielle « Ensemble, luttons contre la DENGUE »
    (détruire les gîtes à eau, couvrir les récipients, utiliser une moustiquaire).
    *C'est l'image retrouvée qui illustre le mieux la réponse.*
