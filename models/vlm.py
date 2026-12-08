"""
Client du modèle vision-langage.

Deux backends disponibles, sélectionnés par la variable d'environnement
VLM_BACKEND :

  - "ollama" (défaut) : LLaVA en local via Ollama — c'est le choix justifié
    au chapitre 3.3 du mémoire (aucun coût par requête, fonctionnement hors
    ligne, aucune donnée de santé transmise à un service tiers).

  - "openrouter" : appelle un modèle multimodal distant via l'API
    OpenRouter (compatible OpenAI), par défaut "z-ai/glm-5.3-flash" — le
    modèle connu un temps sous le nom de code "Ox Alpha" pendant sa phase
    de prévisualisation "stealth" sur OpenRouter, avant que son identité
    réelle (GLM-5.3-Flash de Z.AI) ne soit révélée. Utile en développement
    pour un contexte très large (1M tokens) sans dépendre d'Ollama en
    local, mais À UTILISER EN CONNAISSANCE DE CAUSE : cela envoie le texte
    ET les images du contexte récupéré à un service tiers, ce qui contredit
    la justification de confidentialité du chapitre 3.3 et l'exigence du
    chapitre 4.8 (aucune donnée de santé transmise à un tiers). Si ce
    backend est adopté comme solution définitive plutôt que comme option
    de développement, ces deux sections du mémoire doivent être mises à
    jour en conséquence, avec les limites que cela implique explicitées
    au chapitre 5.5.

Dans les deux cas, la clé d'API (le cas échéant) est lue depuis une
variable d'environnement — jamais écrite en dur dans le code (cf. exigences
de sécurité du chapitre 4.8 et .env.example).

Assemble le contexte multimodal récupéré (rag/retrieval.py) en un prompt,
envoie les images au modèle, et retourne la réponse générée.

Les sources ne sont PAS laissées à la charge du modèle : elles sont
toujours reconstituées programmatiquement à partir des passages
récupérés (cf. rag/pipeline.py). Un LLM peut se tromper en citant ses
sources en texte libre ; reconstruire la liste nous-mêmes est plus fiable
et répond directement à l'exigence de traçabilité du mémoire (chapitre 1).
"""

from __future__ import annotations

import base64
import os
from pathlib import Path

import requests

from rag.retrieval import Passage

# Racine du projet : sert à résoudre les chemins d'images relatifs, quelle que
# soit la machine (poste de développement ou conteneur Docker /app).
RACINE = Path(__file__).resolve().parents[1]

VLM_BACKEND = os.environ.get("VLM_BACKEND", "ollama").strip().lower()

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
# Modèle léger par défaut (3,8 Md de paramètres) : il reste multimodal mais se
# charge et répond bien plus vite que LLaVA 7B sur un CPU sans carte graphique.
# Se change sans toucher au code via la variable d'environnement MODELE_VLM
# (p. ex. MODELE_VLM=moondream pour une machine encore plus modeste, ou
# MODELE_VLM=llava pour le modèle 7B d'origine si la machine le permet).
MODELE_VLM = os.environ.get("MODELE_VLM", "llava-phi3")

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
# Nom stable du modèle révélé derrière "Ox Alpha". L'alias de prévisualisation
# "stealth/ox-alpha" reste utilisable tant qu'OpenRouter le propose, mais
# n'est pas garanti dans la durée : préférer le nom stable ci-dessous.
MODELE_OPENROUTER = os.environ.get("MODELE_OPENROUTER", "z-ai/glm-5.3-flash")

# Délai d'attente de la génération. Généreux par défaut car le tout premier
# appel doit charger le modèle en mémoire (lent sur CPU). Ajustable par la
# variable d'environnement DELAI_MAX_S.
DELAI_MAX_S = int(os.environ.get("DELAI_MAX_S", "600"))

PROMPT_SYSTEME = (
    "Tu es un assistant de veille sanitaire. Réponds à la question "
    "UNIQUEMENT à partir du contexte fourni ci-dessous (extraits de "
    "rapports épidémiologiques et images jointes : cartes, graphiques, "
    "tableaux). Si le contexte ne permet pas de répondre, dis-le "
    "explicitement plutôt que d'inventer une réponse. Réponds dans la "
    "langue de la question."
)


class ErreurModeleVLM(RuntimeError):
    """Levée si le backend configuré est injoignable ou mal configuré."""


def _resoudre_image(chemin: str) -> str | None:
    """Résout le chemin d'une image récupérée.

    Un index construit sous Windows stocke des chemins avec des antislashs
    (``data\\traites\\...``) qui n'existent pas sous Linux : on convertit donc
    les séparateurs, puis on cherche le fichier tel quel et, à défaut,
    relativement à la racine du projet (utile dans le conteneur Docker, où le
    projet est monté sous /app). Renvoie ``None`` si l'image reste introuvable,
    afin qu'une image manquante n'interrompe pas toute la réponse.
    """
    normalise = chemin.replace("\\", "/")
    for candidat in (Path(normalise), RACINE / normalise):
        if candidat.is_file():
            return str(candidat)
    return None


def _images_base64(passages: list[Passage]) -> list[str]:
    """Encode en base64 les images du contexte, en ignorant (avec un simple
    avertissement) celles qui sont introuvables sur cette machine."""
    images: list[str] = []
    for p in passages:
        if p.type != "image":
            continue
        chemin = _resoudre_image(p.contenu)
        if chemin is None:
            print(f"[VLM] image introuvable, ignorée : {p.contenu}")
            continue
        with open(chemin, "rb") as f:
            images.append(base64.b64encode(f.read()).decode("utf-8"))
    return images


def _construire_prompt(question: str, passages: list[Passage]) -> str:
    contexte = "\n\n".join(
        f"[Source {i + 1} — {p.document}, p.{p.page}, {p.type}]\n{p.contenu}"
        for i, p in enumerate(passages)
        if p.type != "image"
    )
    if not contexte:
        contexte = "(aucun passage textuel pertinent ; voir les images jointes)"
    return f"Contexte :\n{contexte}\n\nQuestion : {question}\nRéponse :"


def generer_reponse(question: str, passages: list[Passage]) -> str:
    """Génère la réponse via le backend configuré (VLM_BACKEND)."""
    if VLM_BACKEND == "openrouter":
        return _generer_openrouter(question, passages)
    if VLM_BACKEND == "ollama":
        return _generer_ollama(question, passages)
    raise ErreurModeleVLM(
        f"VLM_BACKEND='{VLM_BACKEND}' inconnu (valeurs acceptées : "
        "'ollama', 'openrouter')."
    )


def _detail_erreur_ollama(reponse: requests.Response) -> str:
    """Extrait le message d'erreur renvoyé par Ollama (corps JSON {"error": ...}
    ou, à défaut, texte brut), pour ne pas masquer la cause derrière un simple
    code HTTP 500."""
    try:
        detail = reponse.json().get("error") or reponse.text
    except ValueError:
        detail = reponse.text
    return (detail or "").strip()


def _generer_ollama(question: str, passages: list[Passage]) -> str:
    """LLaVA via l'API Ollama, en local (backend par défaut, cf. ch. 3.3)."""
    prompt = f"{PROMPT_SYSTEME}\n\n{_construire_prompt(question, passages)}"
    images_b64 = _images_base64(passages)

    try:
        reponse = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": MODELE_VLM,
                "prompt": prompt,
                "images": images_b64,
                "stream": False,
            },
            timeout=DELAI_MAX_S,
        )
        reponse.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise ErreurModeleVLM(
            f"Impossible de joindre Ollama sur {OLLAMA_HOST}. "
            "Vérifiez qu'il tourne (`ollama serve`) et que le modèle est "
            f"installé (`ollama pull {MODELE_VLM}`)."
        ) from e
    except requests.exceptions.Timeout as e:
        raise ErreurModeleVLM(
            f"Le modèle vision-langage n'a pas répondu en moins de {DELAI_MAX_S}s."
        ) from e
    except requests.exceptions.HTTPError as e:
        detail = _detail_erreur_ollama(reponse)
        indice = ""
        if "memory" in detail.lower() or "requires more system" in detail.lower():
            indice = (
                " — La machine manque de mémoire pour charger ce modèle. "
                "Essayez un modèle plus léger (variable MODELE_VLM=moondream, "
                "après `ollama pull moondream`) ou augmentez la RAM allouée à "
                "Docker (Settings → Resources)."
            )
        elif "not found" in detail.lower():
            indice = (
                f" — Le modèle '{MODELE_VLM}' n'est pas installé sur cet Ollama. "
                f"Installez-le : `ollama pull {MODELE_VLM}`."
            )
        raise ErreurModeleVLM(
            f"Ollama a refusé la requête pour le modèle '{MODELE_VLM}' "
            f"(code HTTP {reponse.status_code}) : {detail}{indice}"
        ) from e

    return reponse.json()["response"].strip()


def _generer_openrouter(question: str, passages: list[Passage]) -> str:
    """Modèle multimodal distant via OpenRouter (API compatible OpenAI).

    Backend optionnel — voir l'avertissement de confidentialité en tête de
    ce fichier avant de l'utiliser sur des données réelles.
    """
    if not OPENROUTER_API_KEY:
        raise ErreurModeleVLM(
            "VLM_BACKEND='openrouter' mais OPENROUTER_API_KEY est absente. "
            "Définissez-la dans votre .env (jamais en dur dans le code) : "
            "OPENROUTER_API_KEY=sk-or-..."
        )

    contenu = [{"type": "text", "text": _construire_prompt(question, passages)}]
    for p in passages:
        if p.type != "image":
            continue
        chemin = _resoudre_image(p.contenu)
        if chemin is None:
            print(f"[VLM] image introuvable, ignorée : {p.contenu}")
            continue
        with open(chemin, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        contenu.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"},
        })

    try:
        reponse = requests.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": MODELE_OPENROUTER,
                "messages": [
                    {"role": "system", "content": PROMPT_SYSTEME},
                    {"role": "user", "content": contenu},
                ],
            },
            timeout=DELAI_MAX_S,
        )
        reponse.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise ErreurModeleVLM("Impossible de joindre l'API OpenRouter.") from e
    except requests.exceptions.Timeout as e:
        raise ErreurModeleVLM(
            f"Le modèle distant n'a pas répondu en moins de {DELAI_MAX_S}s."
        ) from e
    except requests.exceptions.HTTPError as e:
        raise ErreurModeleVLM(
            f"Erreur OpenRouter ({reponse.status_code}) : vérifiez la clé "
            "d'API et le nom du modèle."
        ) from e

    return reponse.json()["choices"][0]["message"]["content"].strip()