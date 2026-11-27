"""
Tests du module models.vlm : on ne fait AUCUN appel réseau réel (ni vers
Ollama, ni vers OpenRouter) — on vérifie le dispatch entre backends et la
gestion d'erreur (backend inconnu, clé OpenRouter absente), avec des
requêtes HTTP simulées.
"""
import importlib
import os

import pytest


def _reload_vlm(monkeypatch, **env):
    """Recharge models.vlm avec des variables d'environnement contrôlées,
    pour tester chaque backend indépendamment (les constantes du module
    sont lues une seule fois à l'import)."""
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    import models.vlm as vlm
    return importlib.reload(vlm)


def test_backend_inconnu_leve_une_erreur_explicite(monkeypatch):
    vlm = _reload_vlm(monkeypatch, VLM_BACKEND="autre_chose")
    with pytest.raises(vlm.ErreurModeleVLM, match="inconnu"):
        vlm.generer_reponse("Question ?", [])


def test_openrouter_sans_cle_leve_une_erreur_explicite(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    vlm = _reload_vlm(monkeypatch, VLM_BACKEND="openrouter")
    with pytest.raises(vlm.ErreurModeleVLM, match="OPENROUTER_API_KEY"):
        vlm.generer_reponse("Question ?", [])


def test_openrouter_appelle_le_bon_endpoint_avec_la_cle(monkeypatch):
    vlm = _reload_vlm(
        monkeypatch,
        VLM_BACKEND="openrouter",
        OPENROUTER_API_KEY="sk-or-test-factice",
        MODELE_OPENROUTER="z-ai/glm-5.3-flash",
    )

    appels = {}

    class FausseReponse:
        status_code = 200
        def raise_for_status(self):
            pass
        def json(self):
            return {"choices": [{"message": {"content": "Réponse factice."}}]}

    def faux_post(url, headers=None, json=None, timeout=None):
        appels["url"] = url
        appels["headers"] = headers
        appels["json"] = json
        return FausseReponse()

    monkeypatch.setattr(vlm.requests, "post", faux_post)

    resultat = vlm.generer_reponse("Quels districts sont touchés ?", [])

    assert resultat == "Réponse factice."
    assert appels["url"] == vlm.OPENROUTER_URL
    assert appels["headers"]["Authorization"] == "Bearer sk-or-test-factice"
    assert appels["json"]["model"] == "z-ai/glm-5.3-flash"


def test_ollama_reste_le_backend_par_defaut(monkeypatch):
    monkeypatch.delenv("VLM_BACKEND", raising=False)
    vlm = _reload_vlm(monkeypatch)
    assert vlm.VLM_BACKEND == "ollama"
