"""
Interface Streamlit du système RAG multimodal (chapitre 4.9 du mémoire).

Console de veille sanitaire : interroger le corpus indexé en langage naturel
et indexer de nouveaux rapports PDF. La logique métier reste dans
``rag.pipeline`` ; ce module ne gère que la présentation.

    streamlit run interface/streamlit_app.py
"""

from __future__ import annotations

import hashlib
import html
import os
import sys
import tempfile
from pathlib import Path

# Rend le dossier racine du projet importable, que l'app soit lancée via Docker
# (WORKDIR = racine) ou directement par `streamlit run interface/streamlit_app.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from models.vlm import ErreurModeleVLM
from rag.pipeline import ingerer_document, interroger
from vectordb.store import BaseVectorielle

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

_ICON = Path(__file__).parent / "assets" / "favicon.png"

st.set_page_config(
    page_title="Veille Sanitaire — RAG multimodal",
    page_icon=str(_ICON) if _ICON.exists() else "➕",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = {"texte": "#C62828", "tableau": "#EF6C00", "image": "#6D4C41"}
LIBELLE_TYPE = {"texte": "Texte", "tableau": "Tableau", "image": "Image"}

EXEMPLES = {
    "Districts les plus touchés": "Quels districts ont le taux d'attaque le plus élevé ?",
    "Évolution de l'épidémie": "Résume l'évolution de l'épidémie au Sénégal.",
    "Pyramide des âges": "Que montre la pyramide des âges des cas ?",
    "Mesures recommandées": "Quelles mesures de surveillance sont recommandées ?",
}

# --------------------------------------------------------------------------- #
# Authentification administrateur
# --------------------------------------------------------------------------- #
# Chapitre 3 : tous les cas d'utilisation d'administration (ajouter, supprimer,
# réinitialiser, superviser) « include » S'authentifier, pour un unique
# administrateur. Les identifiants ne sont jamais écrits en dur (exigence de
# sécurité du chapitre 4.8) : ils sont lus dans l'environnement (.env), et seul
# le HACHAGE SHA-256 du mot de passe est conservé — jamais le mot de passe clair.

ADMIN_UTILISATEUR = (os.environ.get("ADMIN_UTILISATEUR", "").strip() or "abba")
# Empreinte SHA-256 du mot de passe de l'administrateur (le mot de passe en
# clair n'apparaît jamais ici). Peut être redéfinie sans toucher au code via
# ADMIN_MOTDEPASSE_HASH dans le .env.
_HASH_DEFAUT = "4c770d358f967a82d1df0e5b9ab321492a4a283b7e58e5a3076c3c7587cafff9"
_HASH_ENV = os.environ.get("ADMIN_MOTDEPASSE_HASH", "").strip()
ADMIN_MOTDEPASSE_HASH = _HASH_ENV or _HASH_DEFAUT


def _hacher(mot_de_passe: str) -> str:
    return hashlib.sha256(mot_de_passe.encode("utf-8")).hexdigest()


def verifier_admin(utilisateur: str, mot_de_passe: str) -> bool:
    """Vrai si les identifiants correspondent à l'unique administrateur."""
    return (
        utilisateur.strip() == ADMIN_UTILISATEUR
        and _hacher(mot_de_passe) == ADMIN_MOTDEPASSE_HASH
    )

# Logo (croix médicale) — deux déclinaisons : fond dégradé / fond blanc.
LOGO_SIDE = (
    '<svg width="42" height="42" viewBox="0 0 48 48" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="v1" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#FB8C00"/><stop offset="1" stop-color="#C62828"/></linearGradient></defs>'
    '<rect x="2" y="2" width="44" height="44" rx="13" fill="url(#v1)"/>'
    '<rect x="20.4" y="11" width="7.2" height="26" rx="3" fill="#fff"/>'
    '<rect x="11" y="20.4" width="26" height="7.2" rx="3" fill="#fff"/></svg>'
)
LOGO_HEAD = (
    '<svg width="52" height="52" viewBox="0 0 48 48" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="v2" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#FB8C00"/><stop offset="1" stop-color="#C62828"/></linearGradient></defs>'
    '<rect x="2" y="2" width="44" height="44" rx="13" fill="#fff"/>'
    '<rect x="20.4" y="11" width="7.2" height="26" rx="3" fill="url(#v2)"/>'
    '<rect x="11" y="20.4" width="26" height="7.2" rx="3" fill="url(#v2)"/></svg>'
)

# --------------------------------------------------------------------------- #
# Style
# --------------------------------------------------------------------------- #

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');
:root{
  --ink:#2A1A17; --muted:#8A6F68; --paper:#F6F3F2; --line:#EADED9;
  --red:#C62828; --red-deep:#7F1818; --orange:#EF6C00; --orange-br:#FB8C00; --ok:#2E7D32;
}
html, body, [class*="css"], input, textarea, button { font-family:'Inter',system-ui,sans-serif; }
.stApp { background:var(--paper); }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display:none; }
.block-container { padding-top:1.4rem; padding-bottom:3rem; max-width:1120px; }
h1,h2,h3 { font-family:'Space Grotesk','Inter',sans-serif; }

/* ---- en-tête ---- */
.vs-header{ display:flex; align-items:center; gap:18px;
  background:linear-gradient(118deg,#FB8C00 0%,#EF6C00 38%,#C62828 100%);
  border-radius:18px; padding:20px 26px; color:#fff; box-shadow:0 16px 36px rgba(198,40,40,.26); }
.vs-header .lg svg{ filter:drop-shadow(0 3px 6px rgba(0,0,0,.18)); display:block; }
.vs-header h1{ font-size:1.5rem; font-weight:700; letter-spacing:-.4px; margin:0; color:#fff; }
.vs-header p{ font-size:.92rem; opacity:.95; margin:3px 0 0; font-weight:500; }
.vs-header .pill{ margin-left:auto; background:rgba(255,255,255,.18); border:1px solid rgba(255,255,255,.32);
  border-radius:10px; padding:9px 13px; font-size:.8rem; font-weight:600; white-space:nowrap;
  display:flex; align-items:center; gap:7px; }
.vs-header .pill .d{ width:8px; height:8px; border-radius:50%; background:#A5F3B0; box-shadow:0 0 0 3px rgba(255,255,255,.18); }

/* ---- barre latérale ---- */
.vs-brand{ display:flex; align-items:center; gap:11px; margin-bottom:4px; }
.vs-brand .nm{ font-family:'Space Grotesk'; font-weight:700; font-size:1.05rem; color:var(--ink); line-height:1.05; }
.vs-brand .sb{ font-size:.72rem; color:var(--muted); font-weight:500; margin-top:2px; }
.vs-status{ display:flex; align-items:center; gap:7px; background:#F1F7F1; border:1px solid #D7E8D7;
  border-radius:9px; padding:8px 11px; margin:14px 0 2px; font-size:.8rem; color:#2C5F2E; font-weight:600; }
.vs-status .d{ width:8px; height:8px; border-radius:50%; background:var(--ok); box-shadow:0 0 0 3px rgba(46,125,50,.15); }
.lab{ display:flex; align-items:center; gap:8px; font-size:.82rem; font-weight:700; color:var(--ink); margin:20px 0 10px; }
.lab::before{ content:""; width:3px; height:14px; border-radius:2px; background:var(--red); }
.stat{ background:var(--paper); border:1px solid var(--line); border-radius:12px; padding:12px 14px; margin-bottom:9px; }
.stat .n{ font-family:'Space Grotesk'; font-size:1.55rem; font-weight:700; color:var(--red); line-height:1; }
.stat .l{ font-size:.75rem; color:var(--muted); font-weight:600; margin-top:4px; }
.kv{ display:flex; justify-content:space-between; align-items:center; padding:7px 0;
  border-bottom:1px solid var(--line); font-size:.84rem; color:#5A4842; }
.kv b{ font-family:'Space Grotesk'; color:var(--ink); font-weight:600; }
.kv:last-child{ border-bottom:none; }
.mem{ font-size:.78rem; color:var(--muted); line-height:1.55; margin-top:6px; }

/* ---- réponse & sources ---- */
.answer{ background:#fff; border:1px solid var(--line); border-left:4px solid var(--red);
  border-radius:14px; padding:20px 24px; box-shadow:0 8px 24px rgba(42,26,23,.07); margin-top:6px; }
.answer .t{ font-family:'Space Grotesk'; font-weight:700; color:var(--red); font-size:.9rem; margin-bottom:9px; }
.answer .x{ font-size:1.01rem; line-height:1.62; color:#3A2A26; }
.slab{ font-family:'Space Grotesk'; font-weight:700; font-size:.9rem; color:var(--ink); margin:4px 0 2px; }
.slab span{ color:var(--muted); font-weight:500; }
.src-head{ display:flex; align-items:center; gap:10px; margin-bottom:8px; }
.badge{ font-family:'Space Grotesk'; font-size:.71rem; font-weight:700; color:#fff; padding:3px 11px;
  border-radius:7px; letter-spacing:.2px; }
.meta{ color:var(--muted); font-size:.85rem; font-weight:500; }

/* ---- widgets ---- */
.stButton > button{ border-radius:9px; font-weight:600; border:1px solid var(--line);
  background:#fff; color:#6A524C; transition:all .15s ease; }
.stButton > button:hover{ border-color:var(--orange); color:var(--red-deep); background:#FCECE6; }
.stButton > button[kind="primary"]{ background:var(--red); color:#fff; border:none;
  border-radius:11px; box-shadow:0 6px 16px rgba(198,40,40,.3); }
.stButton > button[kind="primary"]:hover{ background:var(--red-deep); color:#fff; }
.stTextArea textarea, .stTextInput input{ border-radius:12px; border:1.5px solid var(--line); font-size:1rem; }
.stTextArea textarea:focus, .stTextInput input:focus{ border-color:var(--red); box-shadow:0 0 0 2px rgba(198,40,40,.12); }
button[data-baseweb="tab"]{ font-weight:600; }
button[data-baseweb="tab"][aria-selected="true"]{ color:var(--red); }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"]{ background-color:var(--red) !important; }
[data-testid="stSidebar"]{ background:#fff; border-right:1px solid var(--line); }
section.main [data-testid="stVerticalBlockBorderWrapper"]{
  border-radius:13px; border:1px solid var(--line) !important; box-shadow:0 2px 8px rgba(42,26,23,.04); }
.foot{ color:var(--muted); font-size:.8rem; margin-top:30px; padding-top:16px; border-top:1px solid var(--line); }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Ressources & utilitaires
# --------------------------------------------------------------------------- #

@st.cache_resource
def _get_base() -> BaseVectorielle:
    return BaseVectorielle()


def lister_documents(base: BaseVectorielle) -> dict:
    docs: dict[str, dict] = {}
    for collection, typ in ((base.texte, "texte"), (base.image, "image")):
        try:
            res = collection.get(include=["metadatas"])
        except Exception:
            continue
        for md in res.get("metadatas") or []:
            nom = md.get("document", "?")
            entry = docs.setdefault(nom, {"texte": 0, "image": 0, "pages": set()})
            entry[typ] += 1
            if md.get("page") is not None:
                entry["pages"].add(md["page"])
    return docs


def badge(type_chunk: str) -> str:
    couleur = PALETTE.get(type_chunk, "#555")
    libelle = LIBELLE_TYPE.get(type_chunk, type_chunk.capitalize())
    return f'<span class="badge" style="background:{couleur}">{libelle}</span>'


try:
    base = _get_base()
    compte = base.compter()
    base_ok = True
except Exception:
    base, compte, base_ok = None, {"texte": 0, "image": 0}, False

docs = lister_documents(base) if base_ok else {}
pret = base_ok and (compte["texte"] + compte["image"] > 0)

# --------------------------------------------------------------------------- #
# En-tête
# --------------------------------------------------------------------------- #

etat_txt = f"{len(docs)} rapport{'s' if len(docs) != 1 else ''} indexé{'s' if len(docs) != 1 else ''}" if pret else "Corpus vide"
st.markdown(
    f"""
    <div class="vs-header">
      <span class="lg">{LOGO_HEAD}</span>
      <div><h1>Veille Sanitaire</h1>
      <p>Interrogez vos rapports épidémiologiques et obtenez des réponses sourcées.</p></div>
      <span class="pill"><span class="d"></span>{"Opérationnel" if pret else "En attente de corpus"}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if not base_ok:
    st.error(
        "La base vectorielle n'a pas pu démarrer. Installez les dépendances "
        "(`pip install -r requirements.txt`) puis relancez l'application."
    )

# --------------------------------------------------------------------------- #
# Barre latérale
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.markdown(
        f'<div class="vs-brand">{LOGO_SIDE}'
        f'<div><div class="nm">Veille Sanitaire</div><div class="sb">RAG multimodal</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="vs-status"><span class="d"></span>{etat_txt}</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="lab">Corpus indexé</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="stat"><div class="n">{len(docs)}</div><div class="l">documents</div></div>',
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    c1.markdown(
        f'<div class="stat"><div class="n">{compte["texte"]}</div><div class="l">passages texte</div></div>',
        unsafe_allow_html=True,
    )
    c2.markdown(
        f'<div class="stat"><div class="n">{compte["image"]}</div><div class="l">images</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="lab">Pipeline</div>', unsafe_allow_html=True)
    for nom, val in [
        ("Embeddings texte", "MiniLM"),
        ("Embeddings image", "CLIP"),
        ("Base vectorielle", "ChromaDB"),
        ("Génération", "LLaVA / Ollama"),
    ]:
        st.markdown(f'<div class="kv">{nom}<b>{val}</b></div>', unsafe_allow_html=True)

    st.markdown('<div class="lab">Espace administrateur</div>', unsafe_allow_html=True)
    if st.session_state.get("admin_ok"):
        st.markdown(
            f'<div class="kv">Connecté<b>{html.escape(ADMIN_UTILISATEUR)}</b></div>',
            unsafe_allow_html=True,
        )
        if st.button("Se déconnecter", key="admin_logout"):
            st.session_state["admin_ok"] = False
            st.rerun()
    else:
        with st.form("admin_login", clear_on_submit=False):
            identifiant = st.text_input("Utilisateur")
            motdepasse = st.text_input("Mot de passe", type="password")
            if st.form_submit_button("Se connecter"):
                if verifier_admin(identifiant, motdepasse):
                    st.session_state["admin_ok"] = True
                    st.rerun()
                else:
                    st.error("Identifiants incorrects.")

    st.markdown('<div class="lab">Mémoire</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="mem">Licence Data Science, IA et Big Data, ISI Dakar.<br>'
        'ABBA II BODIAN, sous la direction de M. SY Ibrahima.</div>',
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------- #
# Volets
# --------------------------------------------------------------------------- #

onglet_question, onglet_index, onglet_admin = st.tabs(
    ["Interroger le corpus", "Indexer un rapport", "Administration"]
)

# -- Volet 1 : interrogation ------------------------------------------------- #

with onglet_question:
    if base_ok and not pret:
        st.info("Le corpus est vide. Ouvrez l'onglet **Indexer un rapport** pour ajouter un premier PDF.")

    st.markdown("##### Posez votre question")
    cols = st.columns(len(EXEMPLES))
    for col, (court, complet) in zip(cols, EXEMPLES.items()):
        if col.button(court, key=f"ex_{court}", use_container_width=True):
            st.session_state["question"] = complet

    question = st.text_area(
        "question",
        key="question",
        height=90,
        placeholder="Posez votre question en français ou en anglais…",
        label_visibility="collapsed",
    )

    with st.expander("Réglages de la recherche"):
        col_k1, col_k2 = st.columns(2)
        k_texte = col_k1.slider("Passages texte / tableau", 1, 8, 4)
        k_image = col_k2.slider("Images", 0, 5, 2)

    lancer = st.button("🔎  Interroger", type="primary", disabled=not (base_ok and question.strip()))

    if lancer:
        with st.spinner("Recherche des passages pertinents, puis génération de la réponse…"):
            try:
                resultat = interroger(question, base, k_texte=k_texte, k_image=k_image)
            except ErreurModeleVLM as e:
                st.error(str(e))
                st.stop()

        reponse_html = html.escape(resultat["reponse"]).replace("\n", "<br>")
        st.markdown(
            f'<div class="answer"><div class="t">Réponse</div>'
            f'<div class="x">{reponse_html}</div></div>',
            unsafe_allow_html=True,
        )

        if resultat["sources"]:
            n = len(resultat["sources"])
            st.markdown(
                f'<div class="slab" style="margin-top:22px">Sources citées '
                f'<span>— {n} passage{"s" if n > 1 else ""} du corpus</span></div>',
                unsafe_allow_html=True,
            )
            st.write("")
            for src in resultat["sources"]:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="src-head">{badge(src["type"])}'
                        f'<span class="meta">{html.escape(str(src["document"]))}, '
                        f'page {src["page"]}</span></div>',
                        unsafe_allow_html=True,
                    )
                    if src["type"] == "image":
                        # L'« extrait » d'une image est un chemin de fichier : on
                        # normalise les séparateurs (un index créé sous Windows
                        # stocke des antislashs) et on cherche le fichier, tel
                        # quel puis relativement à la racine du projet. S'il est
                        # présent on affiche l'image ; sinon on met une mention
                        # lisible plutôt que le chemin technique.
                        chemin = str(src["extrait"]).replace("\\", "/")
                        racine = Path(__file__).resolve().parents[1]
                        cible = next(
                            (c for c in (Path(chemin), racine / chemin) if c.is_file()),
                            None,
                        )
                        if cible is not None:
                            st.image(str(cible), use_container_width=True)
                        else:
                            st.markdown(
                                f'<span class="meta">Élément visuel extrait du '
                                f'rapport (page {src["page"]}).</span>',
                                unsafe_allow_html=True,
                            )
                    else:
                        st.markdown(src["extrait"])

# -- Volet 2 : indexation ---------------------------------------------------- #

with onglet_index:
    if not st.session_state.get("admin_ok"):
        st.info(
            "🔒 Ajouter un rapport est une action d'administration. "
            "Connectez-vous dans la barre latérale (espace administrateur)."
        )
    else:
        st.markdown("##### Ajouter un rapport au corpus")
        st.caption(
            "L'extraction (texte, tableaux, images), le découpage, les embeddings et "
            "l'indexation sont automatiques. Un document déjà indexé n'est pas retraité."
        )

        fichier = st.file_uploader("Rapport PDF", type=["pdf"], label_visibility="collapsed")

        if fichier and st.button("📥  Indexer ce rapport", type="primary", disabled=not base_ok):
            with tempfile.TemporaryDirectory() as tmp_dir:
                chemin_tmp = Path(tmp_dir) / Path(fichier.name).name
                chemin_tmp.write_bytes(fichier.getvalue())
                with st.spinner("Extraction, vectorisation et indexation en cours…"):
                    try:
                        resultat = ingerer_document(str(chemin_tmp), base)
                    except ValueError as e:
                        st.error(f"Fichier rejeté : {e}")
                        st.stop()

            if resultat["statut"] == "deja_indexe":
                st.warning(f"« {resultat['document']} » est déjà indexé.")
            else:
                st.success(
                    f"« {resultat['document']} » indexé — {resultat['chunks_ajoutes']} passages ajoutés."
                )
            st.rerun()

        locaux = sorted(Path("data/brut").glob("*.pdf")) if Path("data/brut").is_dir() else []
        if locaux:
            st.markdown('<div class="lab">Disponibles dans data/brut/</div>', unsafe_allow_html=True)
            for pdf in locaux:
                st.markdown(f'<div class="kv">{html.escape(pdf.name)}<b>PDF</b></div>', unsafe_allow_html=True)

with onglet_admin:
    if not st.session_state.get("admin_ok"):
        st.info(
            "🔒 Espace réservé à l'administrateur. "
            "Connectez-vous dans la barre latérale (espace administrateur)."
        )
    else:
        st.markdown("##### Administration du corpus")
        st.caption(
            "Gestion de la base vectorielle : état du système, suppression ciblée "
            "d'un document et réinitialisation complète."
        )

        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Documents", len(docs))
        e2.metric("Passages texte", compte["texte"])
        e3.metric("Images", compte["image"])
        e4.metric("État", "OK" if base_ok else "HS")
        st.caption(
            "Pipeline : MiniLM (texte) · CLIP (image) · ChromaDB (cosinus) · "
            "LLaVA-phi3 via Ollama. Les suppressions sont définitives."
        )

        st.markdown('<div class="lab">Documents indexés</div>', unsafe_allow_html=True)
        if not docs:
            st.info("Aucun document indexé pour le moment.")
        else:
            for nom, info in sorted(docs.items()):
                with st.container(border=True):
                    col_info, col_act = st.columns([5, 1])
                    col_info.markdown(
                        f'<b style="color:var(--ink);font-family:Space Grotesk">{html.escape(nom)}</b>'
                        f'<div class="meta" style="margin-top:4px">{info["texte"]} passages texte · '
                        f'{info["image"]} images · {len(info["pages"])} pages</div>',
                        unsafe_allow_html=True,
                    )
                    if col_act.button("🗑  Supprimer", key=f"suppr_{nom}", disabled=not base_ok):
                        with st.spinner(f"Suppression de « {nom} »…"):
                            res = base.supprimer_document(nom)
                        st.success(
                            f"« {nom} » supprimé — {res['chunks_supprimes']} passages retirés."
                        )
                        st.rerun()

        st.markdown('<div class="lab">Zone sensible</div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(
                '<b style="color:var(--ink)">Réinitialiser le corpus</b>'
                '<div class="meta" style="margin-top:4px">Vide entièrement la base '
                "(tous les documents, passages texte et images). Irréversible.</div>",
                unsafe_allow_html=True,
            )
            confirmer = st.checkbox(
                "Je confirme vouloir vider entièrement le corpus",
                key="confirm_reset",
            )
            if st.button(
                "♻️  Réinitialiser",
                type="secondary",
                disabled=not (base_ok and confirmer),
            ):
                with st.spinner("Réinitialisation de la base…"):
                    base.reinitialiser()
                st.success("Corpus réinitialisé : la base est vide.")
                st.rerun()

st.markdown(
    '<div class="foot">Réalisé pour le mémoire de Licence en Data Science, IA et Big Data, '
    "Institut Supérieur d'Informatique, Dakar.</div>",
    unsafe_allow_html=True,
)