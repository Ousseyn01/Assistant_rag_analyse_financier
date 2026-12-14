"""Étape 5 : interface de chat Streamlit pour l'assistant RAG.

Lancement (depuis la racine du projet) :
    streamlit run app/streamlit_app.py
"""
import html
import re
import sys
import unicodedata
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR.parent / "src"))  # pour importer les modules de src/

from rag import answer, collection  # noqa: E402

# Nom affiché, secteur et couleur de chaque entreprise (clé = nom tiré du fichier PDF)
COMPANIES = {
    "airbus":        {"name": "Airbus",        "sector": "Aéronautique",       "color": "#3B5B92"},
    "bnp_paribas":   {"name": "BNP Paribas",   "sector": "Banque",             "color": "#2E7D5B"},
    "capgemini":     {"name": "Capgemini",     "sector": "Services numériques", "color": "#2A7FA3"},
    "safran":        {"name": "Safran",        "sector": "Aéronautique",       "color": "#6E5494"},
    "totalenergies": {"name": "TotalEnergies", "sector": "Énergie",            "color": "#B5652B"},
}
DEFAULT_COLOR = "#5B6577"

EXAMPLE_QUESTIONS = [
    "Quel est le chiffre d'affaires de Safran en 2025 ?",
    "Entre Capgemini et Airbus, laquelle a eu la plus forte croissance en 2025 ?",
    "Quel dividende TotalEnergies propose-t-il au titre de 2025 ?",
]

st.set_page_config(page_title="Assistant d'analyse CAC 40", page_icon="📈", layout="centered")
st.markdown(f"<style>{(APP_DIR / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# ---------- Outils d'affichage ----------
def info(company: str) -> dict:
    return COMPANIES.get(company, {"name": company.replace("_", " ").title(), "sector": "", "color": DEFAULT_COLOR})


def normalize(text: str) -> str:
    """'BNP Paribas' -> 'bnpparibas' pour retrouver l'entreprise citée par le LLM."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", text.lower())


KEY_BY_NAME = {normalize(k): k for k in COMPANIES} | {normalize(v["name"]): k for k, v in COMPANIES.items()}
CITATION = re.compile(r"\[([^\[\]]+?),\s*p\.?\s*(\d+)\]")


def format_citations(text: str) -> str:
    """Transforme les citations [Safran, p. 10] en pastilles colorées."""
    def chip(match):
        key = KEY_BY_NAME.get(normalize(match.group(1)), "")
        name = info(key)["name"] if key else match.group(1).strip()
        color = info(key)["color"] if key else DEFAULT_COLOR
        return f'<span class="cite" style="--c:{color}">{html.escape(name)}<span class="p">p. {match.group(2)}</span></span>'
    return CITATION.sub(chip, text)


def show_sources(sources: list[dict]):
    """Affiche les passages utilisés comme pièces justificatives."""
    with st.expander(f"Voir les {len(sources)} extraits utilisés"):
        blocks = []
        for s in sources:
            c = info(s["company"])
            blocks.append(
                f'<div class="source" style="--c:{c["color"]}">'
                f'<div class="source-head"><span class="company">{c["name"]}</span>'
                f'<span class="page">page {s["page"]}</span>'
                f'<span class="score">pertinence {s["similarity"]:.0%}</span></div>'
                f'<div class="source-text">{html.escape(s["text"].strip())}</div></div>'
            )
        st.markdown("".join(blocks), unsafe_allow_html=True)


def show_message(i: int, message: dict):
    if message["role"] == "user":
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(f'<div class="question">{html.escape(message["content"])}</div>', unsafe_allow_html=True)
    else:
        with st.chat_message("assistant", avatar=":material/query_stats:"):
            with st.container(key=f"answer_{i}"):
                st.markdown(format_citations(message["content"]), unsafe_allow_html=True)
            if message.get("sources"):
                show_sources(message["sources"])


@st.cache_data
def list_companies() -> list[str]:
    """Entreprises présentes dans la base vectorielle."""
    return sorted({m["company"] for m in collection.get(include=["metadatas"])["metadatas"]})


# ---------- Barre latérale ----------
companies = list_companies()
with st.sidebar:
    st.markdown('<div class="brand">Analyste CAC 40</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="brand-sub">Un assistant qui répond à partir des communiqués de résultats '
        "annuels 2025 et cite chaque page utilisée.</div>",
        unsafe_allow_html=True,
    )
    choice = st.selectbox(
        "Périmètre de recherche",
        ["all"] + companies,
        format_func=lambda c: "Toutes les entreprises" if c == "all" else info(c)["name"],
    )
    company_filter = None if choice == "all" else choice

    st.markdown('<div class="side-title">Documents analysés</div>', unsafe_allow_html=True)
    st.markdown(
        "".join(
            f'<div class="doc-row"><span class="swatch" style="background:{info(c)["color"]}"></span>'
            f'{info(c)["name"]}<span class="sector">{info(c)["sector"]}</span></div>'
            for c in companies
        ),
        unsafe_allow_html=True,
    )
    st.divider()
    if st.button("Nouvelle conversation", icon=":material/refresh:"):
        st.session_state.messages = []
        st.rerun()

# ---------- En-tête ----------
st.markdown(
    '<div class="app-header"><h1>Assistant d\'analyse des résultats 2025</h1>'
    "<p>Interrogez les communiqués de résultats de cinq groupes du CAC 40. "
    "Chaque réponse indique les pages d'où viennent les chiffres.</p></div>",
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for i, message in enumerate(st.session_state.messages):
    show_message(i, message)

# ---------- Questions d'exemple (conversation vide) ----------
clicked_example = None
if not st.session_state.messages:
    st.markdown('<div class="examples-title">Pour commencer, essayez une de ces questions :</div>', unsafe_allow_html=True)
    for q in EXAMPLE_QUESTIONS:
        if st.button(q, width="stretch"):
            clicked_example = q

# ---------- Nouvelle question ----------
question = st.chat_input("Posez une question sur les résultats 2025…") or clicked_example

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    show_message(len(st.session_state.messages) - 1, st.session_state.messages[-1])

    with st.chat_message("assistant", avatar=":material/query_stats:"):
        with st.spinner("Recherche dans les communiqués…"):
            try:
                result = answer(question, company=company_filter)
                content, sources = result["answer"], result["sources"]
            except Exception as error:
                content, sources = f"La réponse n'a pas pu être générée : {error}", []

    st.session_state.messages.append({"role": "assistant", "content": content, "sources": sources})
    st.rerun()

st.markdown(
    '<div class="disclaimer">Réponses générées par IA à partir de documents publics. '
    "Vérifiez les chiffres dans les extraits avant de les réutiliser.</div>",
    unsafe_allow_html=True,
)
