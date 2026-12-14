# 📈 Assistant RAG d'analyse financière : CAC 40

Assistant conversationnel qui répond aux questions sur les **résultats annuels 2025** de cinq groupes du CAC 40 (Airbus, BNP Paribas, Capgemini, Safran, TotalEnergies), à partir de leurs communiqués officiels. Chaque réponse **cite les pages** d'où viennent les chiffres.

![Démo de l'assistant](assets/demo.png)

## Fonctionnement

Le projet repose sur une architecture **RAG** (Retrieval-Augmented Generation) : au lieu de se fier aux connaissances du LLM, on lui fournit les passages pertinents des documents au moment de la question.

```
PRÉPARATION (une fois)
PDF ──► extraction du texte (PyMuPDF) ──► chunks ──► embeddings (Gemini) ──► ChromaDB

À CHAQUE QUESTION
Question ──► embedding ──► recherche des 5 passages les plus proches ──► prompt ──► Gemini ──► réponse + sources
```

**Choix techniques :**
- **Découpage page par page** (chunks de 1 000 caractères, chevauchement de 150) : chaque passage garde son numéro de page pour la citation.
- **Embeddings `gemini-embedding-2`** (768 dimensions), avec les formats de requête et de document recommandés par Google pour la recherche.
- **Prompt système strict** : réponse uniquement à partir des extraits, citation de chaque chiffre, « je ne trouve pas » plutôt qu'une hallucination.
- **Filtre par entreprise** grâce aux métadonnées stockées dans ChromaDB.
- **Robustesse** : gestion des quotas de l'API (erreur 429), nouvelle tentative et modèle de secours en cas de surcharge (erreur 503).

## Stack

Python · Gemini API (génération et embeddings) · ChromaDB · LangChain Text Splitters · PyMuPDF · Streamlit

## Installation

```bash
git clone https://github.com/Ousseyn01/<NOM-DU-DEPOT>.git
cd <NOM-DU-DEPOT>
python -m venv .venv
.venv\Scripts\activate        # Windows (macOS/Linux : source .venv/bin/activate)
pip install -r requirements.txt
```

Créez un fichier `.env` à partir de `.env.example` avec votre clé d'API Gemini (gratuite sur [Google AI Studio](https://aistudio.google.com/apikey)).

## Données

Les documents ne sont pas versionnés. Téléchargez les communiqués de résultats annuels 2025 et placez-les dans `data/` :

| Fichier | Document |
|---|---|
| `airbus_2025.pdf` | [Présentation des résultats FY 2025](https://www.airbus.com/sites/g/files/jlcbta136/files/2026-02/airbus_fy_2025_presentation.pdf) |
| `bnp_paribas_2025.pdf` | [Communiqué des résultats 2025](https://invest.bnpparibas/document/4t25-cp) |
| `capgemini_2025.pdf` | [Communiqué des résultats annuels 2025](https://www.capgemini.com/wp-content/uploads/2026/02/Capgemini_-_2026-02-13-_-2025_Annual_Results.pdf) |
| `safran_2025.pdf` | [Communiqué des résultats annuels 2025](https://echanges.dila.gouv.fr/OPENDATA/AMF/ECO/2026/02/FCECO080938_20260213.pdf) |
| `totalenergies_2025.pdf` | [Communiqué des résultats 2025](https://echanges.dila.gouv.fr/OPENDATA/AMF/BWR/2026/02/FCBWR166510_20260211.pdf) |

## Utilisation

```bash
python src/ingest.py                 # 1. Lecture des PDF et découpage en chunks
python src/index.py                  # 2. Embeddings et création de la base ChromaDB
streamlit run app/streamlit_app.py   # 3. Lancement de l'interface
```

Pour tester sans interface : `python src/rag.py`

## Structure du projet

```
├── app/
│   ├── streamlit_app.py   # Interface de chat
│   └── style.css          # Design de l'interface
├── src/
│   ├── ingest.py          # PDF -> chunks
│   ├── index.py           # chunks -> embeddings -> ChromaDB
│   └── rag.py             # question -> recherche -> réponse
├── .streamlit/config.toml # Thème de l'interface
├── assets/demo.png
├── requirements.txt
└── .env.example
```

## Limites et prochaines étapes

- **Tableaux financiers** : PyMuPDF lit les tableaux cellule par cellule, ce qui peut mélanger les colonnes. Prochaine amélioration : extraction en Markdown avec `pymupdf4llm`.
- **Évaluation** : mise en place d'un jeu de questions de référence et mesure de la qualité des réponses avec RAGAS.
- **Déploiement** : conteneurisation avec Docker et déploiement sur Google Cloud Run.

## Auteur

**Ousseynou Ndiaye** · Master 1 Mathématiques appliquées parcours Big Data, Université de Pau et des Pays de l'Adour