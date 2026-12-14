import chromadb
from google.genai import errors, types
import time
# On réutilise ce qu'on a déjà écrit à l'étape 3
from index import CHROMA_DIR, COLLECTION_NAME, client, embed_texts, format_query

# ---------- Paramètres ----------
GENERATION_MODEL = "gemini-3.8-flash"  # modèle qui rédige la réponse
FALLBACK_MODEL = "gemini-3.5-flash-lite"
N_RESULTS = 5                          # nombre de passages donnés au LLM

SYSTEM_INSTRUCTION = """Tu es un assistant d'analyse financière.
Tu réponds aux questions sur les résultats annuels 2025 d'entreprises du CAC 40.

Règles :
1. Réponds UNIQUEMENT à partir des extraits fournis. N'utilise jamais tes connaissances personnelles.
2. Si les extraits ne contiennent pas la réponse, dis-le clairement : "Je ne trouve pas cette information dans les documents."
3. Cite la source de chaque chiffre au format [Entreprise, p. X].
4. Fais attention aux unités (M€, Md€, %, $) et à l'année de chaque chiffre.
5. Les tableaux peuvent être mal mis en forme : si tu n'es pas sûr de la ligne ou de la colonne d'un chiffre, ne l'utilise pas.
6. Réponds dans la langue de la question, de façon claire et concise."""

# Ouverture de la base créée à l'étape 3 (sans la recalculer)
db = chromadb.PersistentClient(path=CHROMA_DIR)
collection = db.get_collection(COLLECTION_NAME)

def retrieve(question: str, company: str | None = None) -> list[dict]:
    """Retrouve les passages les plus proches de la question."""
    query_embedding = embed_texts([format_query(question)])[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=N_RESULTS,
        where={"company": company} if company else None,  # filtre optionnel par entreprise
    )
    return [
        {"text": doc, "company": meta["company"], "page": meta["page"], "similarity": 1 - dist}
        for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0])
    ]


def build_prompt(question: str, passages: list[dict]) -> str:
    """Assemble les extraits et la question en un seul message pour le LLM."""
    extracts = "\n\n".join(
        f"[Extrait {i} - {p['company']}, p. {p['page']}]\n{p['text']}"
        for i, p in enumerate(passages, start=1)
    )
    return f"Extraits des rapports :\n\n{extracts}\n\nQuestion : {question}"


def generate(prompt: str) -> str:
    """Appelle Gemini, réessaie si le modèle est surchargé, puis passe au modèle de secours."""
    for model in (GENERATION_MODEL, FALLBACK_MODEL):
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION),
                )
                return response.text
            except errors.APIError as error:
                if error.code in (429, 503):  # quota dépassé ou modèle surchargé
                    print(f"  ({model} indisponible, nouvel essai...)")
                    time.sleep(5)
                else:
                    raise
    raise RuntimeError("Les modèles Gemini sont indisponibles pour le moment. Réessaie dans quelques minutes.")


def answer(question: str, company: str | None = None) -> dict:
    """Pipeline RAG complet : recherche -> prompt -> génération."""
    passages = retrieve(question, company)
    return {"answer": generate(build_prompt(question, passages)), "sources": passages}

if __name__ == "__main__":
    print("Assistant RAG CAC 40. Pose ta question (Entrée vide pour quitter).")
    while True:
        question = input("\nQuestion : ").strip()
        if not question:
            break
        #result = answer(question)
        try:
            result = answer(question)
        except Exception as error:
            print(f"\nErreur : {error}")
            continue
        print(f"\nRéponse :\n{result['answer']}")
        print("\nSources utilisées :")
        for s in result["sources"]:
            print(f"  - {s['company']}, p. {s['page']} (similarité {s['similarity']:.2f})")