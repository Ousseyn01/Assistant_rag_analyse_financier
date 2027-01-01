#Transformer les chnks en embeddings et les stocker dans ChromaDB
import json
import time
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

CHUNKS_FILE = Path("outputs/chunks.json")
#CHROMA_DIR = "chroma_db"                
ROOT_DIR = Path(__file__).resolve().parent.parent   # racine du projet
CHROMA_DIR = str(ROOT_DIR / "chroma_db")            # chemin de la base, quel que soit le dossier de lancement
COLLECTION_NAME = "rapports_cac40"
EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIM = 768                     # taille des vecteurs (3072 par défaut, 768 suffit ici)
BATCH_SIZE = 50                         # nombre de chunks envoyés par appel à l'API

load_dotenv()            
client = genai.Client()

def format_document(chunk: dict) -> str:
    """Format recommandé par Google pour les documents à rechercher."""
    return f"title: {chunk['company']} | text: {chunk['text']}"


def format_query(question: str) -> str:
    """Format recommandé par Google pour une question."""
    return f"task: question answering | query: {question}"

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Envoie une liste de textes à Gemini et renvoie un vecteur par texte."""
    for attempt in range(3):
        try:
            result = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=[types.Content(parts=[types.Part(text=t)]) for t in texts],
                config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM),
            )
            if len(result.embeddings) != len(texts):
                raise ValueError(f"{len(texts)} textes envoyés mais {len(result.embeddings)} vecteurs reçus")            
            return [e.values for e in result.embeddings]
        except Exception as error:  # souvent : trop de requêtes (quota gratuit)
            print(f"  Erreur API ({error}). Nouvel essai dans 30 s...")
            time.sleep(30)
        
    raise RuntimeError("Échec de l'appel à l'API d'embeddings après 3 essais.")

def build_index():
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    print(f"{len(chunks)} chunks à indexer")

    db = chromadb.PersistentClient(path=CHROMA_DIR)
    # On repart d'une base vide à chaque lancement pour éviter les doublons
    if COLLECTION_NAME in [c.name for c in db.list_collections()]:
        db.delete_collection(COLLECTION_NAME)
    collection = db.create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},  # similarité cosinus
    )

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        embeddings = embed_texts([format_document(c) for c in batch])
        collection.add(
            ids=[c["id"] for c in batch],
            embeddings=embeddings,
            documents=[c["text"] for c in batch],
            metadatas=[{"company": c["company"], "page": c["page"], "source": c["source"]} for c in batch],
        )
        print(f"  {start + len(batch)}/{len(chunks)} chunks indexés")
        time.sleep(31)

    print(f"\nBase vectorielle enregistrée dans {CHROMA_DIR}/ ({collection.count()} chunks)")
    return collection

def search(collection, question: str, n_results: int = 3):
    """Cherche les chunks les plus proches d'une question."""
    query_embedding = embed_texts([format_query(question)])[0]
    results = collection.query(query_embeddings=[query_embedding], n_results=n_results)

    print(f"\nQuestion : {question}")
    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        print(f"\n--- {meta['company']} | page {meta['page']} | similarité {1 - dist:.2f}")
        print(doc[:300], "...")


if __name__ == "__main__":
    collection = build_index()
    # Test de recherche (sans LLM pour l'instant)
    search(collection, "Quel est le chiffre d'affaires de Safran en 2025 ?")