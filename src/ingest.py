import json
from pathlib import Path
import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter


DATA_DIR = Path("data")
OUTPUT_FILE = Path("outputs/chunks.json")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

def load_pdfs(data_dir: Path) -> list[dict]:
    """Lit chaque PDF page par page et garde le texte avec ses métadonnées."""
    pages = []
    for pdf_path in sorted(data_dir.glob("*.pdf")):
        # "bnp_paribas_2025.pdf" -> "bnp_paribas"
        company = pdf_path.stem.rsplit("_", 1)[0]

        with pymupdf.open(pdf_path) as doc:
            for page_number, page in enumerate(doc, start=1):
                text = page.get_text()
                if text.strip():  # on ignore les pages vides
                    pages.append({
                        "text": text,
                        "company": company,
                        "page": page_number,
                        "source": pdf_path.name,
                    })
            print(f" {pdf_path.name} : {len(doc)} pages lues")
    return pages

def split_into_chunks(pages: list[dict]) -> list[dict]:
    """Découpe le texte en chunks de taille CHUNK_SIZE avec un chevauchement de CHUNK_OVERLAP."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for page in pages:
        for i, piece in enumerate(splitter.split_text(page["text"])):
            chunks.append({
                "id": f"{page['company']}_{page['page']}_{i}",
                "text": piece,
                "company": page["company"],
                "page": page["page"],
                "source": page["source"],
            })
        
    return chunks


def main():
    pages = load_pdfs(DATA_DIR)
    if not pages:
        print("Aucun PDF trouvé dans data/. Vérifie que tu lances le script depuis la racine du projet.")
        return

    chunks = split_into_chunks(pages)

    # Sauvegarde pour pouvoir inspecter les chunks
    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

    # Petit résumé
    print(f"\n{len(pages)} pages -> {len(chunks)} chunks")
    for company in sorted({c["company"] for c in chunks}):
        n = sum(c["company"] == company for c in chunks)
        print(f"  - {company} : {n} chunks")

    print("\nExemple de chunk :")
    example = chunks[len(chunks) // 2]
    print(f"[{example['company']} - page {example['page']}]")
    print(example["text"][:400], "...")
    print(f"\nChunks sauvegardés dans {OUTPUT_FILE}")


if __name__ == "__main__":
    main()