from pathlib import Path
import pickle
from langchain_community.document_loaders import PyPDFLoader
from preprocess import clean_text

RAW_PATH = r"C:\Users\naska\OneDrive\Desktop\github\chatbot\data\raw"
OUTPUT_PATH = "data/cleaned/documents.pkl"

def load_documents(base_path=RAW_PATH):
    documents = []

    for pdf in Path(base_path).rglob("*.pdf"):
        loader = PyPDFLoader(str(pdf))
        pages = loader.load()

        for page in pages:
            page.page_content = clean_text(page.page_content)
            page.metadata.update({
                "source": pdf.name,
                "author": pdf.parent.name,
                "school": pdf.parent.parent.name
            })
            documents.append(page)

    return documents


if __name__ == "__main__":
    docs = load_documents()
    Path("data/cleaned").mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "wb") as f:
        pickle.dump(docs, f)

    print(f"Saved {len(docs)} cleaned documents → {OUTPUT_PATH}")
