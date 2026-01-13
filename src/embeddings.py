import pickle
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DOC_PATH = "data/cleaned/documents.pkl"
VECTORSTORE_PATH = "vectorstore/faiss_index"

def create_vectorstore(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)
    Path(VECTORSTORE_PATH).mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(VECTORSTORE_PATH)

    return vectorstore


if __name__ == "__main__":
    with open(DOC_PATH, "rb") as f:
        documents = pickle.load(f)

    create_vectorstore(documents)
    print("FAISS index created successfully")
