from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

VECTORSTORE_PATH = "vectorstore/faiss_index"

def get_retriever(filters=None, k=8):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.load_local(
        VECTORSTORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    if filters:
        return vectorstore.as_retriever(
            search_kwargs={"k": k, "filter": filters}
        )

    return vectorstore.as_retriever(search_kwargs={"k": k})
