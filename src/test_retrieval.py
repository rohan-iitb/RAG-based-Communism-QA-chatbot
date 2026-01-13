from retriever import load_retriever

retriever = load_retriever(k=3)
docs = retriever.get_relevant_documents("What is surplus value?")

for d in docs:
    print(d.metadata["source"])
