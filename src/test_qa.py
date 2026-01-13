from qa_chain import load_rag_chain

chain = load_rag_chain()

query = "What is surplus value according to Marx?"
response = chain.invoke(query)

print(response)
