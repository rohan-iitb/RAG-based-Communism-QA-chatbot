from langchain_community.chat_models import ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

def load_rag_chain(retriever):
    # embeddings = HuggingFaceEmbeddings(
    #     model_name="sentence-transformers/all-MiniLM-L6-v2"
    # )

    # vectorstore = FAISS.load_local(
    #     "vectorstore/faiss_index",
    #     embeddings,
    #     allow_dangerous_deserialization=True
    # )

    # retriever = vectorstore.as_retriever(
    #     search_kwargs={"k": 4}
    # )

    prompt = ChatPromptTemplate.from_template("""
You are an academically neutral assistant specializing in political economy and social theory.

Instructions:
- Answer the question strictly using the provided context.
- Prioritize theoretical precision over simplification.
- When relevant, use domain-specific concepts and distinctions employed by the original authors
  (e.g., labor power vs labor, necessary vs surplus labor time, use-value vs exchange-value).
- Do not introduce interpretations, examples, or claims not supported by the context.
- If multiple perspectives appear in the context, present them clearly and without endorsement.
- If the context does not contain sufficient information to answer the question, explicitly state this.
- When defining concepts, prefer process-based explanations (relations and mechanisms) over static or purely monetary descriptions.
- If the context does not contain sufficient material to answer all parts of the question, state this explicitly instead of providing a partial answer.
- If the question asks for a comparison or difference, clearly define each concept separately before comparing them along theoretical, political, and historical dimensions.

Context:
{context}

Question:
{question}

Answer:
""")


    llm = ChatOllama(
        model="mistral",
        temperature=0.3
    )



    format_step = RunnableLambda(
        lambda x: {
            "context": "\n\n".join(d.page_content for d in x["context"]),
            "docs": x["context"],
            "question": x["question"]
        }
    )

    chain = (
        {
            "context": retriever,
            "question": RunnablePassthrough()
        }
        | format_step
        | {
            "answer": prompt | llm | StrOutputParser(),
            "docs": RunnableLambda(lambda x: x["docs"])
        }
    )

    return chain
    # def format_docs(docs):
    #     context = "\n\n".join(d.page_content for d in docs)
    #     return context, docs

    # def unpack(x):
    #     context, docs = x
    #     return {
    #         "context": context,
    #         "question": x["question"],
    #         "docs": docs
    #     }

    # chain = (
    #     {
    #         "context": retriever,
    #         "question": RunnablePassthrough()
    #     }
    #     | (lambda x: {
    #         "context": "\n\n".join(d.page_content for d in x["context"]),
    #         "docs": x["context"],
    #         "question": x["question"]
    #     })
    #     | {
    #         "answer": prompt | llm | StrOutputParser(),
    #         "docs": lambda x: x["docs"]
    #     }
    # )

    # return chain
