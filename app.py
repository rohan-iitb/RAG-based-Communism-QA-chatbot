import streamlit as st
from src.retriever import get_retriever
from src.qa_chain import load_rag_chain

st.set_page_config(page_title="Communism QA Bot", layout="wide")

st.title("📘 Academic Communism QA Chatbot")

stance = st.selectbox(
    "Select Perspective Filter",
    ["All", "Classical Marxism", "Modern Marxism", "Critiques"]
)

question = st.text_input("Ask a question")

if st.button("Answer") and question:
    filter_map = {
        "All": None,
        "Classical Marxism": {"school": "classical"},
        "Modern Marxism": {"school": "modern"},
        "Critiques": {"school": "critiques"}
    }

    retriever = get_retriever(
        k=6,
        filters=filter_map[stance]
    )

    qa_chain = load_rag_chain(retriever)

    result = qa_chain.invoke(question)

    st.subheader("Answer")
    st.write(result["answer"])

    st.subheader("Sources")
    for doc in result["docs"]:
        st.markdown(
            f"- **{doc.metadata.get('author', 'Unknown')}** | {doc.metadata.get('source', 'Unknown')}"
        )

st.caption(
    "This tool provides academic explanations and does not promote any ideology."
)
