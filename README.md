# Communism RAG Bot

An academically neutral Retrieval-Augmented Generation (RAG) based question-answering system for political economy and social theory.  
This project enables concept-level, comparative, and perspective-filtered queries grounded strictly in primary and secondary texts on communism and its critiques.

The system is designed as a **research assistant**, not an ideological or opinionated chatbot.

---

## Overview

This project demonstrates an end-to-end RAG pipeline using LangChain, FAISS, and a local large language model (Ollama – Mistral).  
It allows users to ask theoretically precise questions about communism, Marxism, Leninism, Western Marxism, modern interpretations, and critical perspectives, while enforcing strict context grounding and academic neutrality.

The model answers questions **only from retrieved textual evidence** and explicitly states when the available context is insufficient.

---

## Key Features

- Retrieval-Augmented Question Answering (RAG)
- Academic-neutral prompting and response constraints
- Metadata-aware retrieval (school, author, perspective)
- FAISS vector database for efficient semantic search
- Sentence-Transformer embeddings
- Local LLM inference using Ollama (Mistral)
- Streamlit-based interactive web interface
- Explicit handling of insufficient or conflicting context


