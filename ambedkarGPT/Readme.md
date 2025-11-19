# AmbedkarGPT-Intern-Task

A simple command-line Q&A system (RAG prototype) for the Kalpit Pvt Ltd AI Intern hiring task.

---

## ⭐ Project Overview

This project builds a Retrieval-Augmented Generation (RAG) pipeline using:

- **LangChain**
- **ChromaDB** (local vector store)
- **HuggingFaceEmbeddings** — all-MiniLM-L6-v2
- **Ollama + Mistral 7B** as the local LLM

The system loads `speech.txt`, creates embeddings, stores them locally, retrieves relevant chunks, and generates an answer.

---

## 📁 Files

- `main.py` — Full RAG system with interactive CLI
- `speech.txt` — Provided Ambedkar text
- `requirements.txt` — Dependencies
- `README.md` — Documentation

---

## 🔧 Setup Instructions

### 1. Clone Repository
```bash
git clone <your_repo_url>
cd AmbedkarGPT-Intern-Task
