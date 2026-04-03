# Mini RAG System (PDF/Text Q&A)

## 🚀 Overview
This project implements a Retrieval-Augmented Generation (RAG) system using FastAPI, FAISS, and LLMs to answer questions from unstructured data.

## 🧠 Features
- Document ingestion (PDF/Text)
- Embedding-based semantic search
- Context-aware LLM responses
- FastAPI endpoint for querying

## 🏗️ Architecture
User → FastAPI → RAG Pipeline → FAISS → LLM → Response

## ▶️ How to Run
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload