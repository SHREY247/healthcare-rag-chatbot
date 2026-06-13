Healthcare RAG Chatbot

A minimal Retrieval-Augmented Generation (RAG) chatbot for healthcare-related Q&A. Uses SentenceTransformers + FAISS for retrieval and OpenAI for generation. NOT a replacement for medical professionals — include as informational only.

Quickstart

1. Copy .env.example to .env and set OPENAI_API_KEY.
2. python -m venv .venv && source .venv/bin/activate
3. pip install -r requirements.txt
4. python ingest.py   # builds index from docs/*.txt
5. uvicorn app:app --reload --port 8000

API

POST /chat
Body: {"question":"...","top_k":4}
Response: {"answer":"...","sources":[...]}

License: MIT