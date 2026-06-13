"""FastAPI app exposing a /chat endpoint using FAISS + OpenAI"""
from fastapi import FastAPI
from pydantic import BaseModel
import faiss
import pickle
import os
import numpy as np
import openai
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
CHAT_MODEL = os.getenv('CHAT_MODEL', 'gpt-4')
if not OPENAI_API_KEY:
    raise RuntimeError('Set OPENAI_API_KEY in .env')
openai.api_key = OPENAI_API_KEY

EMBED_MODEL = 'all-MiniLM-L6-v2'

model = SentenceTransformer(EMBED_MODEL)

if not os.path.exists('index.faiss') or not os.path.exists('docs.pkl'):
    raise RuntimeError('Run ingest.py to build index (index.faiss and docs.pkl)')

index = faiss.read_index('index.faiss')
with open('docs.pkl', 'rb') as f:
    docs = pickle.load(f)

app = FastAPI(title='Healthcare RAG Chatbot')


class Query(BaseModel):
    question: str
    top_k: int = 4


@app.post('/chat')
async def chat(q: Query):
    q_emb = model.encode([q.question]).astype('float32')
    D, I = index.search(q_emb, q.top_k)
    idxs = I[0].tolist()
    contexts = [docs[i]['text'] for i in idxs]

    prompt = (
        'You are a helpful healthcare assistant. Use the following extracted document snippets to answer the question. '
        'If the information is not present, say you don\'t know and recommend consulting a medical professional. Do NOT provide medical advice.\n\n'
    )
    for i, c in enumerate(contexts):
        prompt += f'Context {i+1}:\n{c}\n\n'
    prompt += f'Question: {q.question}\nAnswer:'

    resp = openai.ChatCompletion.create(
        model=CHAT_MODEL,
        messages=[{'role': 'system', 'content': 'You are a helpful assistant.'}, {'role': 'user', 'content': prompt}],
        max_tokens=500,
        temperature=0.2,
    )
    answer = resp['choices'][0]['message']['content']
    sources = [docs[i]['source'] for i in idxs]
    return {'answer': answer, 'sources': sources}
