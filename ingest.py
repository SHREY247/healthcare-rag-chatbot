"""Build a FAISS index from text files in docs/"""
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
import pickle
from tqdm import tqdm

CHUNK_SIZE = 128  # words


def chunk_text(text, chunk_size=CHUNK_SIZE):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i+chunk_size]))
    return chunks


def main():
    model = SentenceTransformer('all-MiniLM-L6-v2')
    docs = []
    for fname in os.listdir('docs'):
        if not fname.endswith('.txt'):
            continue
        path = os.path.join('docs', fname)
        with open(path, 'r', encoding='utf-8') as f:
            text = f.read()
        for chunk in chunk_text(text):
            docs.append({'text': chunk, 'source': fname})

    texts = [d['text'] for d in docs]
    print(f'Encoding {len(texts)} chunks...')
    embeddings = model.encode(texts, show_progress_bar=True)
    emb = np.array(embeddings).astype('float32')

    dim = emb.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(emb)

    faiss.write_index(index, 'index.faiss')
    with open('docs.pkl', 'wb') as f:
        pickle.dump(docs, f)

    print('Wrote index.faiss and docs.pkl')


if __name__ == '__main__':
    main()
