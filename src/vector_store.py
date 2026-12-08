import os
import pickle

import faiss
import numpy as np

from src.embeddings import generate_embeddings

DEFAULT_PERSIST_DIR = "vector_db"


def create_vector_store(embeddings):
    embeddings = np.asarray(embeddings, dtype="float32")
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Embeddings must be a non-empty 2D array.")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index


def search_similar_chunks(index, query_embedding, chunks, k=3):
    if index is None or index.ntotal == 0 or not chunks:
        return []

    k = min(k, index.ntotal, len(chunks))
    if k <= 0:
        return []

    query_embedding = np.asarray([query_embedding], dtype="float32")
    distances, indices = index.search(query_embedding, k)

    results = []
    for idx in indices[0]:
        if idx == -1:
            continue
        if 0 <= idx < len(chunks):
            results.append(chunks[idx])
    return results


def save_vector_store(index, chunks, persist_dir: str = DEFAULT_PERSIST_DIR):
    if index is None:
        raise ValueError("Cannot save: FAISS index is None.")
    if chunks is None:
        raise ValueError("Cannot save: chunks metadata is None.")

    os.makedirs(persist_dir, exist_ok=True)
    index_path = os.path.join(persist_dir, "faiss.index")
    chunks_path = os.path.join(persist_dir, "chunks.pkl")

    # Write index first, then metadata
    faiss.write_index(index, index_path)
    with open(chunks_path, "wb") as f:
        pickle.dump(chunks, f)

    return persist_dir


def load_vector_store(persist_dir: str = DEFAULT_PERSIST_DIR):
    index_path = os.path.join(persist_dir, "faiss.index")
    chunks_path = os.path.join(persist_dir, "chunks.pkl")

    if not os.path.exists(index_path) or not os.path.exists(chunks_path):
        return None, None

    index = faiss.read_index(index_path)

    # Only load pickle files created by this application (trusted local storage).
    with open(chunks_path, "rb") as f:
        chunks = pickle.load(f)

    if not isinstance(chunks, list):
        raise ValueError("Invalid chunks metadata: expected a list.")

    return index, chunks
