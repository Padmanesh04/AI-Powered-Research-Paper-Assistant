import os
import shutil

from src.embeddings import generate_embeddings
from src.vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store,
    search_similar_chunks,
)

TEST_DIR = "test_vector_db"

# Sample chunks
chunks = [
    {
        "document_name": "research.pdf",
        "page_number": 1,
        "text": "Artificial Intelligence is a field of computer science."
    },
    {
        "document_name": "research.pdf",
        "page_number": 2,
        "text": "Machine Learning is a subset of Artificial Intelligence."
    },
    {
        "document_name": "research2.pdf",
        "page_number": 1,
        "text": "Deep Learning uses artificial neural networks."
    }
]

try:
    texts = [c["text"] for c in chunks]
    embeddings = generate_embeddings(texts)
    index = create_vector_store(embeddings)
    print("FAISS index created:", index.ntotal)

    save_vector_store(index, chunks, persist_dir=TEST_DIR)
    print("Vector database saved successfully!")

    loaded_index, loaded_chunks = load_vector_store(persist_dir=TEST_DIR)
    print("Loaded FAISS index:", loaded_index.ntotal if loaded_index else None)
    print("Loaded chunks:", len(loaded_chunks) if loaded_chunks else None)

    query = "What is Machine Learning?"
    query_embedding = generate_embeddings([query])[0]
    results = search_similar_chunks(loaded_index, query_embedding, loaded_chunks, k=2)

    print("\nSearch Results:\n")
    for r in results:
        print("Document:", r["document_name"])
        print("Page:", r["page_number"])
        print("Content:", r["text"])
        print()

    print("Persistence test completed!")
finally:
    if os.path.isdir(TEST_DIR):
        shutil.rmtree(TEST_DIR)
