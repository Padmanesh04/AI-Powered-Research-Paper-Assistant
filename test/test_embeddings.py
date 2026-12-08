from src.embeddings import generate_embeddings
from src.vector_store import create_vector_store, search_similar_chunks

texts = [
    "Artificial Intelligence is a branch of computer science.",
    "Machine Learning is a subset of Artificial Intelligence.",
    "Deep Learning uses neural networks.",
    "Python is a programming language.",
]

embeddings = generate_embeddings(texts)
print("Embedding Shape:", embeddings.shape)

index = create_vector_store(embeddings)
print("FAISS index created successfully!")

query = "What is Machine Learning?"
query_embedding = generate_embeddings([query])[0]
results = search_similar_chunks(index, query_embedding, texts, k=2)

print("\nSearch Results:")
for result in results:
    print("-", result)
