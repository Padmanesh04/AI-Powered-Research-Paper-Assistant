from langchain_google_genai import GoogleGenerativeAIEmbeddings
from sentence_transformers import SentenceTransformer

_model = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def generate_embeddings(texts):
    embeddings = get_model().encode(texts)
    return embeddings


def get_embeddings(model: str = "models/text-embedding-004"):
    return GoogleGenerativeAIEmbeddings(model=model)
