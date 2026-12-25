from functools import lru_cache
from langchain_huggingface import HuggingFaceEmbeddings
from app.config import get_settings


@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:
    """100% local, free 384-dim embedding model (runs on CPU)."""
    settings = get_settings()
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},  # Cosine similarity ready!
    )