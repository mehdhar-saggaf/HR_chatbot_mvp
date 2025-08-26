import logging
from typing import Optional
from langchain_community.embeddings import HuggingFaceEmbeddings
from src.config import Settings

logger = logging.getLogger(__name__)

_cached_embeddings: Optional[HuggingFaceEmbeddings] = None

def get_embeddings(settings: Settings):
    global _cached_embeddings
    if _cached_embeddings is not None:
        return _cached_embeddings

    if settings.EMBEDDINGS_PROVIDER == "hf":
        logger.info("Initializing HuggingFace embeddings")
        _cached_embeddings = HuggingFaceEmbeddings(model_name=settings.HF_MODEL)
        logger.info("Embeddings initialized successfully")
        return _cached_embeddings

    raise ValueError("Only HF embeddings configured in MVP")
