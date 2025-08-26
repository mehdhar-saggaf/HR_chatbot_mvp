from pathlib import Path
from tqdm import tqdm

from src.ingestion.loaders import load_documents
from src.ingestion.cleaning import clean_document
from src.ingestion.chunking import chunk_text
from src.rag.embeddings import get_embeddings
from src.rag.store import get_vector_store
from src.config import Settings

RAW_POLICIES = Path("data/raw/hr_policies")
RAW_JISR = Path("data/raw/jisr_guides")

def run_ingestion(settings: Settings, source: str = "all"):
    folders = []
    if source in ("all", "policies"):
        folders.append(RAW_POLICIES)
    if source in ("all", "jisr"):
        folders.append(RAW_JISR)

    all_docs = []
    for fld in folders:
        all_docs.extend(load_documents(fld))

    cleaned = [clean_document(d) for d in all_docs]

    records = []
    for d in tqdm(cleaned, desc="Chunking"):
        chunks = chunk_text(
            d["text"],
            settings.MAX_CHUNK_TOKENS,
            settings.CHUNK_OVERLAP
        )
        for i, ch in enumerate(chunks):
            meta = dict(d["meta"]) | {"chunk": i}
            records.append((ch, meta))

    if not records:
        return {"ingested": 0, "files": len(all_docs)}

    embeddings = get_embeddings(settings)
    vs = get_vector_store(settings, embeddings)

    texts = [r[0] for r in records]
    metadatas = [r[1] for r in records]
    vs.add_texts(texts=texts, metadatas=metadatas)

    try:
        vs.persist()
    except Exception:
        pass

    return {"ingested": len(texts), "files": len(all_docs)}
