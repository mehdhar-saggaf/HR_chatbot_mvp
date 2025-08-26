from src.utils.text_utils import normalize_ar

def clean_document(doc: dict) -> dict:
    text = normalize_ar(doc.get("text", ""))
    return {"text": text, "meta": doc.get("meta", {})}
