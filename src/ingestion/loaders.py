from pathlib import Path
import re

# جرب نستورد PyMuPDF
try:
    import fitz  # PyMuPDF
except Exception:
    fitz = None

from pdfminer.high_level import extract_text as pdf_extract
from docx import Document

SUPPORTED_EXTS = {".pdf", ".docx", ".txt", ".md"}

AR_RANGE = r"\u0600-\u06FF"
def _looks_ok_ar(text: str) -> bool:
    """تحقق سريع أن النص فعلاً عربي ومش خرابيط."""
    if not text or len(text) < 80:
        return False
    ar_chars = re.findall(f"[{AR_RANGE}]", text)
    # نسبة حروف عربية معقولة وما فيه رموز الاستبدال
    return (len(ar_chars) > 60) and ("�" not in text)

def _extract_pdf_pymupdf(path: str) -> str:
    if fitz is None:
        return ""
    try:
        out = []
        with fitz.open(path) as doc:
            for page in doc:
                # "text" يعطي تخطيط منطقي جيد للعربية
                out.append(page.get_text("text"))
        return "\n".join(out)
    except Exception:
        return ""

def _extract_pdf_text(path: str) -> str:
    # 1) جرّب PyMuPDF أولاً
    text = _extract_pdf_pymupdf(path)
    if _looks_ok_ar(text):
        return text.strip()

    # 2) رجوع إلى pdfminer
    try:
        text2 = pdf_extract(str(path))
        if _looks_ok_ar(text2) or len(text2) > len(text):
            return (text2 or "").strip()
    except Exception:
        pass

    # 3) رجّع الأفضل المتاح (قد يكون قليل) — لاحقاً ممكن نضيف OCR
    return (text or "").strip()

def load_documents(folder: Path):
    folder = Path(folder)
    docs = []
    if not folder.exists():
        return docs

    for path in folder.rglob("*"):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTS:
            continue

        if ext == ".pdf":
            text = _extract_pdf_text(str(path))
        elif ext == ".docx":
            text = "\n".join(p.text for p in Document(path).paragraphs)
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")

        # لو النص طالع شبه فاضي، سجّل ملاحظة — لاحقًا نفعل OCR
        if not _looks_ok_ar(text):
            # ملاحظة: نسمح بالمتابعة، لكن يُفضَّل لاحقًا تشغيل OCR
            pass

        docs.append({
            "text": text,
            "meta": {
                "source": str(path),
                "doc_title": path.stem,
            }
        })
    return docs
