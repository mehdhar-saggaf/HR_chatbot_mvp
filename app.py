import os
import logging
from flask import Flask, jsonify, request, render_template
from flask_cors import CORS
from dotenv import load_dotenv

from src.config import Settings
from src.utils.logging import setup_logging
from src.rag.store import initialize_vector_store
from src.rag.retrieval import build_retriever
from src.rag.generator import initialize_qa_chain, get_qa_response

load_dotenv()
setup_logging()
logger = logging.getLogger(__name__)

# If your index.html lives in project root, keep this as is only if you already have /templates.
# Otherwise point template_folder to "./" or move index.html under ./templates.
app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

settings = Settings()

vector_store = initialize_vector_store(settings)
logger.info("Vector store initialized successfully")

retriever = build_retriever(vector_store, settings)

qa_chain = None
try:
    qa_chain = initialize_qa_chain(retriever, settings)
    logger.info("QA chain initialized successfully")
except Exception as e:
    logger.warning(f"Failed to initialize QA chain (likely missing Groq API key): {e}")
    logger.info("Running in fallback mode - simple document retrieval will be used")

@app.get("/")
def home():
    return render_template("index.html")

@app.get("/health")
def health():
    return jsonify({"status": "ok"})

@app.post("/ingest")
def ingest():
    from src.ingestion.ingest_pipeline import run_ingestion
    payload = request.get_json(silent=True) or {}
    source = payload.get("source", "all")
    stats = run_ingestion(settings, source)
    return jsonify({"ok": True, "stats": stats})

@app.post("/chat")
def chat():
    payload = request.get_json(force=True)
    msg = (payload.get("message") or "").strip()
    top_k = int(payload.get("top_k", settings.DEFAULT_TOP_K))
    session_id = payload.get("session_id", "default")

    if not msg:
        return jsonify({"answer": "يرجى كتابة سؤالك.", "citations": []})

    try:
        logger.info(f"Processing chat message: {msg[:50]}...")
        if qa_chain is not None:
            result = get_qa_response(qa_chain, msg, session_id=session_id, top_k=top_k)
            logger.info("Chat response generated successfully")
            return jsonify({
                "answer": result["answer"],
                "citations": result.get("citations", []),
            })
        else:
            # New API (avoid deprecation): use invoke() and slice
            docs = retriever.invoke(msg)[:top_k]
            if docs:
                chunks = []
                for d in docs[:3]:
                    title = d.metadata.get("doc_title", "غير معروف")
                    chunk_idx = d.metadata.get("chunk", 0)
                    text = d.page_content[:400]
                    chunks.append(f"- [{title} :: #{chunk_idx}]\n{text}")
                answer = "ملخص من المصادر (الوضع الاحتياطي):\n\n" + "\n\n".join(chunks)
                citations = [{
                    "doc_title": d.metadata.get("doc_title", "unknown"),
                    "chunk": d.metadata.get("chunk", 0),
                    "source": d.metadata.get("source", "")
                } for d in docs]
            else:
                answer = "لا توجد مصادر كافية للإجابة حالياً."
                citations = []
            logger.info("Chat response generated successfully (fallback)")
            return jsonify({"answer": answer, "citations": citations})

    except Exception as e:
        logger.exception("Error handling /chat")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    logger.info(f"Starting HR RAG Chatbot on {host}:{port}")
    app.run(host=host, port=port, debug=True)
