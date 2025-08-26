import os
import logging
from typing import Dict, Any, List

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain.memory import ConversationBufferMemory

from src.rag.prompts import SYSTEM_PROMPT_AR, USER_PROMPT

logger = logging.getLogger(__name__)

_MEMORIES: Dict[str, ConversationBufferMemory] = {}


def _get_memory(session_id: str) -> ConversationBufferMemory:
    # Keep keys consistent with how we save later ("question"/"answer")
    if session_id not in _MEMORIES:
        _MEMORIES[session_id] = ConversationBufferMemory(
            return_messages=True,
            memory_key="history",
            input_key="question",
            output_key="answer",
        )
    return _MEMORIES[session_id]


def _format_docs(docs: List[Document]) -> str:
    blocks = []
    for d in docs:
        title = d.metadata.get("doc_title", "غير معروف")
        chunk = d.metadata.get("chunk", 0)
        blocks.append(f"[{title} :: #{chunk}]\n{d.page_content}")
    return "\n\n".join(blocks)


def _extract_citations(docs: List[Document]):
    return [
        {
            "doc_title": d.metadata.get("doc_title", "unknown"),
            "chunk": d.metadata.get("chunk", 0),
            "source": d.metadata.get("source", ""),
        }
        for d in docs
    ]


def _build_llm(settings) -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing in environment")
    model = getattr(settings, "GROQ_MODEL", os.getenv("GROQ_MODEL", "llama3-70b-8192"))
    logger.info(f"Initializing Groq LLM: {model}")
    return ChatGroq(model_name=model, temperature=0.2, groq_api_key=api_key)


def initialize_qa_chain(retriever, settings):
    llm = _build_llm(settings)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT_AR),
            MessagesPlaceholder("history"),
            ("user", USER_PROMPT),
        ]
    )
    parser = StrOutputParser()
    return {
        "llm": llm,
        "prompt": prompt,
        "parser": parser,
        "retriever": retriever,
        "settings": settings,
    }


def get_qa_response(
    chain_parts: Dict[str, Any], question: str, session_id: str = "default", top_k: int = None
) -> Dict[str, Any]:
    llm = chain_parts["llm"]
    prompt = chain_parts["prompt"]
    parser = chain_parts["parser"]
    retriever = chain_parts["retriever"]
    settings = chain_parts["settings"]

    k = int(top_k or getattr(settings, "DEFAULT_TOP_K", 5))

    # New API (avoid deprecation): use invoke() and slice
    docs = retriever.invoke(question)[:k]
    context = _format_docs(docs)

    memory = _get_memory(session_id)
    history = memory.load_memory_variables({}).get("history", [])

    try:
        chain = prompt | llm | parser
        answer = chain.invoke(
            {
                "history": history,
                "question": question,
                "context": context,
            }
        )
    except Exception as e:
        logger.error(f"Groq generation failed: {e}")
        # Friendly fallback on rate limit / temporary errors
        if "429" in str(e):
            answer = "الخدمة مشغولة حالياً (Rate limit). جرّب بعد لحظات."
        elif context.strip():
            answer = f"ملخص من المصادر:\n{context[:1000]}\n\n(ملاحظة: تعذّر التوليد الآن)"
        else:
            answer = "لا توجد مصادر كافية للإجابة حالياً."

    # ✅ FIX: use the same keys configured in ConversationBufferMemory
    memory.save_context({"question": question}, {"answer": answer})

    return {"answer": answer, "citations": _extract_citations(docs)}
