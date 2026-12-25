import re
from pathlib import Path
from typing import List, Dict, Any
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.config import get_settings
from app.memory.embeddings import get_embedding_model


def _get_collection(collection_name: str) -> Chroma:
    settings = get_settings()
    Path(settings.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embedding_model(),
        persist_directory=settings.chroma_persist_dir,
    )


def ingest_kb_directory(kb_dir: str = "./kb_docs") -> int:
    """Splits Markdown docs into section-aware chunks with citation metadata."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=450, chunk_overlap=80)
    docs_to_store: List[Document] = []

    for md_path in sorted(Path(kb_dir).glob("*.md")):
        raw = md_path.read_text(encoding="utf-8")
        domain = "billing" if "billing" in md_path.name.lower() else "tech"

        # Split by "## §..." headers so every chunk keeps its exact section tag
        sections = re.split(r"(?=^##\s+)", raw, flags=re.MULTILINE)
        for sec_idx, sec_text in enumerate(sections):
            if not sec_text.strip():
                continue
            header_line = sec_text.splitlines()[0].lstrip("#").strip()
            chunks = splitter.split_text(sec_text.strip())
            for chunk_idx, chunk in enumerate(chunks):
                chunk_id = f"{md_path.stem}_s{sec_idx}_c{chunk_idx}"
                docs_to_store.append(Document(
                    page_content=chunk,
                    metadata={
                        "source_file": md_path.name,
                        "section": header_line,
                        "chunk_id": chunk_id,
                        "domain": domain,
                    },
                ))

    store = _get_collection("kb_docs")
    # Use deterministic IDs so re-running ingestion updates instead of duplicating!
    ids = [d.metadata["chunk_id"] for d in docs_to_store]
    store.add_documents(docs_to_store, ids=ids)
    return len(docs_to_store)


def search_kb(query: str, domain: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """Returns matching KB chunks + relevance scores ready for citations."""
    store = _get_collection("kb_docs")
    results = store.similarity_search_with_relevance_scores(
        query, k=top_k, filter={"domain": domain}
    )
    citations = []
    for doc, score in results:
        citations.append({
            "source_file": doc.metadata.get("source_file", "unknown"),
            "section": doc.metadata.get("section", "General"),
            "chunk_id": doc.metadata.get("chunk_id", ""),
            "relevance_score": round(float(score), 3),
            "excerpt": doc.page_content[:260].strip(),
        })
    return citations


def save_resolved_ticket_memory(ticket_id: int, subject: str, summary: str) -> None:
    """Episodic semantic memory: future similar tickets can learn from this one!"""
    store = _get_collection("resolved_tickets")
    doc = Document(
        page_content=f"Subject: {subject}\nResolution: {summary}",
        metadata={"ticket_id": str(ticket_id), "source_file": f"resolved_ticket_{ticket_id}"},
    )
    store.add_documents([doc], ids=[f"ticket_{ticket_id}"])


def search_similar_tickets(query: str, top_k: int = 2) -> List[Dict[str, Any]]:
    store = _get_collection("resolved_tickets")
    if store._collection.count() == 0:
        return []
    results = store.similarity_search_with_relevance_scores(query, k=top_k)
    return [
        {"ticket_id": d.metadata.get("ticket_id"), "score": round(float(s), 3), "text": d.page_content}
        for d, s in results
    ]