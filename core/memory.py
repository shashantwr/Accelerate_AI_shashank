import chromadb
from core.config import CHROMA_DIR
from core.audit import get_logger

_logger = get_logger("fin_expenses.memory")

COLLECTION_NAME = "fin_expenses_memory"


def get_chroma_client():
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection(name: str = COLLECTION_NAME):
    client = get_chroma_client()
    return client.get_or_create_collection(name=name)


def store_document(doc_id: str, text: str, metadata: dict | None = None) -> None:
    try:
        collection = get_collection()
        collection.upsert(
            ids=[doc_id],
            documents=[text],
            metadatas=[metadata or {}],
        )
        _logger.debug(f"Memory stored: {doc_id}")
    except Exception as e:
        _logger.warning(f"Memory store failed (non-fatal): {e}")


def query_memory(query_text: str, n_results: int = 5) -> list[dict]:
    try:
        collection = get_collection()
        results = collection.get(limit=n_results)
        return [
            {"id": id_, "document": doc, "metadata": meta}
            for id_, doc, meta in zip(
                results["ids"], results["documents"], results["metadatas"]
            )
        ]
    except Exception as e:
        _logger.warning(f"Memory query failed (non-fatal): {e}")
        return []
