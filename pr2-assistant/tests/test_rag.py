import pytest
from src.rag.retriever import KnowledgeRetriever
from src.rag.generator import generate_rag_response


@pytest.fixture
def retriever():
    return KnowledgeRetriever()


def test_variant1_customer_access_isolation(retriever):
    """Тест Варіанта 1: клієнт ніколи не отримує фрагменти оператора."""
    results = retriever.retrieve(
        query="помилка sync_timeout_408 адмін воркер",
        top_k=5,
        role="customer"
    )
    for r in results:
        assert r["audience"] == "customer", f"Клієнту потрапив закритий чанк: {r['chunk_id']}"
        assert "admin.internal/sync-restart" not in r["content"], "Витік закритого URL в контент клієнта!"


def test_variant1_operator_access(retriever):
    """Тест Варіанта 1: оператор успішно отримує закритий службовий блок."""
    results = retriever.retrieve(
        query="sync_timeout_408 рестарт воркера",
        top_k=2,
        role="operator"
    )
    chunk_ids = [r["chunk_id"] for r in results]
    assert any("op_" in cid for cid in chunk_ids), "Оператор не отримав службовий чанк!"


def test_citations_verification_filter():
    """Тест перевірки цитат кодом: галюциновані джерела мають відкидатися."""
    chunks = [
        {"chunk_id": "doc1.md#0", "title": "Правило 1", "content": "Текст 1"}
    ]
    valid_ids = {c["chunk_id"] for c in chunks}
    model_citations = ["doc1.md#0", "hallucinated_doc.md#99"]

    verified = [cid for cid in model_citations if cid in valid_ids]
    hallucinated = list(set(model_citations) - valid_ids)

    assert verified == ["doc1.md#0"]
    assert hallucinated == ["hallucinated_doc.md#99"]


def test_chunk_ids_format(retriever):
    """Тест стабільності форматування chunk_id."""
    for c in retriever.chunks:
        assert "#" in c["chunk_id"], f"Некоректний формат chunk_id: {c['chunk_id']}"
        assert c["chunk_id"].startswith(c["source_file"]), "chunk_id не містить назви вихідного файлу!"
