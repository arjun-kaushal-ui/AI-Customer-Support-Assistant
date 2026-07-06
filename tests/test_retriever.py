"""Unit tests for app.document_loader and app.retriever."""
from app.document_loader import chunk_text
from app.retriever import Retriever, generate_answer


def test_chunk_text_splits_long_text():
    text = "This is a sentence. " * 100
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 250 for c in chunks)  # allow a little slack for sentence boundary


def test_chunk_text_empty_returns_empty_list():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_retriever_finds_relevant_chunk():
    chunks = [
        (1, "Our refund policy allows returns within 30 days of purchase."),
        (2, "Our office is located in New Delhi, India."),
        (3, "You can reset your password from the account settings page."),
    ]
    retriever = Retriever(chunks)
    results = retriever.search("How do I get a refund?", top_k=3)

    assert results[0][0] == 1  # refund chunk should rank first


def test_generate_answer_returns_dont_know_below_threshold():
    chunks = [(1, "Our office is located in New Delhi, India.")]
    retriever = Retriever(chunks)
    retrieved = retriever.search("What is the capital of France?")
    result = generate_answer("What is the capital of France?", retrieved)

    assert result["escalate"] is True
    assert "don't know" in result["answer"].lower()


def test_generate_answer_returns_confident_answer():
    chunks = [(1, "Our refund policy allows returns within 30 days of purchase.")]
    retriever = Retriever(chunks)
    retrieved = retriever.search("What is your refund policy?")
    result = generate_answer("What is your refund policy?", retrieved)

    assert result["escalate"] is False
    assert result["confidence"] > 0
    assert 1 in result["sources"]


def test_empty_knowledge_base_returns_no_results():
    retriever = Retriever([])
    results = retriever.search("anything")
    assert results == []
