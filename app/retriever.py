"""
Retrieval Engine (RAG core)
---------------------------
Finds the most relevant knowledge-base chunks for a user query using
TF-IDF + cosine similarity, and assembles a response from them.

Why TF-IDF instead of a hosted embeddings/LLM API? It keeps the whole
system runnable offline with no API keys, while still being a genuine,
explainable retrieval mechanism (you can show exactly which chunks were
used and how confident the match was). Swapping in OpenAI/Anthropic
embeddings + an LLM call for answer synthesis is a natural upgrade path
-- see "generate_answer()" for where that would plug in.
"""
from typing import List, Tuple, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Below this similarity score, we treat the query as unanswerable
# from the knowledge base and trigger escalation instead of guessing.
CONFIDENCE_THRESHOLD = 0.12
TOP_K = 3


class Retriever:
    """Wraps a TF-IDF index over a list of (chunk_id, chunk_text) pairs."""

    def __init__(self, chunks: List[Tuple[int, str]]):
        self.chunk_ids = [c[0] for c in chunks]
        self.chunk_texts = [c[1] for c in chunks]
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.matrix = None
        if self.chunk_texts:
            self.vectorizer = TfidfVectorizer(stop_words="english")
            self.matrix = self.vectorizer.fit_transform(self.chunk_texts)

    def search(self, query: str, top_k: int = TOP_K) -> List[Tuple[int, str, float]]:
        """Return top_k (chunk_id, chunk_text, score) results for a query."""
        if not self.vectorizer or not self.chunk_texts:
            return []

        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix)[0]

        ranked = sorted(
            zip(self.chunk_ids, self.chunk_texts, scores),
            key=lambda x: x[2],
            reverse=True,
        )
        return ranked[:top_k]


def generate_answer(query: str, retrieved: List[Tuple[int, str, float]]) -> dict:
    """
    Build a response from retrieved chunks.

    Returns:
        {
            "answer": str,
            "confidence": float,
            "sources": List[int],   # chunk ids used
            "escalate": bool,
        }
    """
    if not retrieved or retrieved[0][2] < CONFIDENCE_THRESHOLD:
        return {
            "answer": "I don't know. I've flagged this question for a human agent to follow up.",
            "confidence": 0.0 if not retrieved else round(float(retrieved[0][2]), 3),
            "sources": [],
            "escalate": True,
        }

    top_confidence = float(retrieved[0][2])
    # Combine the best-matching chunks into a single, extractive answer.
    # (A drop-in LLM call here could paraphrase/synthesize these chunks
    # into a more natural sentence instead of returning them directly.)
    used_chunks = [r for r in retrieved if r[2] >= CONFIDENCE_THRESHOLD]
    answer_text = " ".join(chunk_text for _, chunk_text, _ in used_chunks[:2])

    return {
        "answer": answer_text,
        "confidence": round(top_confidence, 3),
        "sources": [c[0] for c in used_chunks],
        "escalate": False,
    }
