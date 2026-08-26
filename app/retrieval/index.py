"""Local persistent hybrid vector index using dense TF-IDF n-grams and BM25."""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from app.models import DocumentChunk
from app.observability.logger import logger

STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
}

STEM_MAP = {
    "returns": "return",
    "returned": "return",
    "returning": "return",
    "washes": "wash",
    "washing": "wash",
    "washed": "wash",
    "cleans": "clean",
    "cleaning": "clean",
    "cleaned": "clean",
    "ships": "ship",
    "shipping": "ship",
    "shipped": "ship",
    "delivers": "deliver",
    "delivering": "deliver",
    "delivered": "deliver",
    "delivery": "deliver",
    "deliveries": "deliver",
    "cancels": "cancel",
    "cancelling": "cancel",
    "canceled": "cancel",
    "cancelled": "cancel",
    "cancellation": "cancel",
    "cancellations": "cancel",
    "warranties": "warranty",
    "memberships": "member",
    "members": "member",
    "membership": "member",
    "items": "item",
    "orders": "order",
    "ordered": "order",
    "products": "product",
    "damages": "damaged",
    "defects": "defective",
    "defect": "defective",
    "sell": "product",
    "sells": "product",
    "selling": "product",
    "sold": "product",
    "buy": "product",
    "buying": "product",
    "buys": "product",
    "purchase": "product",
    "purchases": "product",
    "purchasing": "product",
    "purchased": "product",
    "available": "product",
    "availability": "product",
    "recommend": "product",
    "recommendation": "product",
    "recommends": "product",
    "recommending": "product",
    "recommended": "product",
    "expensive": "product",
    "cheapest": "product",
}


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    """Tokenizes text into normalized alphanumeric words and components."""
    raw_tokens = re.findall(r"\b[a-zA-Z0-9_\-]+\b", text.lower())
    tokens: List[str] = []
    for t in raw_tokens:
        if remove_stopwords and t in STOP_WORDS:
            continue
        norm_t = STEM_MAP.get(t, t)
        tokens.append(norm_t)
        if "-" in t:
            for part in t.split("-"):
                if part and part != t and (not remove_stopwords or part not in STOP_WORDS):
                    tokens.append(STEM_MAP.get(part, part))
    return tokens if tokens else [t for t in raw_tokens if t]


class KnowledgeIndex:
    """Persistent hybrid vector and lexical search index for knowledge base chunks."""

    def __init__(self):
        self.chunks: List[DocumentChunk] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.vectors: Optional[np.ndarray] = None
        self.bm25: Optional[BM25Okapi] = None
        self.is_loaded: bool = False

    def build_from_chunks(self, chunks: List[DocumentChunk]) -> None:
        """Fits vectorizer and BM25 index on the provided chunks."""
        if not chunks:
            raise ValueError("Cannot build index from empty chunk list.")

        self.chunks = chunks

        # Prepare rich corpus representations (title x3 + heading x3 + content)
        corpus_texts = [
            f"{c.title} {c.title} {c.title} {c.heading} {c.heading} {c.heading} {c.content}"
            for c in self.chunks
        ]

        # 1. Dense TF-IDF N-Gram Vectorizer (1-3 grams with English stop words)
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 3),
            sublinear_tf=True,
            min_df=1,
            stop_words="english",
            analyzer="word",
            token_pattern=r"(?u)\b[\w-]+\b",
        )
        sparse_vecs = self.vectorizer.fit_transform(corpus_texts)
        # Convert to unit-normalized dense float32 array for cosine distance
        self.vectors = normalize(sparse_vecs.toarray().astype(np.float32), axis=1)

        # 2. BM25 Lexical Index
        tokenized_corpus = [tokenize(text, remove_stopwords=True) for text in corpus_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        self.is_loaded = True
        logger.info(f"Built KnowledgeIndex with {len(self.chunks)} chunks and {self.vectors.shape[1]} features.")

    def save(self, index_dir: Path) -> None:
        """Persists the index files to the specified directory."""
        if not self.is_loaded:
            raise RuntimeError("Cannot save unbuilt index.")

        index_dir.mkdir(parents=True, exist_ok=True)

        # 1. Save chunks
        chunks_file = index_dir / "chunks.json"
        with open(chunks_file, "w", encoding="utf-8") as f:
            json.dump([c.model_dump() for c in self.chunks], f, indent=2)

        # 2. Save vectorizer & vectors
        joblib.dump(self.vectorizer, index_dir / "vectorizer.joblib")
        np.save(index_dir / "vectors.npy", self.vectors)

        # 3. Save BM25 index
        joblib.dump(self.bm25, index_dir / "bm25.joblib")

        # 4. Save metadata
        meta = {
            "num_chunks": len(self.chunks),
            "num_features": int(self.vectors.shape[1]),
        }
        with open(index_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        logger.info(f"Persisted KnowledgeIndex to {index_dir}")

    def load(self, index_dir: Path) -> bool:
        """Loads a persisted index from the specified directory."""
        chunks_file = index_dir / "chunks.json"
        vectorizer_file = index_dir / "vectorizer.joblib"
        vectors_file = index_dir / "vectors.npy"
        bm25_file = index_dir / "bm25.joblib"

        if not (chunks_file.exists() and vectorizer_file.exists() and vectors_file.exists() and bm25_file.exists()):
            logger.warning(f"Index files not found in {index_dir}")
            return False

        with open(chunks_file, "r", encoding="utf-8") as f:
            raw_chunks = json.load(f)
        self.chunks = [DocumentChunk(**c) for c in raw_chunks]

        self.vectorizer = joblib.load(vectorizer_file)
        self.vectors = np.load(vectors_file)
        self.bm25 = joblib.load(bm25_file)

        self.is_loaded = True
        logger.info(f"Loaded KnowledgeIndex from {index_dir} with {len(self.chunks)} chunks.")
        return True

    def search_hybrid(
        self,
        query: str,
        top_k: int = 10,
        alpha: float = 0.5,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Searches the index combining dense semantic vector search, lexical BM25, and heading matching."""
        if not self.is_loaded or self.vectorizer is None or self.vectors is None or self.bm25 is None:
            raise RuntimeError("Index is not loaded or built.")

        # 1. Dense vector cosine similarity
        query_sparse = self.vectorizer.transform([query])
        query_vec = normalize(query_sparse.toarray().astype(np.float32), axis=1)
        dense_scores = np.dot(self.vectors, query_vec.T).flatten()

        # 2. BM25 score
        query_tokens = tokenize(query, remove_stopwords=True)
        bm25_raw_scores = np.array(self.bm25.get_scores(query_tokens), dtype=np.float32)
        max_bm25 = bm25_raw_scores.max() if len(bm25_raw_scores) > 0 and bm25_raw_scores.max() > 0 else 1.0
        bm25_scores = bm25_raw_scores / max_bm25

        # 3. Heading & Title token match bonus
        heading_scores = np.zeros(len(self.chunks), dtype=np.float32)
        query_token_set = set(query_tokens)
        if query_token_set:
            for i, chunk in enumerate(self.chunks):
                chunk_head_tokens = set(tokenize(f"{chunk.title} {chunk.heading}", remove_stopwords=True))
                overlap = len(query_token_set.intersection(chunk_head_tokens))
                if overlap > 0:
                    heading_scores[i] = min(1.0, overlap / len(query_token_set))

        # 4. Combined hybrid score
        hybrid_scores = (alpha * dense_scores) + ((1.0 - alpha) * bm25_scores) + (0.25 * heading_scores)

        # Normalize hybrid scores to [0, 1]
        max_hybrid = hybrid_scores.max() if len(hybrid_scores) > 0 and hybrid_scores.max() > 0 else 1.0
        normalized_scores = hybrid_scores / max_hybrid

        # Rank indices
        top_indices = np.argsort(normalized_scores)[::-1][:top_k]

        results: List[Tuple[DocumentChunk, float]] = []
        for idx in top_indices:
            score = float(normalized_scores[idx])
            results.append((self.chunks[idx], score))

        return results

    def get_all_chunks(self) -> List[DocumentChunk]:
        """Returns all indexed chunks."""
        return self.chunks

    def size(self) -> int:
        """Returns number of chunks in the index."""
        return len(self.chunks)
