"""
Sparse (keyword) retrieval via BM25 - catches exact term/number matches
(e.g. 'Rs. 10,000', 'Section 4.2') that dense embeddings often blur over.
Rebuilt in-memory from all chunks; fine at this project's scale (thousands
of chunks). For a larger corpus you'd swap this for Elasticsearch/OpenSearch
behind the same interface - that's the point of keeping it behind a class.

Unlike FaissStore, this index has no disk persistence - rank_bm25 doesn't
support saving/loading its internal structures, and rebuilding from the DB
on startup (see rebuild_bm25_from_db below) is cheap enough at this scale
to be the simpler fix than hand-rolling serialization for a library that
doesn't offer it.
"""
from rank_bm25 import BM25Okapi
import threading


class BM25Store:
    def __init__(self):
        self.chunk_ids: list[str] = []
        self.tokenized_corpus: list[list[str]] = []
        self.bm25: BM25Okapi | None = None
        self._lock = threading.Lock()  # see FaissStore for why this matters

    def build(self, chunk_ids: list[str], texts: list[str]):
        with self._lock:
            self.chunk_ids = chunk_ids
            self.tokenized_corpus = [t.lower().split() for t in texts]
            self.bm25 = BM25Okapi(self.tokenized_corpus) if self.tokenized_corpus else None

    def add(self, chunk_ids: list[str], texts: list[str]):
        """Incrementally add and rebuild (BM25Okapi has no true incremental add)."""
        with self._lock:
            self.chunk_ids.extend(chunk_ids)
            self.tokenized_corpus.extend([t.lower().split() for t in texts])
            self.bm25 = BM25Okapi(self.tokenized_corpus) if self.tokenized_corpus else None

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        with self._lock:
            if self.bm25 is None:
                return []
            bm25, chunk_ids = self.bm25, self.chunk_ids  # snapshot references under lock
        scores = bm25.get_scores(query.lower().split())
        ranked = sorted(zip(chunk_ids, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


_store: BM25Store | None = None


def get_bm25_store() -> BM25Store:
    global _store
    if _store is None:
        _store = BM25Store()
    return _store


def rebuild_bm25_from_db(db) -> int:
    """
    Rebuilds the in-memory BM25 index from every CircularChunk row in the
    database. Call this once on app startup, right after init_db() - since
    BM25Store has no disk persistence, a fresh process otherwise starts
    with an empty index and silently returns no keyword-search results
    until this runs, even though FAISS and the database both still have
    all the data.

    Returns the number of chunks loaded, so the caller can log/verify it
    actually found something instead of silently succeeding on an empty
    table.

    Deliberately does its own import of CircularChunk rather than importing
    it at module level, to avoid a circular import between this module and
    app.models.circular at app startup time.
    """
    from app.models.circular import CircularChunk

    chunks = db.query(CircularChunk).all()
    if not chunks:
        get_bm25_store().build([], [])
        return 0

    chunk_ids = [c.id for c in chunks]
    texts = [c.text for c in chunks]
    get_bm25_store().build(chunk_ids, texts)
    return len(chunk_ids)
   
