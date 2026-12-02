"""SQLite hybrid index: sqlite-vec (dense) + FTS5 (sparse), SHA-256 incremental.

Responsibility
--------------
Own a single SQLite database (``/var/lib/fablab-rag/index.db``) storing:

* ``chunks``    — chunk text with provenance and a per-chunk SHA-256 fingerprint,
* ``chunks_fts``— FTS5 (``unicode61 remove_diacritics 2``) for BM25 keyword search,
* ``chunks_vec``— ``sqlite-vec`` ``vec0`` table, cosine distance, 384 dims,
* ``meta``      — key/value bookkeeping (model, timestamps, counts).

Embeddings use ``fastembed`` with ``intfloat/multilingual-e5-small`` (384 dims,
FR/EN). The model is not shipped by fastembed, so it is registered from the
``Xenova/multilingual-e5-small`` ONNX export (quantized) on first use; E5
conventions are applied explicitly (``passage: `` for documents, ``query: ``
for queries).

Search fuses both rankings with Reciprocal Rank Fusion (k=60).

Runtime requirements (verified on Debian 13): Python sqlite3 with
``enable_load_extension`` and FTS5; ``sqlite-vec`` is loaded as ``vec0``.
"""

from __future__ import annotations

import re
import sqlite3
import struct
import time
from dataclasses import dataclass
from pathlib import Path

from rag.chunker import Chunk, sha256

DB_PATH = Path("/var/lib/fablab-rag/index.db")
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_CACHE_DIR = Path("/var/lib/fablab-rag/models")
EMBEDDING_DIM = 384
ONNX_THREADS = 2

PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "

RRF_K = 60
CANDIDATES = 15


@dataclass(frozen=True)
class SearchHit:
    """One hybrid-search result, ready for citation."""

    chunk_id: int
    repo: str
    path: str
    section: str
    content: str
    score: float
    vector_rank: int | None = None
    keyword_rank: int | None = None

    @property
    def source(self) -> str:
        return f"{self.repo}/{self.path}"


@dataclass(frozen=True)
class IndexStats:
    """Bookkeeping returned by :meth:`HybridIndex.index_chunks`."""

    total: int
    added: int
    removed: int
    unchanged: int
    elapsed_s: float


def _load_sqlite_vec(conn: sqlite3.Connection) -> None:
    """Load the ``sqlite-vec`` extension (``vec0`` virtual table module)."""
    import sqlite_vec

    conn.enable_load_extension(True)
    try:
        sqlite_vec.load(conn)
    except (AttributeError, TypeError):
        conn.load_extension(sqlite_vec.loadable_path())
    finally:
        conn.enable_load_extension(False)


def _vector_blob(vec) -> bytes:
    """Pack a float vector as little-endian float32 for sqlite-vec."""
    return struct.pack(f"<{len(vec)}f", *[float(x) for x in vec])


def fts_query(text: str) -> str:
    """Build a safe FTS5 query: every token quoted, so IPs/dashes/slashes work.

    ``192.0.2.9`` → ``"192" "0" "2" "9"`` (implicit AND), ``demo-switch-01``
    → ``"demo" "switch" "01"``. No raw FTS operators ever reach the parser.
    """
    tokens = re.findall(r"\w+", text, flags=re.UNICODE)
    return " ".join(f'"{t}"' for t in tokens)


class HybridIndex:
    """SQLite-backed hybrid (vector + full-text) index."""

    def __init__(
        self,
        db_path: Path = DB_PATH,
        *,
        embedding_dim: int = EMBEDDING_DIM,
        model_name: str = EMBEDDING_MODEL,
        cache_dir: Path = EMBEDDING_CACHE_DIR,
        threads: int = ONNX_THREADS,
    ) -> None:
        self.db_path = Path(db_path)
        self.embedding_dim = embedding_dim
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.threads = threads
        self.conn: sqlite3.Connection | None = None
        self._embedder = None

    # -- lifecycle ---------------------------------------------------------
    def open(self) -> "HybridIndex":
        """Open the database, load ``vec0`` and ensure the schema exists."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        _load_sqlite_vec(conn)
        _ensure_schema(conn, self.embedding_dim)
        self.conn = conn
        return self

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def __enter__(self) -> "HybridIndex":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()

    # -- embeddings --------------------------------------------------------
    @property
    def embedder(self):
        """Lazily built fastembed model (registers the custom ONNX model once)."""
        if self._embedder is None:
            from fastembed import TextEmbedding

            _register_e5_small()
            self._embedder = TextEmbedding(
                model_name=self.model_name,
                cache_dir=str(self.cache_dir),
                threads=self.threads,
                providers=["CPUExecutionProvider"],
            )
        return self._embedder

    def embed_documents(self, texts: list[str], batch_size: int = 32):
        """Embed passages (E5 ``passage:`` convention)."""
        return list(self.embedder.embed([PASSAGE_PREFIX + t for t in texts], batch_size=batch_size))

    def embed_query(self, text: str):
        """Embed one query (E5 ``query:`` convention)."""
        return next(iter(self.embedder.query_embed([QUERY_PREFIX + text])))

    # -- writing -----------------------------------------------------------
    def index_chunks(self, chunks: list[Chunk]) -> IndexStats:
        """Incrementally reconcile the index with ``chunks``."""
        assert self.conn is not None, "call open() first"
        t0 = time.time()
        conn = self.conn

        incoming: dict[str, Chunk] = {}
        for c in chunks:
            incoming[_fingerprint(c)] = c

        existing: dict[str, int] = {
            row["content_hash"]: row["id"]
            for row in conn.execute("SELECT id, content_hash FROM chunks")
        }

        stale = [cid for digest, cid in existing.items() if digest not in incoming]
        added = [chunk for digest, chunk in incoming.items() if digest not in existing]

        if stale:
            conn.executemany("DELETE FROM chunks_vec WHERE chunk_id = ?", [(i,) for i in stale])
            conn.executemany("DELETE FROM chunks_fts WHERE rowid = ?", [(i,) for i in stale])
            conn.executemany("DELETE FROM chunks WHERE id = ?", [(i,) for i in stale])

        if added:
            vectors = self.embed_documents([c.content for c in added])
            for chunk, vec in zip(added, vectors):
                digest = _fingerprint(chunk)
                cur = conn.execute(
                    "INSERT INTO chunks (repo, path, section, content, content_hash)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (chunk.repo, chunk.path, chunk.section, chunk.content, digest),
                )
                cid = cur.lastrowid
                conn.execute(
                    "INSERT INTO chunks_fts (rowid, repo, path, section, content)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (cid, chunk.repo, chunk.path, chunk.section, chunk.content),
                )
                conn.execute(
                    "INSERT INTO chunks_vec (chunk_id, embedding) VALUES (?, ?)",
                    (cid, _vector_blob(vec)),
                )

        self._set_meta(
            embedding_model=self.model_name,
            indexed_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            chunk_count=conn.execute("SELECT count(*) FROM chunks").fetchone()[0],
        )
        conn.commit()

        total = int(conn.execute("SELECT count(*) FROM chunks").fetchone()[0])
        return IndexStats(
            total=total,
            added=len(added),
            removed=len(stale),
            unchanged=total - len(added),
            elapsed_s=round(time.time() - t0, 2),
        )

    # -- reading -----------------------------------------------------------
    def search(self, query: str, top_k: int = 5, candidates: int = CANDIDATES) -> list[SearchHit]:
        """Hybrid retrieval: vector + BM25, fused with RRF (k=60)."""
        assert self.conn is not None, "call open() first"
        q = (query or "").strip()
        if not q:
            return []
        conn = self.conn

        qvec = _vector_blob(self.embed_query(q))
        vec_rows = conn.execute(
            "SELECT chunk_id, distance FROM chunks_vec"
            " WHERE embedding MATCH ? ORDER BY distance LIMIT ?",
            (qvec, candidates),
        ).fetchall()
        vector_rank = {int(r["chunk_id"]): i + 1 for i, r in enumerate(vec_rows)}

        fts_rows: list[sqlite3.Row] = []
        match = fts_query(q)
        if match:
            try:
                fts_rows = conn.execute(
                    "SELECT rowid AS chunk_id FROM chunks_fts"
                    " WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?",
                    (match, candidates),
                ).fetchall()
            except sqlite3.OperationalError:
                fts_rows = []
        keyword_rank = {int(r["chunk_id"]): i + 1 for i, r in enumerate(fts_rows)}

        scores: dict[int, float] = {}
        for cid, rank in vector_rank.items():
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
        for cid, rank in keyword_rank.items():
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)

        if not scores:
            return []
        best = sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]
        ids = [cid for cid, _ in best]
        placeholders = ",".join("?" * len(ids))
        rows = {
            int(r["id"]): r
            for r in conn.execute(
                f"SELECT id, repo, path, section, content FROM chunks WHERE id IN ({placeholders})",
                ids,
            )
        }
        hits: list[SearchHit] = []
        for cid, score in best:
            row = rows.get(cid)
            if row is None:
                continue
            hits.append(
                SearchHit(
                    chunk_id=cid,
                    repo=row["repo"],
                    path=row["path"],
                    section=row["section"],
                    content=row["content"],
                    score=round(score, 6),
                    vector_rank=vector_rank.get(cid),
                    keyword_rank=keyword_rank.get(cid),
                )
            )
        return hits

    def stats(self) -> dict[str, str]:
        """Return the ``meta`` table as a plain dict."""
        assert self.conn is not None, "call open() first"
        return {r["key"]: r["value"] for r in self.conn.execute("SELECT key, value FROM meta")}

    def _set_meta(self, **kv) -> None:
        assert self.conn is not None
        self.conn.executemany(
            "INSERT INTO meta (key, value) VALUES (?, ?)"
            " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            [(k, str(v)) for k, v in kv.items()],
        )


def _fingerprint(chunk: Chunk) -> str:
    """Stable digest covering provenance *and* text (safe against duplicates)."""
    return sha256(f"{chunk.repo}\x00{chunk.path}\x00{chunk.section}\x00{chunk.content}")


def _ensure_schema(conn: sqlite3.Connection, dim: int) -> None:
    conn.executescript(
        f"""
        CREATE TABLE IF NOT EXISTS chunks (
            id           INTEGER PRIMARY KEY,
            repo         TEXT NOT NULL,
            path         TEXT NOT NULL,
            section      TEXT NOT NULL DEFAULT '',
            content      TEXT NOT NULL,
            content_hash TEXT NOT NULL UNIQUE
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(repo, path);

        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            repo, path, section, content,
            tokenize='unicode61 remove_diacritics 2'
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
            chunk_id INTEGER PRIMARY KEY,
            embedding float[{dim}] distance_metric=cosine
        );

        CREATE TABLE IF NOT EXISTS meta (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )


def _register_e5_small() -> None:
    """Register the Xenova ONNX export of multilingual-e5-small (idempotent)."""
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType

    try:
        TextEmbedding.add_custom_model(
            model=EMBEDDING_MODEL,
            pooling=PoolingType.MEAN,
            normalization=True,
            sources=ModelSource(hf="Xenova/multilingual-e5-small"),
            dim=EMBEDDING_DIM,
            model_file="onnx/model_quantized.onnx",
            additional_files=[
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
            ],
            description="multilingual-e5-small (Xenova ONNX, quantized)",
            license="mit",
            size_in_gb=0.12,
        )
    except ValueError:
        # Already registered in this process.
        pass


def open_index(
    db_path: Path = DB_PATH,
    *,
    model_name: str = EMBEDDING_MODEL,
    cache_dir: Path = EMBEDDING_CACHE_DIR,
    threads: int = ONNX_THREADS,
) -> HybridIndex:
    """Convenience constructor that opens the index immediately."""
    return HybridIndex(
        db_path,
        model_name=model_name,
        cache_dir=cache_dir,
        threads=threads,
    ).open()
