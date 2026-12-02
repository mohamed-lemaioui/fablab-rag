"""fablab-rag: local hybrid RAG assistant for FabLab internal infrastructure docs.

Modules
-------
sync    : Read-only Git sync from the Forgejo instance into the local repo cache.
chunker : Markdown-aware splitter preserving tables and fenced code blocks.
index   : SQLite hybrid store (sqlite-vec embeddings + FTS5 full-text), SHA-256 incremental.
query   : Hybrid retrieval + single-turn grounded generation via local llama-server.
cli     : ``rich``-based command line interface (sync / ask / interactive).
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
