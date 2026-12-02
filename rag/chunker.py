"""Markdown-aware document splitter.

Responsibility
--------------
Split Markdown documents along heading boundaries (``#`` … ``####``) while
guaranteeing that:

* fenced code blocks (``` ... ```) are never cut mid-block,
* Markdown tables (contiguous lines starting with ``|``) stay atomic, and
* each chunk carries its heading breadcrumb plus a short source prefix used as
  context for retrieval (``[Source: repo/path | Section: breadcrumb]``).

Chunks are typed as :class:`Chunk` and hashed (SHA-256) so the index can skip
unchanged content on incremental updates.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

MIN_CHARS = 1200
MAX_CHARS = 1800
HEADING_RE = re.compile(r"^(#{1,4})\s+(.*?)\s*#*\s*$")

SOURCE_PREFIX = "[Source: {repo}/{path} | Section: {section}]"


@dataclass(frozen=True)
class Chunk:
    """One retrievable unit of a Markdown document."""

    repo: str
    path: str
    section: str
    content: str
    content_hash: str

    @property
    def source(self) -> str:
        """``repo/path`` — stable human-readable locator."""
        return f"{self.repo}/{self.path}"

    @property
    def prefix(self) -> str:
        """Short context prefixed to the indexed text."""
        return SOURCE_PREFIX.format(repo=self.repo, path=self.path, section=self.section or "(root)")

    @property
    def indexed_text(self) -> str:
        """Text handed to the embedder / displayed with its provenance."""
        return f"{self.prefix}\n{self.content}"


def sha256(text: str) -> str:
    """Hex digest of ``text`` (UTF-8)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def iter_markdown(repos_dir: Path, repos: list[str]) -> list[tuple[str, str, str]]:
    """Return ``(repo, relative_path, text)`` for every ``.md`` file in ``repos``."""
    out: list[tuple[str, str, str]] = []
    root = Path(repos_dir)
    for repo in repos:
        base = root / repo
        if not base.is_dir():
            continue
        for f in sorted(base.rglob("*.md")):
            if ".git" in f.parts or not f.is_file():
                continue
            try:
                out.append((repo, str(f.relative_to(base)), f.read_text(encoding="utf-8")))
            except OSError:
                continue
    return out


def _blocks(lines: list[str]) -> list[list[str]]:
    """Group lines into atomic blocks: fenced code, tables, paragraphs."""
    blocks: list[list[str]] = []
    cur: list[str] = []
    in_fence = False
    in_table = False

    def flush() -> None:
        nonlocal cur
        if cur:
            blocks.append(cur)
            cur = []

    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("```"):
            if in_fence:
                cur.append(line)
                flush()
                in_fence = False
                continue
            flush()
            in_fence = True
            in_table = False
            cur = [line]
            continue

        if in_fence:
            cur.append(line)
            continue

        is_table = stripped.startswith("|")
        if is_table:
            if not in_table:
                flush()
                in_table = True
            cur.append(line)
            continue

        if in_table:
            flush()
            in_table = False
        cur.append(line)

    if in_fence and cur:  # unterminated fence: keep as-is
        flush()
    flush()
    return blocks


def _split_section(breadcrumb: str, lines: list[str]) -> list[str]:
    """Split one section's lines into chunks of ~MIN..MAX chars, atomically."""
    blocks = _blocks(lines)
    chunks: list[str] = []
    buf: list[str] = []
    size = 0

    for blk in blocks:
        blk_text = "\n".join(blk)
        blk_len = len(blk_text) + 1
        if buf and size + blk_len > MAX_CHARS:
            chunks.append("\n".join(buf).strip())
            buf, size = [], 0
        buf.extend(blk)
        size += blk_len

        # Soft lower bound: close the chunk once we are past the target size.
        if size >= MIN_CHARS:
            chunks.append("\n".join(buf).strip())
            buf, size = [], 0

    if buf:
        tail = "\n".join(buf).strip()
        if tail:
            chunks.append(tail)
    return [c for c in chunks if c.strip() and c.strip() != breadcrumb]


def split_markdown(
    text: str,
    *,
    repo: str = "",
    path: str = "",
    max_chars: int = MAX_CHARS,
) -> list[Chunk]:
    """Split ``text`` by heading level, preserving tables and code fences."""
    lines = text.splitlines()
    sections: list[tuple[tuple[str, ...], list[str]]] = []
    stack: list[tuple[int, str]] = []
    cur: list[str] = []
    cur_parts: tuple[str, ...] = ()

    for line in lines:
        m = HEADING_RE.match(line)
        if m:
            if cur:
                sections.append((cur_parts, cur))
                cur = []
            level = len(m.group(1))
            title = m.group(2).strip()
            stack = [(lv, t) for lv, t in stack if lv < level]
            stack.append((level, title))
            cur_parts = tuple(t for _, t in stack)
            cur.append(line)
            continue
        cur.append(line)
    if cur:
        sections.append((cur_parts, cur))

    # Merge consecutive small sections so chunks land in the target size band.
    groups: list[list[tuple[tuple[str, ...], list[str]]]] = []
    for parts, sec_lines in sections:
        size = len("\n".join(sec_lines))
        if not groups:
            groups.append([(parts, sec_lines)])
            continue
        cur_size = sum(len("\n".join(ls)) for _, ls in groups[-1])
        if cur_size < MIN_CHARS or cur_size + size <= max_chars:
            groups[-1].append((parts, sec_lines))
        else:
            groups.append([(parts, sec_lines)])

    out: list[Chunk] = []
    for group in groups:
        common = group[0][0]
        for parts, _ in group[1:]:
            common = tuple(a for a, b in zip(common, parts) if a == b)
        crumb = " > ".join(common)
        body = [ln for _, ls in group for ln in ls]
        for part in _split_section(crumb, body):
            out.append(
                Chunk(
                    repo=repo,
                    path=path,
                    section=crumb,
                    content=part,
                    content_hash=sha256(part),
                )
            )
    return out


def chunk_repos(repos_dir: Path, repos: list[str]) -> list[Chunk]:
    """Chunk every ``.md`` file of the given repositories."""
    chunks: list[Chunk] = []
    for repo, rel, text in iter_markdown(repos_dir, repos):
        chunks.extend(split_markdown(text, repo=repo, path=rel))
    return chunks
