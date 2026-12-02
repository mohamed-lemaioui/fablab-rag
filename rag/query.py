"""Grounded single-turn generation over the hybrid index via local llama-server.

Pipeline
--------
1. Hybrid retrieval (``rag.index.search``: sqlite-vec + FTS5, RRF fusion).
2. Context block bounded by ``config.max_context_chars`` (chunk #1 always kept).
3. OpenAI-compatible call to ``llamacpp.service`` with a strict French system
   prompt: French only, documentation-only answers, mandatory ``repo/path.md``
   citations, explicit refusal when the excerpts do not contain the answer.
4. Typed :class:`QueryResult` with consulted sources, RRF scores, token usage
   and end-to-end latency.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable

import httpx

from rag.index import SearchHit, open_index
from rag.sync import Config, load_config

REFUSAL = "Cette information n'est pas présente dans la documentation indexée."

SYSTEM_PROMPT = f"""Tu es l'assistant documentaire interne du FabLab.

Règles strictes, sans exception :
- Réponds UNIQUEMENT en français, de manière concise et factuelle.
- Appuie-toi EXCLUSIVEMENT sur les extraits de documentation fournis ci-dessous.
- Cite systématiquement la source exacte (`repo/chemin.md`, par exemple
  `demo-network/docs/switch.md`) pour chaque information donnée.
- Si l'information demandée ne figure pas explicitement dans les extraits,
  réponds clairement : « {REFUSAL} »
  N'invente et n'extrapole jamais, même si tu penses connaître la réponse.
"""

_CITATION_RE = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+\.md")


class QueryError(RuntimeError):
    """Raised when retrieval or the LLM call cannot complete."""


@dataclass(frozen=True)
class QuerySource:
    """A retrieved chunk actually passed to the model."""

    source: str
    section: str
    score: float
    vector_rank: int | None
    keyword_rank: int | None
    snippet: str

    @classmethod
    def from_hit(cls, hit: SearchHit) -> "QuerySource":
        return cls(
            source=hit.source,
            section=hit.section,
            score=hit.score,
            vector_rank=hit.vector_rank,
            keyword_rank=hit.keyword_rank,
            snippet=hit.content.strip(),
        )


@dataclass(frozen=True)
class QueryResult:
    """A grounded answer plus everything needed to audit it."""

    question: str
    answer: str
    sources: list[QuerySource] = field(default_factory=list)
    cited_sources: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    context_chars: int = 0
    duration_s: float = 0.0
    ttft_s: float = 0.0
    refused: bool = False


def build_context(hits: list[SearchHit], max_context_chars: int) -> str:
    """Assemble numbered excerpts, always keeping chunk #1 within the budget."""
    if not hits:
        return ""

    blocks: list[str] = []
    used = 0
    for i, hit in enumerate(hits, 1):
        header = f"[{i}] Source : {hit.source}"
        if hit.section:
            header += f" — {hit.section}"
        block = f"{header}\n{hit.content.strip()}"

        if i == 1:
            # Never drop the top hit: truncate it to the remaining budget.
            room = max(0, max_context_chars - used)
            if len(block) > room:
                block = block[:room].rstrip()
            if block:
                blocks.append(block)
                used += len(block) + 2
            continue

        if used + len(block) + 2 > max_context_chars:
            break
        blocks.append(block)
        used += len(block) + 2

    return "\n\n".join(blocks)


def _call_llm(cfg: Config, messages: list[dict[str, str]]) -> tuple[str, dict[str, int]]:
    """POST to llama-server and return ``(answer, usage)``; raise QueryError."""
    payload = {
        "model": "local",
        "messages": messages,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "stream": False,
    }
    timeout = httpx.Timeout(cfg.llm_timeout, connect=10.0)
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(cfg.llm_url, json=payload)
            resp.raise_for_status()
            data = resp.json()
    except httpx.TimeoutException as exc:
        raise QueryError(
            f"llama-server n'a pas répondu en {cfg.llm_timeout:.0f}s ({exc.__class__.__name__})."
        ) from exc
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text[:300] if exc.response is not None else ""
        raise QueryError(f"llama-server HTTP {exc.response.status_code}: {detail}") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise QueryError(f"Appel LLM impossible ({cfg.llm_url}): {exc}") from exc

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise QueryError(f"Réponse LLM malformée: {str(data)[:300]}") from exc

    usage = data.get("usage") or {}
    return str(content).strip(), {
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "total_tokens": int(usage.get("total_tokens", 0)),
    }


def _stream_llm(
    cfg: Config,
    messages: list[dict[str, str]],
    on_token: Callable[[str], None] | None = None,
) -> tuple[str, dict[str, int], float]:
    """SSE streaming completion; return ``(answer, usage, ttft_s)``."""
    payload = {
        "model": "local",
        "messages": messages,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    timeout = httpx.Timeout(cfg.llm_timeout, connect=10.0, read=cfg.llm_timeout)
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    parts: list[str] = []
    ttft = 0.0
    t0 = time.perf_counter()

    try:
        with httpx.Client(timeout=timeout) as client:
            with client.stream("POST", cfg.llm_url, json=payload) as resp:
                if resp.status_code >= 400:
                    resp.read()
                    raise QueryError(
                        f"llama-server HTTP {resp.status_code}: {resp.text[:300]}"
                    )
                for line in resp.iter_lines():
                    line = line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except ValueError:
                        continue

                    u = obj.get("usage")
                    if u:
                        usage = {
                            "prompt_tokens": int(u.get("prompt_tokens", 0)),
                            "completion_tokens": int(u.get("completion_tokens", 0)),
                            "total_tokens": int(u.get("total_tokens", 0)),
                        }

                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    delta = (choices[0].get("delta") or {}).get("content")
                    if not delta:
                        continue
                    if ttft == 0.0:
                        ttft = time.perf_counter() - t0
                    parts.append(delta)
                    if on_token is not None:
                        on_token(delta)
    except QueryError:
        raise
    except httpx.TimeoutException as exc:
        raise QueryError(
            f"llama-server n'a pas répondu en {cfg.llm_timeout:.0f}s ({exc.__class__.__name__})."
        ) from exc
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text[:300] if exc.response is not None else ""
        raise QueryError(f"llama-server HTTP {exc.response.status_code}: {detail}") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise QueryError(f"Appel LLM impossible ({cfg.llm_url}): {exc}") from exc

    text = "".join(parts).strip()
    if not text:
        raise QueryError("llama-server n'a renvoyé aucun token (réponse vide).")
    return text, usage, ttft


def stream_query(
    question: str,
    *,
    config: Config | None = None,
    top_k: int | None = None,
    on_token: Callable[[str], None] | None = None,
) -> QueryResult:
    """Streaming variant of :func:`answer_question`.

    Tokens are delivered to ``on_token`` as they arrive; the returned
    :class:`QueryResult` is complete and carries ``ttft_s`` (time to first token).
    """
    cfg = config or load_config()
    hits, context, messages, t0 = _prepare(question, cfg, top_k)

    if not hits:
        return QueryResult(
            question=question.strip(),
            answer=REFUSAL,
            duration_s=time.perf_counter() - t0,
            refused=True,
        )

    text, usage, ttft = _stream_llm(cfg, messages, on_token)
    return _finalize(question.strip(), text, hits, usage, context, t0, ttft)


def _prepare(
    question: str,
    cfg: Config,
    top_k: int | None,
) -> tuple[list[SearchHit], str, list[dict[str, str]], float]:
    """Retrieve hits and build the LLM messages; return ``(hits, ctx, msgs, t0)``."""
    question = (question or "").strip()
    if not question:
        raise QueryError("Question vide.")

    k = max(1, int(top_k or cfg.top_k))
    t0 = time.perf_counter()

    try:
        with open_index(
            cfg.db_path,
            model_name=cfg.embedding_model,
            cache_dir=cfg.embedding_cache_dir,
        ) as idx:
            hits = idx.search(question, top_k=k)
    except Exception as exc:  # index/embedder failure — surface, never guess
        raise QueryError(f"Recherche hybride impossible: {exc}") from exc

    context = build_context(hits, cfg.max_context_chars) if hits else ""
    if hits:
        user_message = (
            "Extraits de documentation indexée :\n\n"
            f"{context}\n\n"
            f"Question : {question}\n\n"
            "Réponds uniquement à partir de ces extraits, en citant les sources exactes."
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]
    else:
        messages = []
    return hits, context, messages, t0


def _finalize(
    question: str,
    text: str,
    hits: list[SearchHit],
    usage: dict[str, int],
    context: str,
    t0: float,
    ttft: float,
) -> QueryResult:
    """Assemble the auditable :class:`QueryResult` from a raw completion."""
    cited: list[str] = []
    for match in _CITATION_RE.findall(text):
        if match not in cited:
            cited.append(match)

    low = text.lower()
    refused = (
        REFUSAL.lower() in low
        or "n'est pas présente dans la documentation" in low
    )

    return QueryResult(
        question=question,
        answer=text,
        sources=[QuerySource.from_hit(h) for h in hits],
        cited_sources=cited,
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        total_tokens=usage["total_tokens"],
        context_chars=len(context),
        duration_s=time.perf_counter() - t0,
        ttft_s=ttft,
        refused=refused,
    )


def answer_question(
    question: str,
    *,
    config: Config | None = None,
    top_k: int | None = None,
) -> QueryResult:
    """Full grounded pipeline (non-streaming): retrieve, generate, audit."""
    cfg = config or load_config()
    hits, context, messages, t0 = _prepare(question, cfg, top_k)

    if not hits:
        return QueryResult(
            question=question.strip(),
            answer=REFUSAL,
            duration_s=time.perf_counter() - t0,
            refused=True,
        )

    text, usage = _call_llm(cfg, messages)
    return _finalize(question.strip(), text, hits, usage, context, t0, 0.0)


# Backwards-compatible helper used by older code paths.
def answer(question: str, **kwargs) -> QueryResult:
    return answer_question(question, **kwargs)
