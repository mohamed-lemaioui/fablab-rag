"""``rich``-based command line interface for fablab-rag.

Commands
--------
``sync``        : mirror Forgejo documentation repositories (read-only) and reindex.
``ask <text>``  : answer a single question with citations.
``interactive`` : REPL-style question loop (single-turn answers).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from rag import chunker as chunker_mod
from rag import index as index_mod
from rag import query as query_mod
from rag import sync as sync_mod

DEFAULT_CONFIG = Path("/etc/fablab-rag/config.toml")
console = Console()

STATUS_STYLE = {
    "cloned": "bold green",
    "updated": "bold cyan",
    "unchanged": "dim",
    "error": "bold red",
}


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="fablab-rag",
        description="Local hybrid RAG assistant for FabLab infrastructure docs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sync = sub.add_parser("sync", help="Mirror Forgejo docs (read-only) and reindex.")
    p_sync.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Path to config.toml (default: {DEFAULT_CONFIG})",
    )
    p_sync.add_argument(
        "--force-reindex",
        action="store_true",
        help="Reindex even when no repository changed.",
    )

    ask = sub.add_parser("ask", help="Ask a single question.")
    ask.add_argument("question", help="The question to answer.")
    ask.add_argument("--top-k", type=int, default=None, help="Number of chunks to retrieve.")
    ask.add_argument(
        "--show-sources",
        action="store_true",
        help="Show retrieved chunks and their RRF scores.",
    )
    ask.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable token streaming (single blocking call).",
    )
    ask.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help=argparse.SUPPRESS)

    inter = sub.add_parser("interactive", help="Start an interactive Q&A session.")
    inter.add_argument("--top-k", type=int, default=None, help="Number of chunks to retrieve.")
    inter.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help=argparse.SUPPRESS)
    return parser


def reindex(cfg: sync_mod.Config) -> int:
    """Chunk the local checkouts and reconcile the hybrid index."""
    t0 = __import__("time").time()
    with console.status("[bold]Chunking Markdown…[/]", spinner="dots"):
        chunks = chunker_mod.chunk_repos(cfg.repos_dir, cfg.repos)
    if not chunks:
        console.print("[yellow]Aucun chunk produit — rien à indexer.[/]")
        return 1

    n_docs = len({(c.repo, c.path) for c in chunks})
    console.print(
        f"[bold]Indexing[/] {len(chunks)} chunks from {n_docs} files "
        f"([cyan]{cfg.embedding_model}[/], db={cfg.db_path})"
    )
    with console.status("[bold]Embedding + writing index…[/]", spinner="dots"):
        with index_mod.open_index(
            cfg.db_path,
            model_name=cfg.embedding_model,
            cache_dir=cfg.embedding_cache_dir,
        ) as idx:
            stats = idx.index_chunks(chunks)

    size_kb = cfg.db_path.stat().st_size / 1024 if cfg.db_path.exists() else 0
    console.print(
        f"[bold green]Index ready:[/] {stats.total} chunks "
        f"(+{stats.added} new, -{stats.removed} removed, {stats.unchanged} unchanged) "
        f"in {stats.elapsed_s:.1f}s · db {size_kb:.0f} Ko · total {__import__('time').time() - t0:.1f}s"
    )
    return 0


def cmd_sync(config_path: Path, force_reindex: bool = False) -> int:
    """Handle ``fablab-rag sync``: clone/update repositories, then reindex."""
    try:
        cfg = sync_mod.load_config(config_path)
    except (OSError, ValueError) as exc:
        console.print(f"[bold red]Configuration error:[/] {exc}")
        return 2

    console.print(
        f"[bold]Syncing[/] {len(cfg.repos)} repositor{'y' if len(cfg.repos) == 1 else 'ies'}"
        f" from [cyan]{cfg.forgejo_ssh_base}[/] → [cyan]{cfg.repos_dir}[/]"
    )

    results = sync_mod.sync_all(cfg)

    table = Table(title="Forgejo sync (read-only, shallow)", show_lines=False)
    table.add_column("Repository", style="bold")
    table.add_column("Status")
    table.add_column("HEAD", style="magenta")
    table.add_column("Detail", overflow="fold")

    for res in results:
        table.add_row(
            res.name,
            f"[{STATUS_STYLE.get(res.status, '')}]{res.status}[/]",
            res.commit or "-",
            res.detail or "-",
        )
    console.print(table)

    failed = [r for r in results if not r.ok]
    changed = [r for r in results if r.changed and r.ok]
    console.print(
        f"[bold]Summary:[/] {len(changed)} changed, "
        f"{len(results) - len(changed) - len(failed)} unchanged, {len(failed)} error(s)"
    )

    needs_index = force_reindex or bool(changed) or not cfg.db_path.exists()
    if needs_index:
        if reindex(cfg) != 0:
            return 1
    else:
        console.print("[dim]Index à jour — aucun dépôt modifié.[/]")

    return 1 if failed else 0


def _show_sources_table(res: query_mod.QueryResult) -> None:
    """Detailed view of the chunks passed to the model (RRF audit trail)."""
    table = Table(title="Chunks consultés (fusion RRF, k=60)", show_lines=False)
    table.add_column("#", justify="right", style="dim")
    table.add_column("Source", style="cyan")
    table.add_column("Score", justify="right", style="bold")
    table.add_column("Rang vec/BM25", justify="center")
    table.add_column("Extrait", overflow="fold", max_width=70)

    for i, src in enumerate(res.sources, 1):
        ranks = f"{src.vector_rank or '-'} / {src.keyword_rank or '-'}"
        snippet = " ".join(src.snippet.split())
        table.add_row(str(i), f"{src.source}\n[dim]{src.section}[/]", f"{src.score:.6f}", ranks, snippet[:220])
    console.print(table)


def _print_result(res: query_mod.QueryResult, show_sources: bool = False) -> None:
    """Render an answer panel, optional chunk table, then a compact footer."""
    if show_sources and res.sources:
        _show_sources_table(res)

    border = "yellow" if res.refused else "green"
    title = "Refus explicite" if res.refused else "Réponse ancrée"
    console.print(Panel(Markdown(res.answer), title=title, border_style=border, padding=(1, 2)))
    _print_footer(res)


def _print_footer(res: query_mod.QueryResult) -> None:
    """One-line audit footer: cited sources, timings, token usage."""
    if res.cited_sources:
        cited = ", ".join(f"[cyan]{s}[/]" for s in res.cited_sources)
    elif res.refused:
        cited = "[dim]aucune (information absente)[/]"
    else:
        cited = "[dim]aucune source citée[/]"

    timing = f"{res.duration_s:.1f}s"
    if res.ttft_s:
        timing += f" · TTFT {res.ttft_s:.2f}s"

    console.print(
        f"[dim]Sources citées:[/] {cited} · "
        f"{timing} · "
        f"{res.prompt_tokens} tok prompt / {res.completion_tokens} tok génération"
    )


def _answer_streaming(
    question: str,
    cfg: sync_mod.Config,
    top_k: int | None,
    show_sources: bool,
) -> query_mod.QueryResult:
    """Retrieve, then render tokens live as the model produces them.

    Spinner while SQLite/embedding retrieval + prefill run, then a ``Live``
    panel that grows with each token. Redraws are throttled to spare CPU.
    """
    status = console.status("[bold]Recherche hybride + prefill…[/]", spinner="dots")
    live = Live(console=console, refresh_per_second=10, vertical_overflow="visible")
    buf = {"text": ""}
    state = {"live": False, "shown": 0}

    def on_token(tok: str) -> None:
        buf["text"] += tok
        if not state["live"]:
            status.stop()
            live.start()
            state["live"] = True
        # Throttle Markdown re-parsing: redraw every ~24 new chars.
        if len(buf["text"]) - state["shown"] >= 24:
            state["shown"] = len(buf["text"])
            live.update(_answer_panel(buf["text"], refused=False, streaming=True))

    try:
        res = query_mod.stream_query(
            question, config=cfg, top_k=top_k, on_token=on_token
        )
    except query_mod.QueryError:
        if state["live"]:
            live.stop()
        else:
            status.stop()
        raise

    if state["live"]:
        live.update(_answer_panel(res.answer, refused=res.refused, streaming=False))
        live.stop()
    else:  # refusal path: nothing streamed
        status.stop()
        console.print(_answer_panel(res.answer, refused=res.refused, streaming=False))

    if show_sources and res.sources:
        _show_sources_table(res)
    _print_footer(res)
    return res


def _answer_panel(text: str, refused: bool, streaming: bool) -> Panel:
    border = "yellow" if refused else "green"
    title = "Refus explicite" if refused else "Réponse ancrée"
    if streaming:
        title += " [dim](stream)…[/]"
    return Panel(Markdown(text or " "), title=title, border_style=border, padding=(1, 2))


def _load_cfg(config_path: Path) -> sync_mod.Config | None:
    try:
        return sync_mod.load_config(config_path)
    except (OSError, ValueError) as exc:
        console.print(f"[bold red]Configuration error:[/] {exc}")
        return None


def cmd_ask(
    config_path: Path,
    question: str,
    top_k: int | None,
    show_sources: bool,
    no_stream: bool = False,
) -> int:
    """Handle ``fablab-rag ask``: one grounded answer with citations."""
    cfg = _load_cfg(config_path)
    if cfg is None:
        return 2

    try:
        if no_stream:
            with console.status("[bold]Recherche hybride + génération…[/]", spinner="dots"):
                res = query_mod.answer_question(question, config=cfg, top_k=top_k)
            _print_result(res, show_sources=show_sources)
        else:
            _answer_streaming(question, cfg, top_k, show_sources)
    except query_mod.QueryError as exc:
        console.print(Panel(f"[bold red]{exc}[/]", title="Erreur", border_style="red"))
        return 1

    return 0


def cmd_interactive(config_path: Path, top_k: int | None) -> int:
    """Handle ``fablab-rag interactive``: REPL with ``/sources``, ``/topk``, ``/quit``."""
    cfg = _load_cfg(config_path)
    if cfg is None:
        return 2

    show_sources = False
    session_top_k = top_k
    console.print(
        "[bold]fablab-rag[/] — session interactive. "
        "[dim]/sources bascule le détail des chunks, /topk <n> ajuste la recherche, "
        "/quit pour sortir.[/]"
    )

    while True:
        try:
            question = console.input("[bold cyan]Question > [/]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break

        if not question:
            continue
        if question in ("/quit", "/exit"):
            break
        if question == "/sources":
            show_sources = not show_sources
            console.print(f"[dim]Détail des sources: {'activé' if show_sources else 'désactivé'}.[/]")
            continue
        if question.startswith("/topk"):
            parts = question.split()
            if len(parts) == 1:
                eff = session_top_k or cfg.top_k
                console.print(f"[dim]top_k actuel: {eff} (config: {cfg.top_k}).[/]")
                continue
            try:
                new_k = int(parts[1])
            except ValueError:
                new_k = 0
            if new_k < 1:
                console.print("[yellow]Usage: /topk <n> (n ≥ 1).[/]")
                continue
            session_top_k = new_k
            console.print(f"[dim]top_k = {session_top_k} pour la suite de la session.[/]")
            continue

        try:
            _answer_streaming(question, cfg, session_top_k, show_sources)
        except query_mod.QueryError as exc:
            console.print(Panel(f"[bold red]{exc}[/]", title="Erreur", border_style="red"))
            continue

    console.print("[dim]Session terminée.[/]")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    if args.command == "sync":
        return cmd_sync(args.config, args.force_reindex)
    if args.command == "ask":
        return cmd_ask(
            args.config, args.question, args.top_k, args.show_sources, args.no_stream
        )
    if args.command == "interactive":
        return cmd_interactive(args.config, args.top_k)
    raise NotImplementedError(f"Unknown command `{args.command}`")


if __name__ == "__main__":
    raise SystemExit(main())
