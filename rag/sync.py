"""Read-only Git synchronisation from the FabLab Forgejo instance.

Responsibility
--------------
Mirror the documentation repositories from Forgejo into the local cache at
``/var/lib/fablab-rag/repos/`` using *read-only* Git operations only
(``git clone --depth 1`` / ``git fetch --depth 1``). This module never pushes,
never writes to the remote, and never modifies working trees on the server.

Design notes
------------
* Authentication is isolated per invocation through ``GIT_SSH_COMMAND``, which
  pins the dedicated deploy key, the pinned ``known_hosts`` file and
  ``StrictHostKeyChecking=yes``; no global SSH configuration is involved.
* Each configured repository maps to one shallow checkout under ``repos_dir``.
* Failures are surfaced, not swallowed: a repository that fails to fetch keeps
  its last-known-good state and is reported with status ``error``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CONFIG = Path("/etc/fablab-rag/config.toml")
DEFAULT_REPOS_DIR = Path("/var/lib/fablab-rag/repos")
DEFAULT_BRANCH = "main"
BRANCH_FALLBACKS = ("main", "master")

# Never inherited from the caller's environment.
_STRIPPED_SSH_ENV = ("GIT_SSH", "GIT_SSH_COMMAND", "GIT_SSH_VARIANT")


@dataclass(frozen=True)
class Config:
    """Parsed ``config.toml``."""

    forgejo_ssh_base: str
    ssh_key: Path
    known_hosts: Path
    repos_dir: Path
    repos: list[str] = field(default_factory=list)
    db_path: Path = Path("/var/lib/fablab-rag/index.db")
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_cache_dir: Path = Path("/var/lib/fablab-rag/models")
    # --- Generation (Phase 4) -------------------------------------------------
    llm_url: str = "http://127.0.0.1:8080/v1/chat/completions"
    llm_timeout: float = 120.0
    top_k: int = 4
    max_context_chars: int = 5500
    temperature: float = 0.1
    max_tokens: int = 400


@dataclass(frozen=True)
class RepoSpec:
    """A single documentation repository to mirror from Forgejo."""

    name: str
    url: str = ""
    branch: str = DEFAULT_BRANCH


@dataclass(frozen=True)
class RepoResult:
    """Outcome of syncing a single repository."""

    name: str
    status: str  # cloned | updated | unchanged | error
    commit: str = ""
    changed: bool = False
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status != "error"


def load_config(path: Path | str = DEFAULT_CONFIG) -> Config:
    """Read ``path`` (TOML) and return a validated :class:`Config`."""
    p = Path(path)
    with p.open("rb") as fh:
        raw = tomllib.load(fh)

    try:
        base = str(raw["forgejo_ssh_base"]).rstrip("/")
        key = Path(raw["ssh_key"])
        known = Path(raw["known_hosts"])
    except KeyError as exc:
        raise ValueError(f"{p}: missing required key {exc}") from exc

    repos_dir = Path(raw.get("repos_dir", DEFAULT_REPOS_DIR))
    repos = [str(r) for r in raw.get("repos", [])]

    if not repos:
        raise ValueError(f"{p}: 'repos' is empty; nothing to sync")
    if not key.is_file():
        raise FileNotFoundError(f"ssh_key not found: {key}")
    if not known.is_file():
        raise FileNotFoundError(f"known_hosts not found: {known}")

    return Config(
        base,
        key,
        known,
        repos_dir,
        repos,
        db_path=Path(raw.get("db_path", "/var/lib/fablab-rag/index.db")),
        embedding_model=str(raw.get("embedding_model", "intfloat/multilingual-e5-small")),
        embedding_cache_dir=Path(raw.get("embedding_cache_dir", "/var/lib/fablab-rag/models")),
        llm_url=str(raw.get("llm_url", "http://127.0.0.1:8080/v1/chat/completions")),
        llm_timeout=float(raw.get("llm_timeout", 120)),
        top_k=int(raw.get("top_k", 4)),
        max_context_chars=int(raw.get("max_context_chars", 5500)),
        temperature=float(raw.get("temperature", 0.1)),
        max_tokens=int(raw.get("max_tokens", 400)),
    )


def _git_env(cfg: Config, control_path: Path | None = None) -> dict[str, str]:
    """Environment pinning the dedicated key + known_hosts for ``git``.

    Forgejo's built-in SSH server holds every session open ~25 s before closing
    it, so all git operations of one sync run are multiplexed over a single
    connection (``ControlMaster``): one 25 s handshake instead of one per call.
    """
    env = {k: v for k, v in os.environ.items() if k not in _STRIPPED_SSH_ENV}
    ssh = (
        f"ssh -i {cfg.ssh_key}"
        f" -o UserKnownHostsFile={cfg.known_hosts}"
        " -o StrictHostKeyChecking=yes"
        " -o IdentitiesOnly=yes"
        " -o BatchMode=yes"
        " -o ConnectTimeout=15"
        " -o ServerAliveInterval=60"
    )
    if control_path is not None:
        ssh += (
            " -o ControlMaster=auto"
            f" -o ControlPath={control_path}"
            " -o ControlPersist=120"
        )
    env["GIT_SSH_COMMAND"] = ssh
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_ASKPASS"] = "/bin/false"
    return env


def _run(cmd: list[str], *, env: dict[str, str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    """Run ``cmd`` capturing output; never raises on a non-zero exit."""
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )


def _git(args: list[str], *, env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess:
    return _run(["git", *args], env=env, cwd=cwd)


def _repo_url(cfg: Config, name: str) -> str:
    return f"{cfg.forgejo_ssh_base}/{name}.git"


def _head(dest: Path, env: dict[str, str]) -> str:
    r = _git(["rev-parse", "HEAD"], env=env, cwd=dest)
    return r.stdout.strip() if r.returncode == 0 else ""


def detect_default_branch(dest: Path, env: dict[str, str]) -> str:
    """Best effort: remote HEAD symref, then origin/HEAD, then main/master."""
    r = _git(["ls-remote", "--symref", "origin", "HEAD"], env=env, cwd=dest)
    if r.returncode == 0:
        for line in r.stdout.splitlines():
            if line.startswith("ref: ") and line.endswith("\tHEAD"):
                return line[5:].split("\t", 1)[0].removeprefix("refs/heads/")

    r = _git(["symbolic-ref", "--quiet", "--short", "refs/remotes/origin/HEAD"], env=env, cwd=dest)
    if r.returncode == 0 and r.stdout.strip():
        return r.stdout.strip().removeprefix("origin/")

    for branch in BRANCH_FALLBACKS:
        r = _git(["rev-parse", "--verify", "--quiet", f"refs/remotes/origin/{branch}"], env=env, cwd=dest)
        if r.returncode == 0:
            return branch
    return DEFAULT_BRANCH


def sync_repo(spec: str | RepoSpec, cfg: Config, control_path: Path | None = None) -> RepoResult:
    """Mirror one repository into ``cfg.repos_dir`` (read-only, shallow)."""
    name = spec.name if isinstance(spec, RepoSpec) else str(spec)
    url = (spec.url if isinstance(spec, RepoSpec) and spec.url else _repo_url(cfg, name))
    dest = cfg.repos_dir / name
    env = _git_env(cfg, control_path)

    try:
        if not (dest / ".git").is_dir():
            dest.parent.mkdir(parents=True, exist_ok=True)
            r = _run(["git", "clone", "--depth", "1", url, str(dest)], env=env)
            if r.returncode != 0:
                return RepoResult(name, "error", detail=_short(r.stderr or r.stdout))
            head = _head(dest, env)
            if not head:
                return RepoResult(name, "error", detail="clone produced no commit (remote HEAD?)")
            return RepoResult(name, "cloned", commit=head[:12], changed=True)

        before = _head(dest, env)
        if not before:
            return RepoResult(name, "error", detail="HEAD unreadable; checkout is corrupt")

        branch = detect_default_branch(dest, env)
        r = _git(["fetch", "--depth", "1", "--prune", "origin"], env=env, cwd=dest)
        if r.returncode != 0:
            return RepoResult(name, "error", commit=before[:12], detail=_short(r.stderr or r.stdout))

        target = f"refs/remotes/origin/{branch}"
        if _git(["rev-parse", "--verify", "--quiet", target], env=env, cwd=dest).returncode != 0:
            _git(["remote", "set-branches", "origin", branch], env=env, cwd=dest)
            r = _git(["fetch", "--depth", "1", "origin", branch], env=env, cwd=dest)
            if r.returncode != 0:
                return RepoResult(name, "error", commit=before[:12], detail=_short(r.stderr or r.stdout))
            target = "FETCH_HEAD"

        r = _git(["checkout", "--quiet", "--force", "-B", branch, target], env=env, cwd=dest)
        if r.returncode != 0:
            r = _git(["reset", "--hard", "--quiet", target], env=env, cwd=dest)
        if r.returncode != 0:
            return RepoResult(name, "error", commit=before[:12], detail=_short(r.stderr or r.stdout))

        after = _head(dest, env) or before
        changed = after != before
        detail = branch if not changed else f"{branch} {before[:12]}→{after[:12]}"
        return RepoResult(name, "updated" if changed else "unchanged", commit=after[:12], changed=changed, detail=detail)
    except subprocess.TimeoutExpired:
        return RepoResult(name, "error", detail="git timed out after 900s")
    except OSError as exc:
        return RepoResult(name, "error", detail=str(exc))


def sync_all(cfg: Config) -> list[RepoResult]:
    """Sync every configured repository; return one result per repository.

    All repositories share one multiplexed SSH connection, and the control
    master is closed at the end of the run.
    """
    cfg.repos_dir.mkdir(parents=True, exist_ok=True)
    ctl_dir = Path(tempfile.mkdtemp(prefix="fablab-rag-ssh-"))
    control_path = ctl_dir / "m"
    try:
        return [sync_repo(name, cfg, control_path) for name in cfg.repos]
    finally:
        _close_control_master(cfg, control_path)
        shutil.rmtree(ctl_dir, ignore_errors=True)


def _close_control_master(cfg: Config, control_path: Path) -> None:
    """Ask ssh to tear down the shared (ControlMaster) connection."""
    host = cfg.forgejo_ssh_base.split(":", 1)[0]
    _run(
        [
            "ssh",
            "-o", f"ControlPath={control_path}",
            "-o", "BatchMode=yes",
            "-O", "exit",
            host,
        ],
        env={**os.environ, "SSH_ASKPASS": "/bin/false"},
    )


def _short(text: str, limit: int = 240) -> str:
    """Collapse git stderr into one informative line for the report."""
    lines = [ln.strip() for ln in (text or "").strip().splitlines() if ln.strip()]
    for marker in ("Permission denied", "Host key verification", "Could not resolve", "fatal:", "error:"):
        for line in lines:
            if marker in line:
                return line if len(line) <= limit else line[: limit - 1] + "…"
    line = lines[-1] if lines else "unknown git error"
    return line if len(line) <= limit else line[: limit - 1] + "…"
