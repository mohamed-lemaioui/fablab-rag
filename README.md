# FabLab RAG

**CPU-only, local hybrid retrieval-augmented generation for infrastructure documentation.**

A Python CLI built to query distributed Markdown documentation without a hosted inference API. Developed as an applied infrastructure and AI engineering project with Hermes AI Engineer as an AI-assisted development tool. The public edition contains sanitized application code and fictional examples, not the original infrastructure corpus or its Git history.

## Architecture

```mermaid
flowchart LR
    G[Approved Git repositories] --> S[Read-only SSH sync]
    S --> C[Markdown chunker]
    C --> V[SQLite / sqlite-vec]
    C --> F[SQLite / FTS5]
    Q[CLI question] --> V
    Q --> F
    V --> R[Reciprocal Rank Fusion]
    F --> R
    R --> P[Bounded context + source paths]
    P --> L[Local llama.cpp]
    L --> A[French answer + citations + metrics]
```

- Python 3.13, Rich CLI, HTTPX SSE streaming.
- Multilingual E5-small, quantized ONNX, 384 dimensions, two embedding threads.
- SQLite with FTS5 BM25 and sqlite-vec cosine similarity; RRF k=60.
- SHA-256 incremental indexing, heading-aware Markdown chunking.
- Qwen2.5-7B-Instruct Q4_K_M with llama.cpp on CPU.
- Dedicated SSH deploy credentials, strict host-key checking and connection multiplexing.
- Single-turn answers, including in interactive mode. French response prompt with source citations and explicit refusal instructions.

## Case study

The original lab used an Intel Core i5-6500 (four physical cores, no SMT or GPU), a Debian 13 Proxmox LXC with approximately 22 GB RAM, and four internal documentation repositories. The initial evaluation reported 37 Markdown files and 57 chunks; the subsequent read-only audit on 2026-12-02 found 58 chunks across four repositories. The original source documents are deliberately excluded.

A 30B model was replaced by a quantized 7B model. CPU prefill and generation initially exceeded the 120-second HTTP timeout. The deployed settings were increased to 300 seconds, with a 300-token output limit and temperature 0.1. A retrieval-budget regression excluded a relevant third-ranked chunk, causing a false refusal; the resulting configuration uses top_k=3 and max_context_chars=4200. Streaming and KV-cache reuse improved perceived latency.

## Quick start

Prerequisites: Linux, Python 3.11+ (3.13 tested in the original deployment), Git, OpenSSH, SQLite with extension loading and FTS5, and a compatible llama.cpp server. Initial package and model acquisition requires access to the relevant repositories or pre-provisioned artifacts.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
# Optional: install the direct dependency versions observed in the deployment.
# pip install -r requirements-observed.txt
cp examples/config.example.toml config.toml
```

Edit config.toml with your own approved Git host, read-only key, independently verified known_hosts file, and writable storage paths. Never publish your actual configuration or key material. The example uses a reserved fictional hostname and will not connect until configured. To try the sample corpus, create a Git repository named demo-network on your own test Git server using the Markdown under examples/demo-network, then grant your deploy key read-only access.

Start a local llama.cpp server using a separately obtained compatible GGUF model:

```bash
llama-server --model /path/to/model.gguf --host 127.0.0.1 --port 8080 \
  --ctx-size 8192 --threads 4 --threads-batch 4 --parallel 1 \
  --jinja --flash-attn on --cache-reuse 256 --no-webui
```

Adjust flags to your llama.cpp build and hardware. Provision the embedding model cache before disconnecting external connectivity.

```bash
fablab-rag sync --config config.toml
fablab-rag ask 'Quelle est l’adresse du switch de démonstration ?' --config config.toml --show-sources
fablab-rag interactive --config config.toml
```

Interactive commands: /sources, /topk 3, /quit. Use --no-stream for a blocking response. Use sync --force-reindex to rebuild the index when required. Only point repos_dir at disposable mirrors: sync may force-checkout/reset these local clones.

## Benchmarks

Historical observations supplied by the Hermes project recap, not independently rerun during the public export:

| Scenario | TTFT | Total latency |
|---|---:|---:|
| Cold, approximately 1,500 prompt tokens | ~27 s | ~38 s |
| Warm KV cache | 0.21–0.23 s | 11.8–12.7 s |
| Medium question, approximately 811 prompt tokens | 2.81 s | 22.5 s |

Reported generation throughput: approximately 4.5 tokens/s. TTFT measures the streaming HTTP request until first content; total time includes retrieval. These are illustrative individual runs, not a statistically controlled benchmark or a performance guarantee. See docs/evaluation.md for the test protocol and limitations.

## Deployment and boundaries

The systemd examples under deploy/systemd use a dedicated unprivileged service account, unlike the original root-based sync deployment. Create the account and its writable state directory; install the application and configuration under the documented paths; grant the account read access to the deploy key and known_hosts. Review the unit before enabling it with systemctl enable --now fablab-rag-sync.timer. These public templates have not been deployed to the original lab.

Runtime inference is local by default. Git sync needs access to the configured Git host; model downloads may require Internet access at initial provisioning. Strict offline operation requires preloaded models and an egress policy. The citation/refusal instructions are prompt-based and are not a formal hallucination guarantee. Retrieved content is untrusted; do not expose the service to unauthorized users.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Roadmap

Improve French lexical retrieval (OR and stop-word filtering), source attribution validation, context packing, offline model provisioning, shell-script indexing, HTTP API and smaller CPU-friendly models. Add a controlled repeatable benchmark suite.

## Authorship and publication scope

AI-assisted engineering using Hermes AI Engineer; deployment, review and portfolio publication are separate activities. No internal documents, production configuration, credentials, private logs, databases, model weights or original Git history are included. Third-party dependencies and models retain their own licenses. No open-source license is asserted for this snapshot pending confirmation of redistribution rights.
