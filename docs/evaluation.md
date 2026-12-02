# Evaluation and known limitations

## Historical observations

The development recap reports correct answers for network inventory, VLANs, VoIP incident documentation and backup audits, plus a refusal to an undocumented Kubernetes question. The raw transcripts and source corpus are private and are not reproduced here. These are reported results, not independently reproduced benchmark claims.

## Reproduction protocol

1. Provision the synthetic Git corpus and local models, then run sync.
2. Ask the known switch IP and check the answer against demo-network/docs/switch.md.
3. Ask a question about an undocumented Kubernetes cluster; check that the model refuses rather than invents a value.
4. Repeat with --show-sources and compare retrieved chunks, citations and source text.
5. Measure cold and warm runs separately; report model/build, CPU, context size, prompt tokens, generated tokens, TTFT and wall time. Repeat at least five times and report median and range.
6. Modify one synthetic document, commit/push it to the test Git server, sync again, verify updated retrieval and unchanged-chunk accounting.

## Audit findings and limits

- Source citations are extracted from generated text, not verified against excerpts. The current source table may include retrieved chunks omitted by the context budget; it is not proof every listed chunk reached the model.
- Vector retrieval can produce candidates even for irrelevant questions. Refusal relies on the LLM prompt unless no hits exist.
- FTS5 currently combines quoted terms with implicit AND; long questions may return no lexical matches.
- Chunking has limited Markdown parsing: headings inside fences and oversized blocks need further regression coverage; the first context block may be truncated.
- Incremental indexing is driven by Git changes; a failed index update may require --force-reindex. Changing embedding models requires a deliberate rebuild.
- The original deployment was audited read-only. The public snapshot is a separate export; the synthetic examples and hardened unit templates do not imply a second production deployment.
- Offline and security properties require runtime network and access controls. No formal security audit or broad anti-hallucination guarantee is claimed.
