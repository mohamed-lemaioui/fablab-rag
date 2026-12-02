import unittest
from rag.chunker import split_markdown, sha256


class ChunkerTests(unittest.TestCase):
    def test_provenance(self):
        chunks = split_markdown("# Inventory\n\nDemo switch at 192.0.2.10", repo="demo-network", path="docs/switch.md")
        self.assertTrue(chunks)
        self.assertEqual(chunks[0].source, "demo-network/docs/switch.md")
        self.assertEqual(chunks[0].content_hash, sha256(chunks[0].content))

    def test_table_atomic(self):
        table = "| Device | IP |\n|---|---|\n| Demo | 192.0.2.10 |"
        chunks = split_markdown("# Inventory\n" + "x" * 1700 + "\n" + table)
        self.assertTrue(any(table in chunk.content for chunk in chunks))

    def test_fence_atomic(self):
        fence = "```sh\n" + "echo demo\n" * 220 + "```"
        chunks = split_markdown("# Procedure\n" + fence)
        self.assertTrue(any(fence in chunk.content for chunk in chunks))

    def test_empty_document(self):
        self.assertEqual(split_markdown(""), [])
