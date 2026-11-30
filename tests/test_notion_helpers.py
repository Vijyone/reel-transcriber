"""Dependency-free regression tests for Notion helper functions."""
import ast
import unittest
from pathlib import Path
from unittest.mock import Mock
from typing import Optional

# Load actual helper definitions without importing the Mac-only app stack.
source = Path(__file__).resolve().parents[1] / "reel_agent.py"
tree = ast.parse(source.read_text(encoding="utf-8"))
names = {"page_has_transcript", "fetch_pending_rows", "chunk_rich_text"}
namespace = {"NotionClient": object, "Optional": Optional,
             "PROP_TRANSCRIPT": "Transcript", "NOTION_TEXT_BLOCK": 2000,
             "resolve_data_source_id": lambda n, d: "ds",
             "get_notion_title_column": lambda n, d: "Video"}
module = ast.Module(body=[node for node in tree.body
                         if isinstance(node, ast.FunctionDef) and node.name in names],
                    type_ignores=[])
exec(compile(module, str(source), "exec"), namespace)
has_transcript = namespace["page_has_transcript"]
pending = namespace["fetch_pending_rows"]
chunk = namespace["chunk_rich_text"]

def block(kind, text):
    return {"type": kind, kind: {"rich_text": [{"plain_text": text}]}}

def response(*blocks, **kw):
    return {"results": list(blocks), "has_more": False, **kw}

class TranscriptTests(unittest.TestCase):
    def setUp(self):
        self.notion = Mock()
        self.page = {"id": "p", "properties": {}}
        self.blocks = self.notion.blocks.children.list

    def test_legacy(self):
        self.page["properties"]["Transcript"] = {"rich_text": [{"plain_text": "old"}]}
        self.assertTrue(has_transcript(self.notion, self.page))
        self.blocks.assert_not_called()

    def test_body(self):
        self.blocks.return_value = response(block("heading_3", "🎙️ Transcript"),
                                            block("paragraph", "hello"))
        self.assertTrue(has_transcript(self.notion, self.page))

    def test_heading_only_not_done(self):
        self.blocks.return_value = response(block("heading_3", "🎙️ Transcript"))
        self.assertFalse(has_transcript(self.notion, self.page))

    def test_unrelated_paragraph(self):
        self.blocks.return_value = response(block("paragraph", "notes"))
        self.assertFalse(has_transcript(self.notion, self.page))

    def test_across_pages(self):
        self.blocks.side_effect = [
            {"results": [block("heading_3", "🎙️ Transcript")], "has_more": True,
             "next_cursor": "next"},
            response(block("paragraph", "hello"))]
        self.assertTrue(has_transcript(self.notion, self.page))
        self.assertEqual(self.blocks.call_args.kwargs["start_cursor"], "next")

    def test_pending_and_title_filter(self):
        old = {"id": "old", "properties": {"Transcript": {"rich_text": [{"plain_text": "done"}]}}}
        self.notion.data_sources.query.return_value = response(old, self.page)
        self.blocks.return_value = response()
        self.assertEqual(list(pending(self.notion, "db", False, "demo")), [self.page])
        self.assertEqual(self.notion.data_sources.query.call_args.kwargs["filter"],
                         {"property": "Video", "title": {"contains": "demo"}})

    def test_force_does_not_read_blocks(self):
        self.notion.data_sources.query.return_value = response(self.page)
        self.assertEqual(list(pending(self.notion, "db", True)), [self.page])
        self.blocks.assert_not_called()

    def test_utf16_chunks(self):
        value = "a" * 1999 + "😀" + "b" * 2000
        pieces = [part["text"]["content"] for part in chunk(value)]
        self.assertEqual("".join(pieces), value)
        self.assertTrue(all(len(p.encode("utf-16-le")) // 2 <= 2000 for p in pieces))

if __name__ == "__main__":
    unittest.main()
