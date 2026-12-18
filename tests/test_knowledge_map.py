import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_github_pages import COURSE_ROOT, DOCS_ROOT, load_modules
from knowledge_map import build_graph


class KnowledgeMapTests(unittest.TestCase):
    def test_all_chapters_are_reachable_and_prerequisites_are_ordered(self):
        _, _, modules = load_modules()
        graph = build_graph(modules, DOCS_ROOT, COURSE_ROOT / "related-chapters.json")
        nodes = {node["id"]: node for node in graph["nodes"]}
        self.assertEqual(len(nodes), len(graph["nodes"]))
        self.assertEqual(
            {node["progressId"] for node in nodes.values() if node["kind"] == "chapter"},
            {chapter.progress_id for module in modules for chapter in module.chapters},
        )
        for node in nodes.values():
            if node["id"] == "root":
                continue
            seen = set()
            current = node
            while current["parent"]:
                self.assertNotIn(current["id"], seen)
                seen.add(current["id"])
                current = nodes[current["parent"]]
            self.assertEqual(current["id"], "root")
        for edge in graph["edges"]:
            a, b = nodes[edge["source"]], nodes[edge["target"]]
            if edge["kind"] == "requires":
                self.assertLess(a["level"], b["level"])
        self.assertTrue(any(edge["kind"] == "related" and nodes[edge["source"]]["track"] != nodes[edge["target"]]["track"] for edge in graph["edges"]))

    def test_invalid_prerequisite_and_cycle_fail_the_build(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            relations = root / "related.json"
            relations.write_text(json.dumps([]))
            a = SimpleNamespace(
                progress_id="a", title="A", summary="", reading_time="", updated_at="",
                prerequisites=["B"], output_dir=root / "track" / "section" / "a",
            )
            b = SimpleNamespace(
                progress_id="b", title="B", summary="", reading_time="", updated_at="",
                prerequisites=["A"], output_dir=root / "track" / "section" / "b",
            )
            section = SimpleNamespace(slug="section", title="Section", summary="", chapters=[a, b], output_dir=root / "track" / "section")
            module = SimpleNamespace(slug="track", title="Track", summary="", chapters=[a, b], sections=[section], output_dir=root / "track")
            with self.assertRaisesRegex(ValueError, "Cyclic prerequisite"):
                build_graph([module], root, relations)
            b.prerequisites = ["missing"]
            with self.assertRaisesRegex(ValueError, "Unresolved prerequisite"):
                build_graph([module], root, relations)


if __name__ == "__main__":
    unittest.main()
