import json
import sys
import tempfile
import unittest
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_github_pages import COURSE_ROOT, DOCS_ROOT, MarkdownRenderer, load_modules, render_chapter_page, root_prefix
from chapter_navigation import ChapterNavigation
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

    def test_chapter_navigation_uses_the_same_graph_and_preserves_anchors(self):
        _, _, modules = load_modules()
        graph = build_graph(modules, DOCS_ROOT, COURSE_ROOT / "related-chapters.json")

        class ChapterHTML(HTMLParser):
            def __init__(self, source):
                super().__init__()
                self.ids = []
                self.chapter_links = []
                self.previews = []
                self.toc_links = []
                self.feed(source)

            def handle_starttag(self, tag, attrs):
                attrs = dict(attrs)
                if "id" in attrs:
                    self.ids.append(attrs["id"])
                if tag == "a" and "data-chapter-node" in attrs:
                    self.chapter_links.append(attrs)
                if tag == "a" and "data-concept-title" in attrs:
                    self.previews.append(attrs)
                if tag == "a" and "toc-link" in attrs.get("class", "").split():
                    self.toc_links.append(attrs["href"][1:])

        for chapter in (chapter for module in modules for chapter in module.chapters):
            with self.subTest(chapter=chapter.progress_id):
                parsed = ChapterHTML(render_chapter_page(chapter, modules, graph))
                current_id = f"chapter:{chapter.progress_id}"
                expected = Counter()
                for edge in graph["edges"]:
                    if edge["kind"] == "requires" and edge["target"] == current_id:
                        expected[("prerequisites", edge["source"].removeprefix("chapter:"))] += 3
                    elif edge["kind"] == "requires" and edge["source"] == current_id:
                        expected[("next", edge["target"].removeprefix("chapter:"))] += 3
                    elif edge["kind"] == "related" and current_id in (edge["source"], edge["target"]):
                        other = edge["target"] if edge["source"] == current_id else edge["source"]
                        expected[("related", other.removeprefix("chapter:"))] += 3
                actual = Counter((link["data-relation-group"], link["data-chapter-node"]) for link in parsed.chapter_links)
                self.assertEqual(actual, expected)
                for link in parsed.chapter_links:
                    target = f'chapter:{link["data-chapter-node"]}'
                    required = {edge["source"].removeprefix("chapter:") for edge in graph["edges"] if edge["kind"] == "requires" and edge["target"] == target}
                    self.assertEqual(set(json.loads(link["data-required"])), required)
                self.assertTrue(parsed.previews)
                self.assertEqual(len(parsed.ids), len(set(parsed.ids)))
                self.assertTrue(set(parsed.toc_links) <= set(parsed.ids))

    def test_concept_links_leave_markdown_code_math_and_sources_untouched(self):
        _, _, modules = load_modules()
        graph = build_graph(modules, DOCS_ROOT, COURSE_ROOT / "related-chapters.json")
        chapter = next(chapter for module in modules for chapter in module.chapters if chapter.progress_id == "kv-cache-and-paged-attention")
        navigation = ChapterNavigation(graph, chapter.progress_id, root_prefix(chapter.output_dir))
        renderer = MarkdownRenderer(navigation=navigation)
        content, _ = renderer.render("`GQA` and $GQA$\n\nGQA and GQA again.\n\n## 출처\n\nFlashAttention is a source.")
        self.assertIn("<code>GQA</code> and $GQA$", content)
        self.assertEqual(content.count("data-concept-title="), 1)
        self.assertIn(">GQA</a> and GQA again.", content)
        self.assertIn("<p>FlashAttention is a source.</p>", content)

    def test_math_delimiters_preserve_inline_text_and_display_equations(self):
        renderer = MarkdownRenderer()
        content, _ = renderer.render(
            "여기서 $p$는 stage 수, $m$은 microbatch 수다.\n\n"
            r"\(x_i * x_j > 0\) 그리고 **$a_b$**."
            "\n\n"
            r"\["
            "\n"
            r"\sum_i x_i"
            "\n"
            r"\]"
            "\n\n[Context parallelism](../chapter/README.md#context-parallelism)"
        )
        self.assertIn("<p>여기서 $p$는 stage 수, $m$은 microbatch 수다.</p>", content)
        self.assertIn(r"\(x_i * x_j &gt; 0\)", content)
        self.assertIn("<strong>$a_b$</strong>", content)
        self.assertIn('<div class="math-block">$$\n' + r"\sum_i x_i" + '\n$$</div>', content)
        self.assertIn('href="../chapter/#context-parallelism"', content)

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
