import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_github_pages import CHAPTER_SCHEMA_PATH, load_chapter_content, render_chapter_page, load_modules, COURSE_ROOT, DOCS_ROOT
from chapter_history import read_chapter_history, repository_history_context
from knowledge_map import build_graph


class ChapterContentTests(unittest.TestCase):
    def test_contract_and_updates_are_composed_without_changing_the_lesson_order(self):
        with tempfile.TemporaryDirectory() as temp:
            chapter = Path(temp)
            (chapter / "contract.md").write_text('''---
id: "example"
---
# 학습 계약

## 학습 범위

실행 비용을 설명한다.

## 학습 목표

- 비용을 계산한다.
''', encoding="utf-8")
            (chapter / "README.md").write_text('''---
title: "예제"
estimated_reading_time: "10 min"
prerequisites: []
---
# 예제

## 수업 개요

소개

## 학습 목표

[학습 계약의 목표](./contract.md#학습-목표)

## 실행 예제

[기술 업데이트에서 읽기](./updates.md#실행-예제)

## 출처

근거
''', encoding="utf-8")
            updates = chapter / "updates.md"
            updates.write_text('''---
reviewed_at: "2026-12-18"
---
# 기술 업데이트

## 실행 예제

최신 예제 [S1]

## 새로운 릴리스

새로운 내용 [S2]
''', encoding="utf-8")
            schema = json.loads(CHAPTER_SCHEMA_PATH.read_text(encoding="utf-8"))
            metadata, body = load_chapter_content(chapter, schema)
            self.assertEqual(metadata["id"], "example")
            self.assertEqual(metadata["reviewed_at"], "2026-12-18")
            self.assertEqual(metadata["objectives"], ["비용을 계산한다."])
            self.assertIn("**학습 범위** 실행 비용을 설명한다.", body)
            self.assertIn("## 실행 예제\n\n최신 예제 [S1]", body)
            self.assertLess(body.index("새로운 내용 [S2]"), body.index("## 출처"))
            self.assertNotIn("./updates.md", body)
            self.assertNotIn("./contract.md", body)

            updates.write_text(updates.read_text(encoding="utf-8").replace("2026-12-18", "2026-02-30"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "reviewed_at"):
                load_chapter_content(chapter, schema)

    def test_every_published_chapter_has_a_contract_and_dated_update_file(self):
        _, _, modules = load_modules()
        graph = build_graph(modules, DOCS_ROOT, COURSE_ROOT / "related-chapters.json")
        for chapter in (chapter for module in modules for chapter in module.chapters):
            with self.subTest(chapter=chapter.progress_id):
                self.assertTrue((chapter.source_dir / "contract.md").is_file())
                self.assertTrue((chapter.source_dir / "updates.md").is_file())
                self.assertIn("**학습 범위**", chapter.lesson_markdown)
                self.assertNotIn("[기술 업데이트에서 읽기]", chapter.lesson_markdown)
                rendered = render_chapter_page(chapter, modules, graph)
                self.assertIn(f'내용 기준일 <time datetime="{chapter.updated_at}">', rendered)
                self.assertIn('id="edit-history"', rendered)


class ChapterHistoryTests(unittest.TestCase):
    def test_renamed_chapter_history_groups_source_edits_and_ignores_pure_moves(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            def git(*args, env=None):
                return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True, env=env).stdout
            git("init", "-q")
            git("config", "user.name", "History test")
            git("config", "user.email", "history@example.invalid")
            git("remote", "add", "origin", "git@github.com:example/atlas.git")
            def commit(message, date):
                env = dict(os.environ, GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
                git("add", "-A")
                git("commit", "-qm", message, env=env)
                return git("rev-parse", "HEAD").strip()

            old = root / "old-chapter"
            old.mkdir()
            (old / "README.md").write_text("Original lesson\n", encoding="utf-8")
            (old / "quiz.md").write_text("Original quiz\n", encoding="utf-8")
            initial = commit("Initial lesson", "2026-01-01T12:00:00+09:00")
            git("mv", "old-chapter", "current-chapter")
            moved = commit("Move lesson", "2026-02-01T12:00:00+09:00")
            current = root / "current-chapter"
            (current / "README.md").write_text("Revised lesson\n", encoding="utf-8")
            (current / "quiz.md").write_text("Revised quiz\n", encoding="utf-8")
            latest = commit("Revise lesson and quiz", "2026-03-01T20:00:00+00:00")

            history = read_chapter_history(root, current, **repository_history_context(root))
            self.assertTrue(history.available)
            self.assertFalse(history.shallow)
            self.assertEqual(history.repository_url, "https://github.com/example/atlas")
            self.assertEqual(history.last_edited_at, "2026-03-02")
            self.assertEqual([entry.commit for entry in history.entries], [latest, initial])
            self.assertNotIn(moved, [entry.commit for entry in history.entries])
            self.assertEqual(history.entries[0].files, {"본문", "복습 문제"})

    def test_source_archive_without_git_has_explicitly_unavailable_history(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            history = read_chapter_history(root, root, **repository_history_context(root))
            self.assertFalse(history.available)
            self.assertEqual(history.last_edited_at, "")
            self.assertEqual(history.entries, [])


if __name__ == "__main__":
    unittest.main()
