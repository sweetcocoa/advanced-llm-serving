#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import html
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from chapter_navigation import ChapterNavigation
from chapter_history import ChapterHistory, read_chapter_history, repository_history_context
from knowledge_map import build_graph


REPO_ROOT = Path(__file__).resolve().parents[1]
COURSE_ROOT = REPO_ROOT / "study" / "llm-serving-npu-roadmap"
DOCS_ROOT = REPO_ROOT / "docs"
STATIC_ROOT = REPO_ROOT / "site" / "static"
CHAPTER_SCHEMA_PATH = REPO_ROOT / "curriculum" / "chapter.schema.json"
LEGACY_ROUTES_PATH = COURSE_ROOT / "legacy-routes.json"
ASSET_VERSION = "20261220-review"
NUMBERED_DIR = re.compile(r"^\d{2}-")
PUBLIC_MODULE_DIR = re.compile(r"^(0[1-9]|[1-9]\d)-")
CITATION_REF = re.compile(r"\[(S|I)(\d+)\]")


@dataclass
class Heading:
    level: int
    title: str
    anchor: str


@dataclass
class Citation:
    key: str
    title: str
    publisher: str = ""
    reason: str = ""
    role: str = ""


@dataclass
class Chapter:
    module_slug: str
    module_title: str
    section_slug: str
    section_title: str
    slug: str
    progress_id: str
    title: str
    summary: str
    reading_time: str
    updated_at: str
    source_dir: Path
    output_dir: Path
    source_path: str
    quiz_path: str | None
    prerequisites: list[str] = field(default_factory=list)
    lesson_markdown: str = ""
    history: ChapterHistory = field(default_factory=ChapterHistory)
    toc: list[Heading] = field(default_factory=list)
    content_html: str = ""
    quiz_html: str = ""
    prev_title: str | None = None
    prev_output_dir: Path | None = None
    next_title: str | None = None
    next_output_dir: Path | None = None


@dataclass
class Section:
    module_slug: str
    module_title: str
    slug: str
    title: str
    summary: str
    readme_body: str
    source_dir: Path
    output_dir: Path
    chapters: list[Chapter] = field(default_factory=list)


@dataclass
class Module:
    slug: str
    title: str
    summary: str
    readme_body: str
    source_dir: Path
    output_dir: Path
    sections: list[Section] = field(default_factory=list)

    @property
    def chapters(self) -> list[Chapter]:
        return [chapter for section in self.sections for chapter in section.chapters]


def slugify(text: str) -> str:
    lowered = text.strip().lower()
    lowered = re.sub(r"<[^>]+>", "", lowered)
    lowered = re.sub(r"[`*_~\[\](){}.!?,:;\"'\\/]+", "", lowered)
    lowered = re.sub(r"\s+", "-", lowered)
    lowered = re.sub(r"-{2,}", "-", lowered)
    return lowered.strip("-") or "section"


def rel_href(from_dir: Path, target_dir: Path) -> str:
    relative = os.path.relpath(target_dir, start=from_dir).replace(os.sep, "/")
    if relative == ".":
        return "./"
    return relative.rstrip("/") + "/"


def asset_prefix(page_dir: Path) -> str:
    return os.path.relpath(DOCS_ROOT / "assets", start=page_dir).replace(os.sep, "/")


def root_prefix(page_dir: Path) -> str:
    relative = os.path.relpath(DOCS_ROOT, start=page_dir).replace(os.sep, "/")
    if relative == ".":
        return "./"
    return relative.rstrip("/") + "/"


def parse_frontmatter(text: str) -> tuple[dict[str, object], str]:
    if not text.startswith("---\n"):
        return {}, text
    lines = text.splitlines()
    end_index = None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            end_index = index
            break
    if end_index is None:
        return {}, text

    metadata: dict[str, object] = {}
    for raw_line in lines[1:end_index]:
        if not raw_line.strip() or raw_line.strip().startswith("#"):
            continue
        if ":" not in raw_line:
            continue
        key, raw_value = raw_line.split(":", 1)
        key = key.strip()
        raw_value = raw_value.strip()
        if not raw_value:
            continue
        if raw_value.startswith("[") or raw_value.startswith("{"):
            try:
                metadata[key] = ast.literal_eval(raw_value)
            except Exception:
                metadata[key] = raw_value
            continue
        if raw_value.startswith('"') or raw_value.startswith("'"):
            try:
                metadata[key] = ast.literal_eval(raw_value)
            except Exception:
                metadata[key] = raw_value.strip("\"'")
            continue
        metadata[key] = raw_value
    body = "\n".join(lines[end_index + 1 :]).lstrip()
    return metadata, body


def strip_markdown(text: str) -> str:
    arrow_placeholder = "__ARROW_RIGHT__"
    text = text.replace("->", arrow_placeholder)
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"\$\$.*?\$\$", " ", text, flags=re.S)
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[#>*_`~|-]", " ", text)
    text = text.replace(arrow_placeholder, "->")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def first_paragraph(markdown_text: str) -> str:
    blocks = re.split(r"\n\s*\n", markdown_text.strip())
    for block in blocks:
        cleaned = strip_markdown(block)
        if cleaned:
            return cleaned
    return ""


def section_summary(markdown_text: str, heading: str) -> str:
    lines = markdown_text.splitlines()
    collecting = False
    buffer: list[str] = []
    for line in lines:
        stripped = line.strip()
        if re.match(r"^##\s+", stripped):
            if collecting:
                break
            collecting = stripped == f"## {heading}"
            continue
        if collecting:
            buffer.append(line)
    return first_paragraph("\n".join(buffer))


def render_plain_inline(text: str) -> str:
    escaped = html.escape(text)
    return CITATION_REF.sub(
        lambda match: f'<sup class="citation-ref">[{match.group(1)}{match.group(2)}]</sup>',
        escaped,
    )


def rewrite_link(url: str) -> str:
    if not url or url.startswith(("http://", "https://", "mailto:", "#")):
        return url
    parts = urlsplit(url.replace("\\", "/"))
    normalized = parts.path
    if normalized.endswith("/README.md"):
        normalized = normalized[: -len("README.md")]
    elif normalized == "README.md":
        normalized = "./"
    elif normalized.endswith(".md"):
        normalized = normalized[: -3] + "/"
    return urlunsplit(parts._replace(path=normalized))


def split_table_row(line: str) -> list[str]:
    stripped = line.strip().strip("|")
    return [cell.strip() for cell in stripped.split("|")]


def is_table_divider(line: str) -> bool:
    marker = line.strip()
    if "|" not in marker or "-" not in marker:
        return False
    stripped = marker.replace("|", "").replace(":", "").replace("-", "").replace(" ", "")
    return stripped == ""


def strip_markdown_links(text: str) -> str:
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return strip_markdown(text)


def citation_anchor(key: str) -> str:
    return f"source-{key.lower()}"


def infer_citation_role(key: str, title: str, reason: str) -> str:
    haystack = f"{title} {reason}".lower()
    if key.startswith("I"):
        return "이미지 근거"
    if "최신" in reason or "release note" in haystack or "release notes" in haystack or "accessed" in haystack:
        return "최신성 근거"
    if "보조" in reason or "기준선" in reason or "맥락" in reason or "비교" in reason:
        return "보조 근거"
    if "합성" in reason or "수업용" in reason or "해석" in reason:
        return "합성 근거"
    return "핵심 근거"


def parse_citations(markdown_text: str) -> dict[str, Citation]:
    citations: dict[str, Citation] = {}
    lines = markdown_text.splitlines()
    last_image_caption = ""
    for line in lines:
        stripped = line.strip()
        image_match = re.match(r"!\[([^\]]*)\]\(", stripped)
        if image_match:
            last_image_caption = strip_markdown_links(image_match.group(1))
            continue
        caption_match = re.match(r"-\s+(?:\[I\d+\]\s+)?캡션:\s+(.+)$", stripped)
        if caption_match:
            last_image_caption = strip_markdown_links(caption_match.group(1))
        image_source_match = re.search(r"출처 번호:\s+\[(I)(\d+)\]", stripped)
        if image_source_match:
            key = f"{image_source_match.group(1)}{image_source_match.group(2)}"
            citations[key] = Citation(
                key=key,
                title=last_image_caption or f"참고 이미지 {image_source_match.group(2)}",
                publisher="참고 이미지",
                reason="이미지 출처와 사용 맥락",
                role="이미지 근거",
            )
            continue
        if not stripped.startswith("|"):
            continue
        cells = split_table_row(stripped)
        if len(cells) < 2:
            continue
        key_match = re.fullmatch(r"\[(S|I)(\d+)\]", strip_markdown_links(cells[0]))
        if not key_match:
            continue
        key = f"{key_match.group(1)}{key_match.group(2)}"
        title = strip_markdown_links(cells[1])
        publisher = strip_markdown_links(cells[2]) if len(cells) > 2 else ""
        reason = strip_markdown_links(cells[-1]) if len(cells) > 2 else ""
        citations[key] = Citation(
            key=key,
            title=title,
            publisher=publisher,
            reason=reason,
            role=infer_citation_role(key, title, reason),
        )
    return citations


class MarkdownRenderer:
    def __init__(self, citations: dict[str, Citation] | None = None, navigation: ChapterNavigation | None = None) -> None:
        self.headings: list[Heading] = []
        self._used_ids: dict[str, int] = {}
        self.citations = citations or {}
        self.navigation = navigation

    def render(self, markdown_text: str) -> tuple[str, list[Heading]]:
        lines = markdown_text.splitlines()
        chunks: list[str] = []
        index = 0
        link_concepts = True

        while index < len(lines):
            line = lines[index]
            stripped = line.strip()

            if not stripped:
                index += 1
                continue

            if stripped.startswith("```"):
                fence = stripped[:3]
                language = stripped[3:].strip()
                index += 1
                code_lines: list[str] = []
                while index < len(lines) and not lines[index].strip().startswith(fence):
                    code_lines.append(lines[index])
                    index += 1
                index += 1
                code = "\n".join(code_lines)
                if language == "mermaid":
                    code = CITATION_REF.sub(
                        lambda match: (
                            f"<sup class='citation-ref'>[{match.group(1)}{match.group(2)}]</sup>"
                        ),
                        code,
                    )
                    chunks.append(
                        "<div class=\"mermaid-wrap\">"
                        f'<pre class="mermaid">{html.escape(code)}</pre>'
                        "</div>"
                    )
                else:
                    class_name = f' class="language-{html.escape(language)}"' if language else ""
                    chunks.append(
                        f"<pre><code{class_name}>{html.escape(code)}</code></pre>"
                    )
                continue

            if stripped in ("$$", r"\["):
                closing = "$$" if stripped == "$$" else r"\]"
                index += 1
                math_lines: list[str] = []
                while index < len(lines) and lines[index].strip() != closing:
                    math_lines.append(lines[index])
                    index += 1
                index += 1
                math_content = "\n".join(math_lines)
                chunks.append(
                    '<div class="math-block">$$\n'
                    + html.escape(math_content)
                    + "\n$$</div>"
                )
                continue

            heading_match = re.match(r"^(#{1,6})\s+(.*)$", stripped)
            if heading_match:
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                if level == 2:
                    link_concepts = title not in ("출처", "참고 이미지", "참고 문헌")
                anchor = self._unique_anchor(title)
                if 2 <= level <= 3:
                    self.headings.append(Heading(level=level, title=strip_markdown(title), anchor=anchor))
                chunks.append(
                    f"<h{level} id=\"{anchor}\">{self._inline(title)}</h{level}>"
                )
                index += 1
                continue

            if re.match(r"^[-*_]{3,}$", stripped):
                chunks.append("<hr>")
                index += 1
                continue

            if stripped.startswith(">"):
                quote_lines: list[str] = []
                while index < len(lines) and lines[index].strip().startswith(">"):
                    quote_lines.append(lines[index].strip()[1:].lstrip())
                    index += 1
                quote_html, _ = MarkdownRenderer().render("\n".join(quote_lines))
                chunks.append(f"<blockquote>{quote_html}</blockquote>")
                continue

            if (
                "|" in stripped
                and index + 1 < len(lines)
                and is_table_divider(lines[index + 1])
            ):
                rows: list[list[str]] = [split_table_row(lines[index])]
                index += 2
                while index < len(lines) and "|" in lines[index]:
                    rows.append(split_table_row(lines[index]))
                    index += 1
                header_cells = "".join(f"<th>{self._inline(cell)}</th>" for cell in rows[0])
                body_rows = []
                for row in rows[1:]:
                    row_id = ""
                    citation_key = ""
                    if row:
                        key_match = re.fullmatch(r"\[(S|I)(\d+)\]", strip_markdown_links(row[0]))
                        if key_match:
                            citation_key = key_match.group(1) + key_match.group(2)
                            row_id = f' id="{citation_anchor(citation_key)}"'
                    rendered_cells = []
                    for cell_index, cell in enumerate(row):
                        rendered = self._inline(cell)
                        citation = self.citations.get(citation_key)
                        if cell_index == 0 and citation and citation.role:
                            role = html.escape(citation.role)
                            rendered += f'<span class="source-role-badge">{role}</span>'
                        rendered_cells.append(f"<td>{rendered}</td>")
                    cells = "".join(rendered_cells)
                    body_rows.append(f"<tr{row_id}>{cells}</tr>")
                chunks.append(
                    "<div class=\"table-wrap\"><table><thead><tr>"
                    + header_cells
                    + "</tr></thead><tbody>"
                    + "".join(body_rows)
                    + "</tbody></table></div>"
                )
                continue

            list_match = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", line)
            if list_match:
                kind = "ol" if list_match.group(2).endswith(".") else "ul"
                items: list[str] = []
                while index < len(lines):
                    current = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", lines[index])
                    if not current:
                        break
                    item_text = current.group(3).strip()
                    item_id = ""
                    image_source_match = re.search(r"출처 번호:\s+\[(I)(\d+)\]", item_text)
                    if image_source_match:
                        item_id = f' id="{citation_anchor(image_source_match.group(1) + image_source_match.group(2))}"'
                    checkbox = re.match(r"^\[( |x|X)\]\s+(.*)$", item_text)
                    if checkbox:
                        checked = checkbox.group(1).lower() == "x"
                        item_body = self._inline(checkbox.group(2))
                        marker = "checked" if checked else "unchecked"
                        items.append(
                            f'<li{item_id} class="task-item {marker}"><span class="task-box" aria-hidden="true"></span>{item_body}</li>'
                        )
                    else:
                        items.append(f"<li{item_id}>{self._inline(item_text, link_concepts=link_concepts)}</li>")
                    index += 1
                chunks.append(f"<{kind}>" + "".join(items) + f"</{kind}>")
                continue

            paragraph_lines = [stripped]
            index += 1
            while index < len(lines):
                candidate = lines[index].strip()
                if not candidate:
                    break
                if candidate.startswith(("```", "$$", r"\[", ">", "#")):
                    break
                if re.match(r"^[-*_]{3,}$", candidate):
                    break
                if re.match(r"^(\s*)([-*]|\d+\.)\s+", lines[index]):
                    break
                if "|" in candidate and index + 1 < len(lines) and is_table_divider(lines[index + 1]):
                    break
                paragraph_lines.append(candidate)
                index += 1
            paragraph = " ".join(paragraph_lines)
            chunks.append(f"<p>{self._inline(paragraph, link_concepts=link_concepts)}</p>")

        return "\n".join(chunks), self.headings

    def _unique_anchor(self, title: str) -> str:
        base = slugify(strip_markdown(title))
        count = self._used_ids.get(base, 0)
        self._used_ids[base] = count + 1
        if count == 0:
            return base
        return f"{base}-{count + 1}"

    def _inline(self, text: str, *, link_concepts: bool = False) -> str:
        placeholders: dict[str, str] = {}

        def reserve(value: str) -> str:
            token = f"@@TOKEN{len(placeholders)}@@"
            placeholders[token] = value
            return token

        def code_replace(match: re.Match[str]) -> str:
            code = html.escape(html.unescape(match.group(1)))
            code = CITATION_REF.sub(
                lambda citation: self._citation_html(citation.group(1), citation.group(2)),
                code,
            )
            return reserve(f"<code>{code}</code>")

        escaped = re.sub(r"`([^`]+)`", code_replace, html.escape(text))
        # Preserve TeX delimiters and contents before applying Markdown markup.
        escaped = re.sub(
            r"\\\(.+?\\\)|\\\[.+?\\\]|(?<!\\)\$\$.+?(?<!\\)\$\$|(?<![\\$])\$(?!\$)[^$\n]+?(?<!\\)\$(?!\$)",
            lambda match: reserve(match[0]), escaped,
        )

        def image_replace(match: re.Match[str]) -> str:
            alt = html.escape(match.group(1))
            src = html.escape(rewrite_link(match.group(2)))
            return reserve(f'<img src="{src}" alt="{alt}">')

        escaped = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", image_replace, escaped)

        def link_replace(match: re.Match[str]) -> str:
            label = match.group(1)
            href = html.escape(rewrite_link(match.group(2)))
            if self.navigation:
                node = self.navigation.chapter_node(href)
                if node and link_concepts:
                    return reserve(self.navigation.concept_link(node, label, href))
                if node:
                    return reserve(f'<a href="{href}" data-chapter-link>{label}</a>')
            external = " target=\"_blank\" rel=\"noreferrer\"" if href.startswith(("http://", "https://")) else ""
            return reserve(f'<a href="{href}"{external}>{label}</a>')

        escaped = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link_replace, escaped)

        def bare_url_replace(match: re.Match[str]) -> str:
            value = match.group(0)
            trailing = ""
            while value and value[-1] in ".,;":
                trailing = value[-1] + trailing
                value = value[:-1]
            href = html.escape(html.unescape(value), quote=True)
            return reserve(
                f'<a href="{href}" target="_blank" rel="noreferrer">{value}</a>'
            ) + trailing

        escaped = re.sub(r"https?://[^\s<]+", bare_url_replace, escaped)
        if link_concepts and self.navigation:
            escaped = self.navigation.link_terms(escaped, reserve)
        escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
        escaped = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", escaped)

        def citation_replace(match: re.Match[str]) -> str:
            return reserve(self._citation_html(match.group(1), match.group(2)))

        escaped = CITATION_REF.sub(citation_replace, escaped)

        for token, value in reversed(list(placeholders.items())):
            escaped = escaped.replace(token, value)
        return escaped

    def _citation_html(self, prefix: str, number: str) -> str:
        key = f"{prefix}{number}"
        citation = self.citations.get(key)
        label = f"[{key}]"
        if not citation:
            return f'<sup class="citation-ref">{label}</sup>'
        title_parts = [citation.title]
        if citation.publisher:
            title_parts.append(citation.publisher)
        if citation.role:
            title_parts.append(citation.role)
        if citation.reason:
            title_parts.append(citation.reason)
        tooltip = html.escape(" | ".join(part for part in title_parts if part), quote=True)
        aria = html.escape(f"{label} {citation.title} 출처로 이동", quote=True)
        href = f"#{citation_anchor(key)}"
        role = html.escape(citation.role or "출처", quote=True)
        title = html.escape(citation.title, quote=True)
        publisher = html.escape(citation.publisher, quote=True)
        reason = html.escape(citation.reason, quote=True)
        return (
            f'<sup class="citation-ref">'
            f'<a href="{href}" title="{tooltip}" aria-label="{aria}" data-citation-role="{role}">'
            f"{label}"
            f'<span class="citation-popover" role="tooltip">'
            f'<strong>{label} {title}</strong>'
            f'<span>{role}</span>'
            f"{f'<span>{publisher}</span>' if publisher else ''}"
            f"{f'<em>{reason}</em>' if reason else ''}"
            f"</span>"
            f"</a>"
            f"</sup>"
        )


def render_quiz(markdown_text: str) -> str:
    answer_heading = "\n## 정답 및 해설"
    if answer_heading not in markdown_text:
        html_body, _ = MarkdownRenderer().render(markdown_text)
        return html_body
    body, answer = markdown_text.split(answer_heading, 1)
    renderer = MarkdownRenderer()
    body_html, _ = renderer.render(body.strip())
    answer_html, _ = renderer.render(("## 정답 및 해설" + answer).strip())
    return (
        body_html
        + "<details class=\"answer-key\"><summary>정답 및 해설 보기</summary>"
        + answer_html
        + "</details>"
    )


def nav_markup(modules: list[Module], current_slug: str | None, page_dir: Path, chapter_id: str | None = None) -> str:
    map_href = root_prefix(page_dir)
    map_attrs = ""
    if chapter_id:
        map_href += f"?node=chapter:{html.escape(chapter_id)}"
        map_attrs = " data-map-return"
    items = [f'<a class="top-nav-link" href="{map_href}"{map_attrs}>지식 지도</a>']
    for module in modules:
        href = rel_href(page_dir, module.output_dir)
        active = " is-active" if current_slug == module.slug else ""
        items.append(
            f'<a class="top-nav-link{active}" href="{href}">{html.escape(module.title)}</a>'
        )
    return "".join(items)


def toc_markup(headings: list[Heading]) -> str:
    if not headings:
        return "<p class=\"toc-empty\">이 페이지는 별도 섹션 목차가 없습니다.</p>"
    items = []
    for heading in headings:
        indent = " sub" if heading.level == 3 else ""
        items.append(
            f'<a class="toc-link{indent}" href="#{heading.anchor}">{render_plain_inline(heading.title)}</a>'
        )
    return "".join(items)


def page_shell(
    *,
    page_title: str,
    description: str,
    body_class: str,
    modules: list[Module],
    page_dir: Path,
    current_module_slug: str | None,
    page_kind: str,
    page_id: str,
    hero: str,
    main_content: str,
    sidebar: str = "",
) -> str:
    assets = asset_prefix(page_dir)
    root = root_prefix(page_dir)
    navigation = nav_markup(modules, current_module_slug, page_dir, page_id if page_kind == "chapter" else None)
    sidebar_markup = f"<aside class=\"page-sidebar\">{sidebar}</aside>" if sidebar else ""
    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(page_title)}</title>
  <meta name="description" content="{html.escape(description)}">
  <meta name="theme-color" content="#10182a">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Noto+Sans+KR:wght@400;500;600;700&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="{assets}/style.css?v={ASSET_VERSION}">
  <link rel="stylesheet" href="{assets}/knowledge-map.css?v={ASSET_VERSION}">
</head>
<body class="{body_class}" data-page-kind="{page_kind}" data-page-id="{html.escape(page_id)}" data-root-prefix="{root}">
  <div class="reading-progress" data-reading-progress></div>
  <header class="site-header">
    <a class="brand" href="{root}">
      <span class="brand-kicker">LLM STUDY ATLAS</span>
      <strong>LLM Knowledge Atlas</strong>
    </a>
    <nav class="top-nav">{navigation}</nav>
    <div class="search-shell">
      <input type="search" placeholder="챕터, 섹션, 트랙 검색" aria-label="검색" data-global-search>
      <div class="search-results" data-search-results hidden></div>
    </div>
  </header>
  <main class="page-frame">
    {hero}
    <div class="page-layout">
      <section class="page-main content-shell">
        {main_content}
      </section>
      {sidebar_markup}
    </div>
  </main>
  <script type="module" src="{assets}/app.js?v={ASSET_VERSION}"></script>
  <script type="module">
    import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
    mermaid.initialize({{
      startOnLoad: true,
      theme: 'neutral',
      securityLevel: 'loose',
      flowchart: {{ useMaxWidth: false }},
      sequence: {{ useMaxWidth: false }},
      gantt: {{ useMaxWidth: false }}
    }});
  </script>
  <script>
    window.MathJax = {{
      tex: {{ inlineMath: [['$', '$'], ['\\\\(', '\\\\)']], displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']] }},
      svg: {{ fontCache: 'global' }}
    }};
  </script>
  <script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js" async></script>
</body>
</html>
"""

def copy_static_assets() -> None:
    target = DOCS_ROOT / "assets"
    shutil.copytree(STATIC_ROOT, target, dirs_exist_ok=True)


def copy_chapter_assets(chapter: Chapter) -> None:
    source_assets = chapter.source_dir / "assets"
    if source_assets.exists():
        shutil.copytree(source_assets, chapter.output_dir / "assets", dirs_exist_ok=True)


def ensure_docs_root() -> None:
    if DOCS_ROOT.exists():
        shutil.rmtree(DOCS_ROOT)
    DOCS_ROOT.mkdir(parents=True)


def markdown_sections(body: str) -> list[tuple[str, int, int, str]]:
    """Return level-two sections and their offsets, ignoring fenced examples."""
    headings = []
    offset = 0
    fenced = False
    for line in body.splitlines(keepends=True):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced:
            heading = re.fullmatch(r"##\s+(.+?)\s*", line.rstrip("\n"))
            if heading:
                headings.append((heading[1], offset, offset + len(line)))
        offset += len(line)
    return [
        (title, start, end, body[content_start:end].strip())
        for index, (title, start, content_start) in enumerate(headings)
        for end in [headings[index + 1][1] if index + 1 < len(headings) else len(body)]
    ]


def validate_chapter_metadata(metadata: dict, schema: dict, source_dir: Path) -> None:
    def fail(key: str) -> None:
        raise ValueError(f"Invalid chapter metadata '{key}' in {source_dir}")

    for key in schema["required"]:
        if key not in metadata:
            fail(key)
    for key, rules in schema["properties"].items():
        value = metadata[key]
        if rules["type"] == "string":
            if not isinstance(value, str) or len(value.strip()) < rules.get("minLength", 1):
                fail(key)
            if "pattern" in rules and not re.fullmatch(rules["pattern"], value):
                fail(key)
        elif rules["type"] == "array":
            if not isinstance(value, list) or len(value) < rules.get("minItems", 0):
                fail(key)
            if any(not isinstance(item, str) or not item.strip() for item in value):
                fail(key)
            item_pattern = rules["items"].get("pattern")
            if item_pattern and any(not re.fullmatch(item_pattern, item) for item in value):
                fail(key)
            if rules.get("uniqueItems") and len(value) != len(set(value)):
                fail(key)
    try:
        date.fromisoformat(metadata["reviewed_at"])
    except ValueError:
        fail("reviewed_at")


def load_chapter_content(source_dir: Path, schema: dict) -> tuple[dict, str]:
    metadata, body = parse_frontmatter((source_dir / "README.md").read_text(encoding="utf-8"))
    contract, contract_body = parse_frontmatter((source_dir / "contract.md").read_text(encoding="utf-8"))
    updates, updates_body = parse_frontmatter((source_dir / "updates.md").read_text(encoding="utf-8"))
    sections = markdown_sections(contract_body)
    contract_sections = {title: content for title, _, _, content in sections}
    if len(contract_sections) != len(sections):
        raise ValueError(f"Duplicate learning contract section in {source_dir / 'contract.md'}")
    scope = contract_sections.get("학습 범위", "")
    objectives = contract_sections.get("학습 목표", "")
    objective_items = re.findall(r"^- (.+)$", objectives, flags=re.M)
    metadata = {
        "id": contract.get("id"),
        "scope": scope,
        "objectives": objective_items,
        "title": metadata.get("title"),
        "estimated_reading_time": metadata.get("estimated_reading_time"),
        "prerequisites": metadata.get("prerequisites"),
        "reviewed_at": updates.get("reviewed_at"),
    }
    validate_chapter_metadata(metadata, schema, source_dir)

    lesson_sections = markdown_sections(body)
    goal_refs = [section for section in lesson_sections if section[0] == "학습 목표"]
    if len(goal_refs) != 1 or goal_refs[0][3] != "[학습 계약의 목표](./contract.md#학습-목표)":
        raise ValueError(f"Expected one learning objectives reference in {source_dir / 'README.md'}")
    _, start, end, _ = goal_refs[0]
    body = f"{body[:start]}## 학습 목표\n\n**학습 범위** {scope}\n\n{objectives}\n\n{body[end:]}"

    sections = markdown_sections(updates_body)
    introduction = updates_body[:sections[0][1]] if sections else updates_body
    if introduction.strip() != "# 기술 업데이트":
        raise ValueError(f"Place update content under a level-two heading in {source_dir / 'updates.md'}")
    update_blocks = {slugify(title): (title, content) for title, _, _, content in sections}
    if len(update_blocks) != len(sections):
        raise ValueError(f"Duplicate update section in {source_dir / 'updates.md'}")
    used_updates = set()
    lines = []
    fenced = False
    for line in body.splitlines(keepends=True):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        reference = re.fullmatch(r"\[기술 업데이트에서 읽기\]\(\./updates\.md#([^\n)]+)\)\s*", line) if not fenced else None
        if reference:
            anchor = reference[1]
            if anchor not in update_blocks or anchor in used_updates:
                raise ValueError(f"Unknown or repeated update section '{anchor}' in {source_dir}")
            used_updates.add(anchor)
            lines.append(update_blocks[anchor][1] + "\n")
        else:
            lines.append(line)
    body = "".join(lines)
    remaining = [f"### {title}\n\n{content}" for anchor, (title, content) in update_blocks.items() if anchor not in used_updates]
    if remaining:
        sources = next((section for section in markdown_sections(body) if section[0] == "출처"), None)
        if sources is None:
            raise ValueError(f"Missing sources section in {source_dir}")
        start = sources[1]
        body = body[:start] + "## 기술 업데이트\n\n" + "\n\n".join(remaining) + "\n\n" + body[start:]
    return metadata, body


def load_modules() -> tuple[str, str, list[Module]]:
    course_readme = (COURSE_ROOT / "README.md").read_text(encoding="utf-8")
    _, course_body = parse_frontmatter(course_readme)
    course_title_match = re.search(r"^#\s+(.+)$", course_body, flags=re.M)
    course_title = course_title_match.group(1).strip() if course_title_match else "LLM Serving + NPU"
    course_summary = first_paragraph(re.sub(r"^#\s+.+$", "", course_body, count=1, flags=re.M))

    modules: list[Module] = []
    chapter_schema = json.loads(CHAPTER_SCHEMA_PATH.read_text(encoding="utf-8"))
    for module_dir in sorted(
        path
        for path in COURSE_ROOT.iterdir()
        if path.is_dir() and (path / "README.md").exists() and PUBLIC_MODULE_DIR.match(path.name)
    ):
        readme_text = (module_dir / "README.md").read_text(encoding="utf-8")
        _, body = parse_frontmatter(readme_text)
        title_match = re.search(r"^#\s+(.+)$", body, flags=re.M)
        title = title_match.group(1).strip() if title_match else module_dir.name
        summary = first_paragraph(re.sub(r"^#\s+.+$", "", body, count=1, flags=re.M))
        module = Module(
            slug=module_dir.name,
            title=title,
            summary=summary,
            readme_body=body,
            source_dir=module_dir,
            output_dir=DOCS_ROOT / module_dir.name,
        )

        section_dirs = sorted(
            path
            for path in module_dir.iterdir()
            if path.is_dir() and (path / "README.md").exists() and NUMBERED_DIR.match(path.name)
        )
        for section_dir in section_dirs:
            section_readme = (section_dir / "README.md").read_text(encoding="utf-8")
            _, section_body = parse_frontmatter(section_readme)
            section_title_match = re.search(r"^#\s+(.+)$", section_body, flags=re.M)
            section_title = (
                section_title_match.group(1).strip()
                if section_title_match
                else section_dir.name.replace("-", " ")
            )
            section_description = first_paragraph(
                re.sub(r"^#\s+.+$", "", section_body, count=1, flags=re.M)
            )
            section = Section(
                module_slug=module.slug,
                module_title=module.title,
                slug=section_dir.name,
                title=section_title,
                summary=section_description,
                readme_body=section_body,
                source_dir=section_dir,
                output_dir=module.output_dir / section_dir.name,
            )

            chapter_dirs = sorted(
                path
                for path in section_dir.iterdir()
                if path.is_dir() and (path / "README.md").exists() and NUMBERED_DIR.match(path.name)
            )
            for chapter_dir in chapter_dirs:
                metadata, body = load_chapter_content(chapter_dir, chapter_schema)
                chapter_title = str(metadata.get("title") or chapter_dir.name.replace("-", " "))
                chapter_summary = section_summary(body, "수업 개요") or first_paragraph(
                    re.sub(r"^#\s+.+$", "", body, count=1, flags=re.M)
                )
                quiz_path = chapter_dir / "quiz.md"
                chapter = Chapter(
                    module_slug=module.slug,
                    module_title=module.title,
                    section_slug=section.slug,
                    section_title=section.title,
                    slug=chapter_dir.name,
                    progress_id=metadata["id"],
                    title=chapter_title,
                    summary=chapter_summary,
                    reading_time=str(metadata.get("estimated_reading_time", "")),
                    updated_at=metadata["reviewed_at"],
                    source_dir=chapter_dir,
                    output_dir=section.output_dir / chapter_dir.name,
                    source_path=str(chapter_dir.relative_to(REPO_ROOT)).replace(os.sep, "/"),
                    quiz_path=str(quiz_path.relative_to(REPO_ROOT)).replace(os.sep, "/") if quiz_path.exists() else None,
                    prerequisites=list(metadata.get("prerequisites", [])),
                    lesson_markdown=body,
                )
                section.chapters.append(chapter)
            module.sections.append(section)
        modules.append(module)

    progress_ids = [chapter.progress_id for module in modules for chapter in module.chapters]
    duplicate_ids = sorted({value for value in progress_ids if progress_ids.count(value) > 1})
    if duplicate_ids:
        raise ValueError(f"Duplicate chapter ids: {', '.join(duplicate_ids)}")
    return course_title, course_summary, modules


def knowledge_map_markup(scope: str, modules: list[Module], page_dir: Path) -> str:
    fallback = []
    for module in modules:
        sections = []
        for section in module.sections:
            chapters = "".join(
                f'<li><a href="{rel_href(page_dir, chapter.output_dir)}">{html.escape(chapter.title)}</a></li>'
                for chapter in section.chapters
            )
            sections.append(f'<li><a href="{rel_href(page_dir, section.output_dir)}">{html.escape(section.title)}</a><ul>{chapters}</ul></li>')
        fallback.append(f'<li><a href="{rel_href(page_dir, module.output_dir)}">{html.escape(module.title)}</a><ul>{"".join(sections)}</ul></li>')
    return f"""
    <section class="knowledge-workspace" data-knowledge-map data-scope="{html.escape(scope)}">
      <div class="map-toolbar">
        <div class="map-heading"><h1>지식 지도</h1><span data-map-progress></span></div>
        <div class="map-view-switch" role="group" aria-label="지도 보기">
          <button type="button" data-map-view="mindmap" aria-pressed="true">마인드맵</button>
          <button type="button" data-map-view="tree" aria-pressed="false">테크트리</button>
        </div>
        <label class="map-scope-label">범위 <select data-map-scope aria-label="학습 범위"></select></label>
      </div>
      <div class="map-subbar">
        <nav class="map-breadcrumb" data-map-breadcrumb aria-label="지도의 위치"></nav>
        <div class="map-legend">
          <span><i class="map-line"></i><span data-map-primary-legend>분류</span></span>
          <span><i class="map-line prerequisite"></i>선수 학습</span>
          <span><i class="map-line related"></i>연관 개념</span>
        </div>
      </div>
      <div class="map-body">
        <div class="map-viewport" data-map-viewport tabindex="0" aria-label="학습 지식 그래프">
          <div class="map-world" data-map-world></div>
        </div>
        <aside class="map-inspector" data-map-inspector aria-label="선택한 학습 주제" aria-live="polite"></aside>
      </div>
      <div class="map-bottom">
        <div class="map-domain-key"><span class="model">모델 이론</span><span class="serving">서빙 시스템</span><span class="design">종합 설계</span></div>
        <div class="map-zoom" role="group" aria-label="지도 확대 축소">
          <button type="button" data-map-zoom="out" aria-label="축소">−</button>
          <output data-map-scale>100%</output>
          <button type="button" data-map-zoom="in" aria-label="확대">+</button>
          <button type="button" data-map-zoom="fit">맞춤</button>
        </div>
      </div>
      <div data-map-fallback class="map-fallback"><h2>전체 학습 목차</h2><ul>{"".join(fallback)}</ul></div>
    </section>
    """


def render_home_page(course_title: str, course_summary: str, modules: list[Module]) -> str:
    return page_shell(
        page_title=course_title,
        description=course_summary,
        body_class="page-home page-map",
        modules=modules,
        page_dir=DOCS_ROOT,
        current_module_slug=None,
        page_kind="home",
        page_id="home",
        hero="",
        main_content=knowledge_map_markup("root", modules, DOCS_ROOT),
    )


def search_index(modules: list[Module]) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for module in modules:
        module_href = str(module.output_dir.relative_to(DOCS_ROOT)).replace(os.sep, "/") + "/"
        items.append(
            {
                "id": f"track:{module.slug}",
                "kind": "track",
                "track": module.title,
                "section": "",
                "title": module.title,
                "summary": module.summary,
                "href": module_href,
                "searchText": f"{module.title} {module.summary}".lower(),
            }
        )
        for section in module.sections:
            section_href = str(section.output_dir.relative_to(DOCS_ROOT)).replace(os.sep, "/") + "/"
            items.append(
                {
                    "id": f"section:{module.slug}/{section.slug}",
                    "kind": "section",
                    "track": module.title,
                    "section": section.title,
                    "title": section.title,
                    "summary": section.summary,
                    "href": section_href,
                    "searchText": f"{module.title} {section.title} {section.summary}".lower(),
                }
            )
            for chapter in section.chapters:
                chapter_href = str(chapter.output_dir.relative_to(DOCS_ROOT)).replace(os.sep, "/") + "/"
                items.append(
                    {
                        "id": f"chapter:{chapter.progress_id}",
                        "kind": "chapter",
                        "track": module.title,
                        "section": section.title,
                        "title": chapter.title,
                        "summary": chapter.summary,
                        "href": chapter_href,
                        "searchText": (
                            f"{module.title} {section.title} {chapter.title} {chapter.summary}".lower()
                        ),
                    }
                )
    return items


def write_legacy_redirects() -> None:
    if not LEGACY_ROUTES_PATH.exists():
        return
    routes = json.loads(LEGACY_ROUTES_PATH.read_text(encoding="utf-8"))
    for old_path, new_path in routes.items():
        old_dir = DOCS_ROOT / str(old_path).strip("/")
        new_dir = DOCS_ROOT / str(new_path).strip("/")
        target = rel_href(old_dir, new_dir)
        target_js = json.dumps(target)
        redirect = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="refresh" content="0; url={html.escape(target)}">
  <link rel="canonical" href="{html.escape(target)}">
  <title>페이지 이동</title>
</head>
<body>
  <p><a href="{html.escape(target)}">새 학습 경로로 이동</a></p>
  <script>window.location.replace({target_js} + window.location.search + window.location.hash);</script>
</body>
</html>
"""
        write_text(old_dir / "index.html", redirect)


def render_module_page(module: Module, modules: list[Module]) -> str:
    renderer = MarkdownRenderer()
    body_html, _ = renderer.render(module.readme_body)
    main = knowledge_map_markup(f"track:{module.slug}", modules, module.output_dir)
    main += f'<details class="map-overview"><summary>트랙 학습 개요</summary><article class="prose">{body_html}</article></details>'
    return page_shell(
        page_title=f"{module.title} | LLM Models + Serving Systems",
        description=module.summary,
        body_class="page-module page-map",
        modules=modules,
        page_dir=module.output_dir,
        current_module_slug=module.slug,
        page_kind="module",
        page_id=module.slug,
        hero="",
        main_content=main,
    )


def render_section_page(section: Section, modules: list[Module]) -> str:
    renderer = MarkdownRenderer()
    body_html, _ = renderer.render(section.readme_body)
    main = knowledge_map_markup(f"section:{section.module_slug}/{section.slug}", modules, section.output_dir)
    main += f'<details class="map-overview"><summary>섹션 학습 개요</summary><article class="prose">{body_html}</article></details>'
    return page_shell(
        page_title=f"{section.title} | {section.module_title}",
        description=section.summary,
        body_class="page-section page-map",
        modules=modules,
        page_dir=section.output_dir,
        current_module_slug=section.module_slug,
        page_kind="section",
        page_id=f"{section.module_slug}/{section.slug}",
        hero="",
        main_content=main,
    )


def chapter_history_markup(history: ChapterHistory) -> str:
    rows = []
    for entry in history.entries:
        subject = html.escape(entry.subject)
        short_commit = html.escape(entry.commit[:7])
        if history.repository_url:
            commit_url = f"{html.escape(history.repository_url)}/commit/{entry.commit}"
            subject = f'<a href="{commit_url}" target="_blank" rel="noreferrer">{subject} ↗</a>'
        files = " · ".join(label for label in ("본문", "학습 계약", "기술 업데이트", "복습 문제", "이미지·출처") if label in entry.files)
        rows.append(
            f'<li><time datetime="{entry.committed_at.isoformat()}">{entry.date}<small>{entry.committed_at:%H:%M} KST</small></time>'
            f'<div class="chapter-history-entry"><strong>{subject}</strong><span>{html.escape(files)} · <code>{short_commit}</code></span></div></li>'
        )
    if not history.available:
        description = "이 빌드에서는 Git 기록을 확인할 수 없습니다. 내용 기준일은 원본의 검토 날짜입니다."
    elif history.shallow:
        description = "현재 체크아웃에서 확인 가능한 Git 기록입니다. 전체 이력은 Git 기록이 포함된 빌드에서 표시됩니다."
    else:
        description = "커밋된 본문, 학습 계약, 기술 업데이트, 퀴즈 및 이미지·출처 수정 기록입니다. 내용 기준일은 원본에 기록된 검토 날짜입니다."
    contents = f'<ol class="chapter-history-list">{"".join(rows)}</ol>' if rows else '<p class="chapter-history-empty">확인 가능한 편집 기록이 없습니다.</p>'
    return f'''
    <details class="chapter-history" id="edit-history">
      <summary><span>편집 이력</span><span class="chapter-history-count">{len(rows)}건</span></summary>
      <div class="chapter-history-body"><p>{description}</p>{contents}</div>
    </details>'''


def render_chapter_page(chapter: Chapter, modules: list[Module], graph: dict) -> str:
    body = chapter.lesson_markdown
    navigation = ChapterNavigation(graph, chapter.progress_id, root_prefix(chapter.output_dir))
    renderer = MarkdownRenderer(parse_citations(body), navigation)
    content_html, headings = renderer.render(body)
    # Move the existing title anchor to the chapter header, where it remains linkable.
    title_match = re.match(r'<h1 id="([^"]+)">.*?</h1>\n?', content_html)
    title_attr = f' id="{title_match[1]}"' if title_match else ""
    if title_match:
        content_html = content_html[title_match.end():]
    chapter.content_html = content_html
    chapter.toc = headings

    quiz_html = ""
    quiz_id = "chapter-quiz"
    if chapter.quiz_path:
        quiz_text = (REPO_ROOT / chapter.quiz_path).read_text(encoding="utf-8")
        quiz_html = render_quiz(quiz_text)
        quiz_title = re.match(r'<h1 id="([^"]+)">.*?</h1>\n?', quiz_html)
        if quiz_title:
            quiz_id = quiz_title[1]
            quiz_html = quiz_html[quiz_title.end():]
        chapter.quiz_html = quiz_html

    prev_link = (
        f'<a class="pager-link" href="{rel_href(chapter.output_dir, chapter.prev_output_dir)}" data-chapter-link><span>목차상 이전</span><strong>{html.escape(chapter.prev_title or "")}</strong></a>'
        if chapter.prev_output_dir and chapter.prev_title
        else "<span class=\"pager-link is-empty\"></span>"
    )
    next_link = (
        f'<a class="pager-link" href="{rel_href(chapter.output_dir, chapter.next_output_dir)}" data-chapter-link><span>목차상 다음</span><strong>{html.escape(chapter.next_title or "")}</strong></a>'
        if chapter.next_output_dir and chapter.next_title
        else "<span class=\"pager-link is-empty\"></span>"
    )
    last_edited = chapter.history.last_edited_at
    last_edited_markup = f'<time datetime="{last_edited}">{last_edited}</time>' if last_edited else '<strong>기록 없음</strong>'

    hero = f"""
    <section class="hero chapter-hero {navigation.node_class(navigation.current)}">
      <div class="hero-copy">
        <nav class="chapter-breadcrumb" aria-label="학습 위치">
          <a href="{navigation.map_href()}" data-map-return>← 지식 지도</a>
          <a href="../../">{html.escape(chapter.module_title)}</a>
          <a href="../">{html.escape(chapter.section_title)}</a>
        </nav>
        <h1{title_attr}>{html.escape(chapter.title)}</h1>
        <div class="chapter-hero-meta">
          <span>{html.escape(chapter.reading_time or '시간 미정')}</span>
          <span>내용 기준일 <time datetime="{html.escape(chapter.updated_at)}">{html.escape(chapter.updated_at)}</time></span>
          <span>최종 편집 {last_edited_markup}</span>
          <a class="chapter-history-link" href="#edit-history" data-history-link>편집 이력 보기 ↓</a>
        </div>
      </div>
      <div class="chapter-hero-actions"><a href="#chapter-content">본문 읽기 ↓</a><button class="progress-toggle" type="button" data-progress-toggle data-progress-id="{html.escape(chapter.progress_id)}">학습 완료로 표시</button></div>
    </section>
    """
    main = f"""
    {chapter_history_markup(chapter.history)}
    {navigation.local_map()}
    <article class="content-panel surface prose" id="chapter-content" data-reading-target>
      {chapter.content_html}
    </article>
    <section class="content-panel surface quiz-panel">
      <div class="section-heading">
        <div>
          <h2 id="{quiz_id}">복습 문제</h2>
        </div>
      </div>
      <div class="prose">
        {quiz_html or '<p>이 챕터에는 별도 퀴즈가 없습니다.</p>'}
      </div>
    </section>
    {navigation.recommendations()}
    <nav class="pager" aria-label="목차 순서대로 이동">
      {prev_link}
      {next_link}
    </nav>
    """
    extra_toc = f'<a class="toc-link" href="#{quiz_id}">복습 문제</a><a class="toc-link" href="#next-learning">이어서 학습하기</a>'
    sidebar = f"""
    <div class="sidebar-panel surface chapter-sidebar" data-chapter-navigation>
      <div class="chapter-tabs" data-chapter-tabs role="tablist" aria-label="챕터 탐색">
        <button type="button" role="tab" id="tab-toc" aria-controls="panel-toc" aria-selected="true">목차</button>
        <button type="button" role="tab" id="tab-connections" aria-controls="panel-connections" aria-selected="false" tabindex="-1">지식 연결</button>
      </div>
      <div class="toc chapter-tab-panel" id="panel-toc" role="tabpanel" aria-labelledby="tab-toc" data-toc>
        {toc_markup(chapter.toc)}{extra_toc}
      </div>
      <div class="chapter-tab-panel chapter-sidebar-connections" id="panel-connections" role="tabpanel" aria-labelledby="tab-connections">
        {navigation.relation_lists()}
      </div>
    </div>
    """
    return page_shell(
        page_title=f"{chapter.title} | {chapter.module_title}",
        description=chapter.summary,
        body_class="page-chapter",
        modules=modules,
        page_dir=chapter.output_dir,
        current_module_slug=chapter.module_slug,
        page_kind="chapter",
        page_id=chapter.progress_id,
        hero=hero,
        main_content=main,
        sidebar=sidebar,
    )


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = "\n".join(line.rstrip() for line in content.splitlines())
    if content.endswith("\n"):
        normalized += "\n"
    path.write_text(normalized, encoding="utf-8")


def build_site() -> None:
    course_title, course_summary, modules = load_modules()
    flat_chapters = [chapter for module in modules for chapter in module.chapters]
    history_context = repository_history_context(REPO_ROOT)
    for chapter in flat_chapters:
        chapter.history = read_chapter_history(REPO_ROOT, chapter.source_dir, **history_context)
    graph = build_graph(modules, DOCS_ROOT, COURSE_ROOT / "related-chapters.json")
    ensure_docs_root()
    copy_static_assets()
    write_text(DOCS_ROOT / ".nojekyll", "")
    write_text(DOCS_ROOT / "knowledge-map.json", json.dumps(graph, ensure_ascii=False, indent=2) + "\n")

    for index, chapter in enumerate(flat_chapters):
        if index > 0:
            chapter.prev_title = flat_chapters[index - 1].title
            chapter.prev_output_dir = flat_chapters[index - 1].output_dir
        if index + 1 < len(flat_chapters):
            chapter.next_title = flat_chapters[index + 1].title
            chapter.next_output_dir = flat_chapters[index + 1].output_dir

    write_text(DOCS_ROOT / "index.html", render_home_page(course_title, course_summary, modules))
    write_text(
        DOCS_ROOT / "search-index.json",
        json.dumps(search_index(modules), ensure_ascii=False, indent=2) + "\n",
    )

    for module in modules:
        write_text(module.output_dir / "index.html", render_module_page(module, modules))
        for section in module.sections:
            write_text(section.output_dir / "index.html", render_section_page(section, modules))
            for chapter in section.chapters:
                copy_chapter_assets(chapter)
                write_text(chapter.output_dir / "index.html", render_chapter_page(chapter, modules, graph))
    write_legacy_redirects()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the GitHub Pages study site into docs/.")
    parser.parse_args()
    build_site()


if __name__ == "__main__":
    main()
