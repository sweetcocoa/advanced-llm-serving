"""Read committed chapter-source history, including file renames, for static pages."""

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import subprocess


KST = timezone(timedelta(hours=9))
SOURCE_LABELS = {
    "README.md": "본문",
    "contract.md": "학습 계약",
    "updates.md": "기술 업데이트",
    "quiz.md": "복습 문제",
}


@dataclass
class HistoryEntry:
    commit: str
    committed_at: datetime
    subject: str
    files: set[str] = field(default_factory=set)

    @property
    def date(self):
        return self.committed_at.date().isoformat()


@dataclass
class ChapterHistory:
    entries: list[HistoryEntry] = field(default_factory=list)
    repository_url: str = ""
    available: bool = False
    shallow: bool = False

    @property
    def last_edited_at(self):
        return self.entries[0].date if self.entries else ""


def git_output(repo_root, *args):
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return result.stdout


def github_repository_url(remote):
    if not remote:
        return ""
    match = re.fullmatch(r"(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)([\w.-]+/[\w.-]+?)(?:\.git)?\s*", remote)
    return f"https://github.com/{match[1]}" if match else ""


def file_history(repo_root, path, label, entries):
    relative_path = path.relative_to(repo_root).as_posix()
    result = git_output(
        repo_root, "log", "--follow", "--find-renames", "--diff-filter=AMR", "--name-status",
        "--format=%x1e%H%x1f%cI%x1f%s", "--", relative_path,
    )
    if result is None:
        return
    for record in result.split("\x1e"):
        if not record.strip():
            continue
        header, *statuses = record.strip().splitlines()
        parts = header.split("\x1f", 2)
        if len(parts) != 3:
            continue
        # A byte-for-byte rename changes the route, but not the source content.
        changed = any(re.match(r"(?:[AM]|R(?!100)\d+)\t", status) for status in statuses)
        if not changed:
            continue
        commit, date, subject = parts
        if commit not in entries:
            entries[commit] = HistoryEntry(commit, datetime.fromisoformat(date).astimezone(KST), subject)
        entries[commit].files.add(label)


def read_chapter_history(repo_root: Path, source_dir: Path, *, repository_url: str, available: bool, shallow: bool):
    history = ChapterHistory(repository_url=repository_url, available=available, shallow=shallow)
    if not available:
        return history

    entries = {}
    for filename, label in SOURCE_LABELS.items():
        file_history(repo_root, source_dir / filename, label, entries)
    assets = source_dir / "assets"
    # Include committed sources and figures, without counting working-tree mtimes.
    if assets.is_dir():
        for path in sorted(assets.rglob("*")):
            if path.is_file():
                file_history(repo_root, path, "이미지·출처", entries)
    history.entries = sorted(entries.values(), key=lambda entry: (entry.committed_at, entry.commit), reverse=True)
    return history


def repository_history_context(repo_root):
    top_level = git_output(repo_root, "rev-parse", "--show-toplevel")
    available = bool(top_level and Path(top_level.strip()).resolve() == repo_root.resolve() and git_output(repo_root, "rev-parse", "--verify", "HEAD"))
    shallow = git_output(repo_root, "rev-parse", "--is-shallow-repository") == "true\n" if available else False
    remote = git_output(repo_root, "config", "--get", "remote.origin.url") if available else None
    return {"available": available, "shallow": shallow, "repository_url": github_repository_url(remote)}
