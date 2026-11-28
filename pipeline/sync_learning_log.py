#!/usr/bin/env python3
"""Sync passed lessons from private Obsidian notes into the public data/learning-log.json.

Each lesson note (*.md directly under the Obsidian lessons dir) starts with a YAML
frontmatter block delimited by "---" lines. Fields read: lesson_id, status,
last_validated. Other fields (stage, score, next_retest, site_url, ...) are parsed
but never written: the public log only carries status and date.

status is one of: not-started, learning, pending-validation, passed. Only notes
with status "passed" become entries:

    {"version": 1, "entries": [
        {"lesson_id": "self-attention", "status": "passed", "passed_at": "2026-12-01"}
    ]}

Entries are sorted by lesson_id. If the file content would not change, it is not
rewritten (its mtime is kept) and "unchanged" is printed.

Frontmatter parser (a minimal YAML subset, standard library only):
  * "key: value" scalars, one per line; keys are [A-Za-z0-9_-]+
  * single or double quoted strings ("" escapes \\" and \\\\; '' doubles '')
  * empty value, "~" and "null" become None
  * dates: YYYY-MM-DD is kept as a string; a YAML timestamp such as
    2026-12-01T09:30:00 or "2026-12-01 09:30" is cut to its date part
  * blank lines and lines starting with "#" are skipped; a trailing " # comment"
    after an unquoted value is removed
  * anything else (lists, nested mappings, multi-line strings) is skipped
    silently, so unrelated Obsidian properties such as tags never break a sync
  Notes without a frontmatter block are skipped.

Usage:
    sync_learning_log.py [--obsidian-dir DIR] [--repo PATH] [--dry-run]

    --obsidian-dir  defaults to $LS_OBSIDIAN_LESSONS_DIR
    --repo          repo root; defaults to the current git toplevel

Exit codes:
    0  success (written, unchanged, or dry run)
    1  invalid data: a passed note without a valid last_validated date, a passed
       note without lesson_id or with a lesson_id outside [a-z0-9-], an unknown
       status, or one lesson_id in two notes (the file name is printed)
    2  usage error: no Obsidian dir, dir missing or without any *.md note (so a
       wrong folder never wipes the log), or repo root not found
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path

__version__ = "1.0.0"

STATUSES = {"not-started", "learning", "pending-validation", "passed"}
KEY_RE = re.compile(r"^([A-Za-z0-9_-]+):(?:\s+(.*)|\s*)$")
DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$")
LOG_PATH = Path("data") / "learning-log.json"


class DataError(Exception):
    pass


class UnclosedFrontmatter(ValueError):
    """An opening --- without a closing one (for example a sync conflict)."""


class NoNotes(Exception):
    """The notes dir has no *.md files (wrong folder, notes not synced yet)."""


LESSON_ID_RE = re.compile(r"[a-z0-9][a-z0-9-]*")


def _scalar(raw: str):
    raw = raw.strip()
    if raw.startswith('"'):
        end = 1
        out = []
        while end < len(raw):
            ch = raw[end]
            if ch == "\\" and end + 1 < len(raw):
                out.append(raw[end + 1])
                end += 2
                continue
            if ch == '"':
                return "".join(out)
            out.append(ch)
            end += 1
        raise ValueError("unterminated double quoted string")
    if raw.startswith("'"):
        m = re.match(r"^'((?:[^']|'')*)'", raw)
        if not m:
            raise ValueError("unterminated single quoted string")
        return m.group(1).replace("''", "'")
    raw = re.sub(r"\s+#.*$", "", raw).strip()
    if raw in ("", "~", "null", "Null", "NULL"):
        return None
    return raw


def parse_frontmatter(text: str) -> dict | None:
    """Return the frontmatter mapping, or None if the text has no frontmatter."""
    lines = text.removeprefix("\ufeff").splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    data: dict = {}
    for line in lines[1:]:
        if line.strip() in ("---", "..."):
            return data
        if not line.strip() or line.lstrip().startswith("#") or line[:1] in (" ", "\t", "-"):
            continue
        m = KEY_RE.match(line)
        if not m:
            continue
        value = m.group(2) or ""
        if value.strip()[:1] in ("[", "{", "|", ">"):
            continue
        try:
            data[m.group(1)] = _scalar(value)
        except ValueError:
            continue
    raise UnclosedFrontmatter("frontmatter has no closing --- line")


def to_date(value) -> str | None:
    if not isinstance(value, str):
        return None
    m = DATE_RE.match(value.strip())
    if not m:
        return None
    try:
        dt.date.fromisoformat(m.group(1))
    except ValueError:
        return None
    return m.group(1)


def collect(obsidian_dir: Path) -> list[dict]:
    entries: dict[str, dict] = {}
    sources: dict[str, str] = {}
    notes = sorted(obsidian_dir.glob("*.md"))
    if not notes:
        # A wrong or not-yet-synced folder must not wipe the public log.
        raise NoNotes(f"no *.md notes in {obsidian_dir.name}; refusing to rewrite the log")
    for path in notes:
        try:
            fm = parse_frontmatter(path.read_text(encoding="utf-8"))
        except UnclosedFrontmatter as exc:
            # Skipping it would silently drop a published entry.
            raise DataError(f"{path.name}: {exc}") from exc
        if fm is None:
            continue
        status = fm.get("status")
        if status is None:
            continue
        if status not in STATUSES:
            raise DataError(f"{path.name}: unknown status {status!r}")
        if status != "passed":
            continue
        lesson_id = fm.get("lesson_id")
        if not lesson_id:
            raise DataError(f"{path.name}: status is passed but lesson_id is empty")
        if not isinstance(lesson_id, str) or not LESSON_ID_RE.fullmatch(lesson_id):
            # The id is published; free text from a private note must never reach the public log.
            raise DataError(f"{path.name}: lesson_id must match [a-z0-9][a-z0-9-]*")
        passed_at = to_date(fm.get("last_validated"))
        if passed_at is None:
            raise DataError(f"{path.name}: status is passed but last_validated is not a valid YYYY-MM-DD date")
        if lesson_id in entries:
            raise DataError(f"{path.name}: lesson_id {lesson_id!r} already used by {sources[lesson_id]}")
        sources[lesson_id] = path.name
        # Only these three fields are ever written. Do not add score or any other field.
        entries[lesson_id] = {"lesson_id": lesson_id, "status": "passed", "passed_at": passed_at}
    return [entries[k] for k in sorted(entries)]


def render(entries: list[dict]) -> str:
    return json.dumps({"version": 1, "entries": entries}, indent=2, ensure_ascii=False) + "\n"


def describe_changes(old: list[dict], new: list[dict]) -> list[str]:
    o = {e.get("lesson_id"): e for e in old}
    n = {e["lesson_id"]: e for e in new}
    changes = []
    for k in sorted(set(o) | set(n), key=str):
        if k not in o:
            changes.append(f"add {k} passed_at={n[k]['passed_at']}")
        elif k not in n:
            changes.append(f"remove {k}")
        elif o[k] != n[k]:
            changes.append(f"update {k} passed_at {o[k].get('passed_at')} -> {n[k]['passed_at']}")
    return changes


def git_toplevel() -> Path | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return Path(out.stdout.strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write passed lessons from Obsidian notes to data/learning-log.json.")
    parser.add_argument("--obsidian-dir", help="lesson notes dir (default: $LS_OBSIDIAN_LESSONS_DIR)")
    parser.add_argument("--repo", help="repo root (default: current git toplevel)")
    parser.add_argument("--dry-run", action="store_true", help="print the changes without writing")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    obsidian = args.obsidian_dir or os.environ.get("LS_OBSIDIAN_LESSONS_DIR")
    if not obsidian:
        print("error: pass --obsidian-dir or set LS_OBSIDIAN_LESSONS_DIR", file=sys.stderr)
        return 2
    obsidian_dir = Path(obsidian)
    if not obsidian_dir.is_dir():
        print("error: Obsidian lessons dir does not exist", file=sys.stderr)
        return 2
    repo = Path(args.repo) if args.repo else git_toplevel()
    if repo is None or not repo.is_dir():
        print("error: repo root not found; pass --repo", file=sys.stderr)
        return 2

    try:
        entries = collect(obsidian_dir)
    except NoNotes as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    target = repo / LOG_PATH
    new_text = render(entries)
    old_text = target.read_text(encoding="utf-8") if target.exists() else None
    if old_text == new_text:
        print("unchanged")
        return 0
    try:
        old_entries = json.loads(old_text).get("entries", []) if old_text else []
    except (json.JSONDecodeError, AttributeError):
        old_entries = []
    changes = describe_changes(old_entries, entries) or ["reformat"]
    prefix = "would " if args.dry_run else ""
    for c in changes:
        print(prefix + c)
    if args.dry_run:
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(new_text, encoding="utf-8")
    os.replace(tmp, target)
    print(f"wrote {LOG_PATH.as_posix()} ({len(entries)} entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
