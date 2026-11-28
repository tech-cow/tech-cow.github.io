#!/usr/bin/env python3
"""Scan files that go public for personal information.

Rules:
  keyword    personal keywords, case-insensitive substring match (sliding window over casefolded text).
             Exception: a keyword of at most 3 ASCII letters or digits only matches as a whole token
             (no ASCII letter or digit right before or after it), so a short acronym does not fire inside
             ordinary identifiers. CJK keywords of any length match anywhere.
             Local source: $LS_KEYWORDS_FILE (default ~/.config/learning-studio/personal-keywords.txt),
             one keyword per line, lines starting with # are comments.
             CI source: $PERSONAL_KEYWORD_HASHES, one "<length>:<sha256 hex>" per line, where the hash is
             taken over the UTF-8 bytes of the casefolded keyword and length is its character count.
             Both sources can be active at the same time.
  home-path  /Users/<name>/, /home/<name>/ and C:\\Users\\<name>\\ with a real-looking name.
  email      email addresses, except example.com, users.noreply.github.com and noreply@ addresses.

Only "file:line rule=<id>" is printed for a hit, never the matched text. Exit code 1 when anything hits.

By default every text file listed by `git ls-files` is scanned; --path adds a directory (for example out/),
skipping compiled bundles under _next/static/ whose sources the git ls-files scan already covers.
False positives go in $LS_ALLOWLIST_FILE (default ~/.config/learning-studio/allowlist.txt):
one entry per line, either "path:line" or a substring of the offending line.

--make-hashes <keywords-file> prints the hash list for the CI secret.

Standard library only; Python 3.12 compatible.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_KEYWORDS = Path.home() / ".config" / "learning-studio" / "personal-keywords.txt"
DEFAULT_ALLOWLIST = Path.home() / ".config" / "learning-studio" / "allowlist.txt"

# Names in home paths that are obviously placeholders, compared casefolded.
PLACEHOLDER_NAMES = {
    "you", "your-name", "yourname", "user", "username", "user-name", "<user>", "<username>", "<name>",
    "name", "$user", "${user}", "%username%", "me", "someone", "example", "runner", "xxx", "...", "*",
    "foo", "<you>", "{user}", "{username}",
}

# Split so this source line does not look like a home path itself.
HOME_PATH_RE = re.compile(r"(?:/Use" r"rs|/ho" r"me)/([^/\s\"'`<>()|]+|<[^>/\s]+>)/")
WIN_PATH_RE = re.compile(r"[A-Za-z]:\\{1,2}Users\\{1,2}([^\\\s\"'`<>()]+|<[^>\\\s]+>)\\")
EMAIL_RE = re.compile(r"(?<![\w.+-])([A-Za-z0-9._%+-]+)@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})")
# "logo@2x.png" style asset names are not addresses.
FILE_TLDS = {"png", "jpg", "jpeg", "gif", "svg", "webp", "avif", "ico", "js", "mjs", "cjs", "ts", "tsx", "css",
             "map", "json", "html", "md", "mdx", "txt", "woff", "woff2", "ttf"}
ALLOWED_EMAIL_DOMAINS = {"example.com", "example.org", "example.net", "users.noreply.github.com"}

MAX_FILE_BYTES = 20 * 1024 * 1024


@dataclass
class Keywords:
    plain: list[str] = field(default_factory=list)  # casefolded, from the local file
    hashes: dict[int, dict[str, int]] = field(default_factory=dict)  # length -> {sha256: 1-based index}

    @property
    def active(self) -> bool:
        return bool(self.plain or self.hashes)


@dataclass(frozen=True)
class Hit:
    path: str
    line: int
    rule: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line} rule={self.rule}"


def read_keyword_file(path: Path) -> list[str]:
    words: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        word = raw.strip()
        if word and not word.startswith("#"):
            folded = word.casefold()
            if folded not in words:
                words.append(folded)
    return words


def keyword_hash(folded: str) -> str:
    """sha256 hex of an already-casefolded keyword (the CI secret format)."""
    return hashlib.sha256(folded.encode("utf-8")).hexdigest()


def make_hashes(path: Path) -> list[str]:
    seen: set[str] = set()
    lines: list[str] = []
    for word in read_keyword_file(path):
        entry = f"{len(word)}:{keyword_hash(word)}"
        if entry not in seen:
            seen.add(entry)
            lines.append(entry)
    return lines


def parse_hashes(text: str) -> dict[int, dict[str, int]]:
    table: dict[int, dict[str, int]] = {}
    index = 0
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        length, _, digest = raw.partition(":")
        if not length.isdigit() or not re.fullmatch(r"[0-9a-f]{64}", digest.lower()):
            raise ValueError(f"bad PERSONAL_KEYWORD_HASHES entry #{index + 1}: expected <length>:<sha256 hex>")
        index += 1
        table.setdefault(int(length), {})[digest.lower()] = index
    return table


def load_keywords(env: dict[str, str]) -> Keywords:
    kw = Keywords()
    path = Path(env.get("LS_KEYWORDS_FILE") or DEFAULT_KEYWORDS).expanduser()
    if path.is_file():
        kw.plain = read_keyword_file(path)
    hashes = env.get("PERSONAL_KEYWORD_HASHES", "")
    if hashes.strip():
        kw.hashes = parse_hashes(hashes)
    return kw


def load_allowlist(env: dict[str, str]) -> tuple[set[tuple[str, int]], list[str]]:
    path = Path(env.get("LS_ALLOWLIST_FILE") or DEFAULT_ALLOWLIST).expanduser()
    locations: set[tuple[str, int]] = set()
    substrings: list[str] = []
    if not path.is_file():
        return locations, substrings
    for raw in path.read_text(encoding="utf-8").splitlines():
        entry = raw.strip()
        if not entry or entry.startswith("#"):
            continue
        m = re.fullmatch(r"(.+):(\d+)", entry)
        if m:
            locations.add((m.group(1), int(m.group(2))))
        else:
            substrings.append(entry)
    return locations, substrings


SHORT_KEYWORD_MAX = 3


def _ascii_alnum(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def _counts(text: str, start: int, length: int) -> bool:
    """Whether a keyword-sized match at text[start:start+length] counts as a hit."""
    window = text[start : start + length]
    if length > SHORT_KEYWORD_MAX or not all(_ascii_alnum(c) for c in window):
        return True
    before = text[start - 1] if start > 0 else ""
    after = text[start + length] if start + length < len(text) else ""
    return not (before and _ascii_alnum(before)) and not (after and _ascii_alnum(after))


def plain_hit(text: str, word: str) -> bool:
    """Substring search in already-casefolded text, with the short-keyword token rule."""
    start = text.find(word)
    while start != -1:
        if _counts(text, start, len(word)):
            return True
        start = text.find(word, start + 1)
    return False


def hash_hits(text: str, hashes: dict[int, dict[str, int]]) -> list[int]:
    """Indexes of hashed keywords found in already-casefolded text (sliding window per length)."""
    found: set[int] = set()
    n = len(text)
    for length, table in hashes.items():
        for i in range(n - length + 1):
            idx = table.get(hashlib.sha256(text[i : i + length].encode("utf-8")).hexdigest())
            if idx is not None and idx not in found and _counts(text, i, length):
                found.add(idx)
    return sorted(found)


def home_path_hit(line: str) -> bool:
    for regex in (HOME_PATH_RE, WIN_PATH_RE):
        for m in regex.finditer(line):
            if m.group(1).casefold() not in PLACEHOLDER_NAMES:
                return True
    return False


def email_hit(line: str) -> bool:
    for m in EMAIL_RE.finditer(line):
        local, domain = m.group(1), m.group(2).lower()
        if domain.rsplit(".", 1)[-1] in FILE_TLDS:
            continue
        if local.lower().startswith("noreply") or domain in ALLOWED_EMAIL_DOMAINS:
            continue
        if any(domain.endswith("." + d) for d in ALLOWED_EMAIL_DOMAINS):
            continue
        return True
    return False


class Scanner:
    def __init__(self, keywords: Keywords, allow_locations: set[tuple[str, int]] | None = None,
                 allow_substrings: list[str] | None = None):
        self.keywords = keywords
        self.allow_locations = allow_locations or set()
        self.allow_substrings = allow_substrings or []
        self._hash_cache: dict[str, list[int]] = {}

    def scan_line(self, line: str) -> list[str]:
        rules: list[str] = []
        folded = line.casefold()
        for i, word in enumerate(self.keywords.plain, start=1):
            if word in folded and plain_hit(folded, word):
                rules.append(f"keyword:{i}")
        if self.keywords.hashes:
            cached = self._hash_cache.get(folded)
            if cached is None:
                cached = hash_hits(folded, self.keywords.hashes)
                if len(folded) > 64:
                    self._hash_cache[folded] = cached
            rules.extend(f"keyword:h{i}" for i in cached)
        if home_path_hit(line):
            rules.append("home-path")
        if email_hit(line):
            rules.append("email")
        return rules

    def scan_text(self, display_path: str, text: str) -> list[Hit]:
        hits: list[Hit] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            rules = self.scan_line(line)
            if not rules:
                continue
            if (display_path, lineno) in self.allow_locations:
                continue
            if any(s in line for s in self.allow_substrings):
                continue
            hits.extend(Hit(display_path, lineno, r) for r in rules)
        return hits

    def scan_file(self, path: Path, display_path: str) -> list[Hit] | None:
        """Hits for one file, or None when it is not a scannable text file."""
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                return None
            data = path.read_bytes()
        except OSError:
            return None
        if b"\0" in data[:8192]:
            return None
        return self.scan_text(display_path, data.decode("utf-8", errors="replace"))


def repo_root() -> Path:
    out = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True)
    return Path(out.stdout.strip())


def git_files(root: Path) -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True)
    return [root / p for p in out.stdout.decode("utf-8").split("\0") if p]


# Compiled framework bundles in a Next.js export. Their sources (repo files and dependencies) are
# covered by the git ls-files scan, and minified identifiers make substring rules noisy.
SKIP_IN_EXTRA_PATHS = ("_next/static/",)


def walk_dir(directory: Path) -> list[Path]:
    files = []
    for p in sorted(directory.rglob("*")):
        rel = p.relative_to(directory).as_posix()
        if p.is_file() and not any(rel.startswith(prefix) for prefix in SKIP_IN_EXTRA_PATHS):
            files.append(p)
    return files


def display(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--path", action="append", default=[], help="also scan every file under this directory")
    parser.add_argument("--make-hashes", metavar="KEYWORDS_FILE", help="print <length>:<sha256> lines and exit")
    args = parser.parse_args(argv)

    if args.make_hashes:
        for line in make_hashes(Path(args.make_hashes).expanduser()):
            print(line)
        return 0

    env = dict(os.environ)
    try:
        keywords = load_keywords(env)
    except ValueError as exc:
        print(f"scan_public: {exc}", file=sys.stderr)
        return 2
    if not keywords.active:
        print("scan_public: warning: no keyword source (keywords file missing and PERSONAL_KEYWORD_HASHES empty); "
              "only home-path and email rules run", file=sys.stderr)
    locations, substrings = load_allowlist(env)
    scanner = Scanner(keywords, locations, substrings)

    root = repo_root()
    files = [(p, display(p, root)) for p in git_files(root)]
    for extra in args.path:
        directory = Path(extra)
        if not directory.is_absolute():
            directory = Path.cwd() / directory
        if not directory.is_dir():
            print(f"scan_public: --path {extra} is not a directory", file=sys.stderr)
            return 2
        files.extend((p, display(p, root)) for p in walk_dir(directory))

    hits: list[Hit] = []
    scanned = 0
    for path, shown in files:
        result = scanner.scan_file(path, shown)
        if result is None:
            continue
        scanned += 1
        hits.extend(result)

    sources = []
    if keywords.plain:
        sources.append(f"{len(keywords.plain)} local keywords")
    if keywords.hashes:
        sources.append(f"{sum(len(v) for v in keywords.hashes.values())} hashed keywords")
    if hits:
        for hit in hits:
            print(hit)
        print(f"scan_public: {len(hits)} hit(s) in {scanned} files", file=sys.stderr)
        return 1
    print(f"scan_public: {scanned} files clean ({', '.join(sources) or 'no keywords'}, home-path, email)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
