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

By default every text file listed by `git ls-files` is scanned; --path adds a directory (for example out/).
--diff-stdin scans a `git log -p --format='commit %H%n%w(0,4,4)%B'` stream instead: commit messages, file names
and added lines,
reported as <commit>:<file>:<line> (the pre-push hook uses it for the commits being pushed).
Each line is also checked after stripping HTML tags, decoding entities and NFKC normalization.
A file whose path contains a keyword is reported as <withheld-path-...>. Files over 20 MB are reported as
unscanned instead of being skipped silently; binary files (NUL byte near the start) are skipped.
False positives go in $LS_ALLOWLIST_FILE (default ~/.config/learning-studio/allowlist.txt):
one entry per line, either "path:line" (when path is an existing file in the repo) or a substring of the
offending line.

--make-hashes <keywords-file> prints the hash list for the CI secret.

Standard library only; Python 3.12 compatible.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import os
import re
import subprocess
import sys
import unicodedata
import urllib.parse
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

# Split so this source line does not look like a home path itself. The path must start at a boundary
# (so URL paths like example.com/home/feed do not count, while file:///... and PATH=a:/... do); the name ends at a separator or the line end.
HOME_PATH_RE = re.compile(r"(?<![\w.-])(?:/Use" r"rs|/ho" r"me)/([^/\s\"'`<>()|,;:]+|<[^>/\s]+>)(?=[/\s\"'`<>()|,;:]|$)")
WIN_PATH_RE = re.compile(r"[A-Za-z]:\\{1,4}Users\\{1,4}([^\\\s\"'`<>()|,;:]+|<[^>\\\s]+>)(?=[\\\s\"'`<>()|,;:]|$)")
TAG_RE = re.compile(r"<[^<>]{0,500}>")
EMAIL_RE = re.compile(r"(?<![\w.+-])([A-Za-z0-9._%+-]+)@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})")
# "logo@2x.png" style asset names are not addresses.
FILE_TLDS = {"png", "jpg", "jpeg", "gif", "svg", "webp", "avif", "ico", "js", "mjs", "cjs", "ts", "tsx", "css",
             "map", "json", "html", "mdx", "txt", "woff", "woff2", "ttf"}
ALLOWED_EMAIL_DOMAINS = {"example.com", "example.org", "example.net", "users.noreply.github.com"}

MAX_FILE_BYTES = 20 * 1024 * 1024
# Lines shorter than this are cheap to rehash; longer ones (HTML, RSC payloads) repeat across files.
HASH_CACHE_MIN_LINE = 64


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


def load_allowlist(env: dict[str, str], root: Path | None = None) -> tuple[set[tuple[str, int]], list[str]]:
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
        # "localhost:3000" is a substring entry; "docs/a.md:12" is a location only if the file exists.
        if m and root is not None and (root / m.group(1)).is_file():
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


def line_variants(line: str) -> list[str]:
    """The raw line plus a normalized form (tags stripped, entities decoded, NFKC) when it differs."""
    normalized = line
    if "<" in normalized:
        normalized = TAG_RE.sub("", normalized)
    if "&" in normalized:
        normalized = html.unescape(normalized)
    if "%" in normalized:
        normalized = urllib.parse.unquote(normalized)
    normalized = unicodedata.normalize("NFKC", normalized)
    # zero-width and other format characters (soft hyphen, ZWSP, ...) can split a keyword invisibly
    normalized = "".join(ch for ch in normalized if unicodedata.category(ch) != "Cf")
    return [line] if normalized == line else [line, normalized]


def withheld(path: str) -> str:
    return f"<withheld-path-{hashlib.sha256(path.encode('utf-8')).hexdigest()[:10]}>"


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

    def keyword_rules(self, text: str) -> list[str]:
        rules: list[str] = []
        folded = text.casefold()
        for i, word in enumerate(self.keywords.plain, start=1):
            if word in folded and plain_hit(folded, word):
                rules.append(f"keyword:{i}")
        if self.keywords.hashes:
            cached = self._hash_cache.get(folded)
            if cached is None:
                cached = hash_hits(folded, self.keywords.hashes)
                if len(folded) > HASH_CACHE_MIN_LINE:
                    self._hash_cache[folded] = cached
            rules.extend(f"keyword:h{i}" for i in cached)
        return rules

    def scan_line(self, line: str) -> list[str]:
        rules: list[str] = []
        for variant in line_variants(line):
            for rule in self.keyword_rules(variant):
                if rule not in rules:
                    rules.append(rule)
            if "home-path" not in rules and home_path_hit(variant):
                rules.append("home-path")
            if "email" not in rules and email_hit(variant):
                rules.append("email")
        return rules

    def shown_path(self, display_path: str) -> tuple[str, list[Hit]]:
        """Paths are printed, so a path that contains a keyword is withheld and reported itself."""
        rules = [r for r in self.scan_line(display_path) if r.startswith("keyword")]
        if not rules:
            return display_path, []
        shown = withheld(display_path)
        return shown, [Hit(shown, 0, f"path-{r}") for r in rules]

    def scan_lines(self, display_path: str, lines: list[tuple[int, str]], use_locations: bool = True) -> list[Hit]:
        shown, hits = self.shown_path(display_path)
        for lineno, line in lines:
            rules = self.scan_line(line)
            if not rules:
                continue
            # path:line allowlist entries describe the current tree, not old commits
            if use_locations and (display_path, lineno) in self.allow_locations:
                continue
            if any(s in line for s in self.allow_substrings):
                continue
            hits.extend(Hit(shown, lineno, r) for r in rules)
        return hits

    def scan_text(self, display_path: str, text: str) -> list[Hit]:
        return self.scan_lines(display_path, list(enumerate(text.splitlines(), start=1)))

    def scan_file(self, path: Path, display_path: str) -> list[Hit] | None:
        """Hits for one file, or None when it no longer exists or is a binary file with a clean name."""
        if not path.is_file():
            return None
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                shown, hits = self.shown_path(display_path)
                return hits + [Hit(shown, 0, "unscanned:too-large")]
            data = path.read_bytes()
        except OSError:
            shown, hits = self.shown_path(display_path)
            return hits + [Hit(shown, 0, "unscanned:unreadable")]
        if data.startswith((b"\xff\xfe", b"\xfe\xff")):
            return self.scan_text(display_path, data.decode("utf-16", errors="replace"))
        if b"\0" in data[:8192]:
            return self.shown_path(display_path)[1] or None  # binary: only the file name is checked
        return self.scan_text(display_path, data.decode("utf-8", errors="replace"))

    def scan_git_log(self, stream: str) -> list[Hit]:
        """Scan a `git log -p --format='commit %H%n%w(0,4,4)%B'` stream: messages, file names, added lines.

        Hunks are parsed by their line counts, so content lines that look like headers ("+++ x",
        "commit <hex>") stay content. Any line the parser does not recognize is scanned as well:
        an unexpected format can cost precision, never coverage.
        """
        hits: list[Hit] = []
        commit, path = "?", "?"
        state = "top"  # top | message | header | hunk
        old_rem = new_rem = new_line = 0
        message: list[tuple[int, str]] = []
        added: dict[tuple[str, str], list[tuple[int, str]]] = {}
        names: set[tuple[str, str]] = set()
        stray: list[tuple[int, str]] = []

        def flush_message() -> None:
            if message:
                hits.extend(self.scan_lines(f"{commit}:message", list(message), use_locations=False))
                message.clear()

        for n, raw in enumerate(stream.split("\n"), start=1):
            if state == "hunk":
                tag = raw[:1]
                if tag == "\\":
                    continue
                if tag == "+":
                    new_rem -= 1
                    new_line += 1
                    added.setdefault((commit, path), []).append((new_line, raw[1:]))
                elif tag == "-":
                    old_rem -= 1
                else:  # context (" ", or an empty line from a stripped trailing space)
                    old_rem -= 1
                    new_rem -= 1
                    new_line += 1
                if old_rem <= 0 and new_rem <= 0:
                    state = "header"
                continue
            if state == "message":
                if raw.startswith("    ") or raw == "":
                    message.append((len(message) + 1, raw[4:]))
                    continue
                flush_message()
                state = "top"
            if re.fullmatch(r"commit [0-9a-f]{7,64}", raw):
                flush_message()
                commit, path, state = raw.split()[1][:12], "?", "message"
                continue
            if raw.startswith("diff --git "):
                state = "header"
                rest = raw[len("diff --git "):]
                cut = rest.rfind(" b/")
                path = _unquote(rest[cut + 3:]) if cut != -1 else _unquote(rest)
                names.add((commit, path))
                continue
            if raw.startswith("@@ ") and state == "header":
                m = re.match(r"@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", raw)
                if m:
                    old_rem = int(m.group(1)) if m.group(1) is not None else 1
                    new_line = int(m.group(2)) - 1
                    new_rem = int(m.group(3)) if m.group(3) is not None else 1
                    state = "hunk" if (old_rem > 0 or new_rem > 0) else "header"
                    continue
            if state == "header":
                if raw.startswith("+++ "):
                    target = _unquote(raw[4:].split("\t")[0])
                    if target != "/dev/null":
                        path = target[2:] if target.startswith("b/") else target
                        names.add((commit, path))
                    continue
                if raw.startswith(("rename to ", "rename from ", "copy to ", "copy from ")):
                    names.add((commit, _unquote(raw.split(" ", 2)[2])))
                    continue
                if raw.startswith(("index ", "--- ", "new file mode", "deleted file mode", "old mode", "new mode",
                                   "similarity index", "dissimilarity index", "Binary files ", "GIT binary patch")):
                    continue
            if raw.strip():
                stray.append((n, raw))
        flush_message()

        for sha, name in sorted(names):
            shown, path_hits = self.shown_path(name)
            hits.extend(Hit(f"{sha}:{h.path}", h.line, h.rule) for h in path_hits)
        for (sha, file_path), lines in added.items():
            for h in self.scan_lines(file_path, lines, use_locations=False):
                if h.line:
                    hits.append(Hit(f"{sha}:{h.path}", h.line, h.rule))
        if stray:
            hits.extend(self.scan_lines("log", stray, use_locations=False))
        return hits


def _unquote(name: str) -> str:
    """Undo git's C-style quoting of unusual path names ("b/\\347\\254\\224.md")."""
    if len(name) >= 2 and name.startswith('"') and name.endswith('"'):
        body = name[1:-1].encode("latin-1", errors="backslashreplace").decode("unicode_escape")
        return body.encode("latin-1", errors="replace").decode("utf-8", errors="replace")
    return name


def repo_root() -> Path:
    out = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True)
    return Path(out.stdout.strip())


def git_files(root: Path) -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True)
    return [root / p for p in out.stdout.decode("utf-8").split("\0") if p]


def walk_dir(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*") if p.is_file())


def display(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--path", action="append", default=[], help="also scan every file under this directory")
    parser.add_argument("--make-hashes", metavar="KEYWORDS_FILE", help="print <length>:<sha256> lines and exit")
    parser.add_argument("--diff-stdin", action="store_true",
                        help="scan a git log -p stream from stdin instead of the repository files")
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
    root = repo_root()
    locations, substrings = load_allowlist(env, root)
    scanner = Scanner(keywords, locations, substrings)

    if args.diff_stdin:
        hits = scanner.scan_git_log(sys.stdin.read())
        for hit in hits:
            print(hit)
        if hits:
            print(f"scan_public: {len(hits)} hit(s) in the pushed commits", file=sys.stderr)
            return 1
        print("scan_public: pushed commits clean")
        return 0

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
