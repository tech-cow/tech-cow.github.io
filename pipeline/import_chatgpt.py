#!/usr/bin/env python3
"""Turn a raw ChatGPT markdown answer into an MDX fragment, format changes only.

"Raw text" means the words are never changed. The conversion only does these
format changes:

* Math delimiters: ``\\( .. \\)`` becomes ``$..$``; ``\\[ .. \\]`` and
  ``$$ .. $$`` become a display block with ``$$`` on lines of their own.
  Existing ``$..$`` formulas are kept. A bare ``$`` that is not a formula
  delimiter (for example currency, ``$5``) is escaped as ``\\$``.
* JSX-sensitive characters outside code and math are escaped: ``{``, ``}``
  and every ``<`` (MDX reads ``<`` before a letter, ``/`` or ``!``, and also
  before ``=``, a digit, a newline or a non-breaking space, as the start of
  JSX; ``\\<`` always renders as ``<``).
* HTML comments are removed. ``<https://..>`` autolinks become
  ``[https://..](https://..)``. Indented code blocks become fenced blocks.
* Headings are shifted so the highest heading in the input lands on
  ``--base-level`` and the rest keep their relative depth (capped at 6).
* Images found in ``--image-map`` (original URL or ChatGPT file id mapped to a
  local file name) are rewritten to ``/lessons/<lesson-id>/<file>``. Every
  other image is removed and the count is reported on stderr.
* A line that starts with ``import`` or ``export`` (which MDX would parse as
  ESM) gets its first letter written as a character reference.
* ChatGPT "visual answer" (DIL) widgets are replaced, whole, by a screenshot.
  Outside code, a visual block starts at a column-0 line ``<tag`` for any tag
  name except ``caption``, ``text`` and ``FileCite`` (seen so far: card, box,
  grid, svg, LearningViz; any letter case). It includes the column-0
  ``{@body ...}`` statements right before it (a statement may span lines: it
  runs until its brackets balance, ignoring brackets inside strings and
  template strings) and ends where the tag closes: a
  self-closing ``/>`` (the opening tag may span lines), a close on the same
  line, or the matching ``</tag>`` line. Nested or indented tags and
  ``{#each}`` / ``{/each}`` lines inside never end it. All visual blocks share
  one numbering, 1-based in order of appearance. ``--visual-map`` maps the
  number to ``{"file": .., "alt": ..}``; block k becomes
  ``![alt](/lessons/<lesson-id>/<file>)`` on its own line with a blank line on
  each side. A block missing from the map is an error (exit 1), never a silent
  delete.
* A column-0 line ``<caption>..</caption>`` becomes an italic paragraph
  ``*..*``; a column-0 line ``<text ..>..</text>`` becomes a bold paragraph
  ``**..**``. Markdown inside is converted as usual.
* Citation tags ``<FileCite .../>``, ``<Cite .../>`` and ``<MemoryCite .../>``
  are removed everywhere outside code; ``<Entity value="X" .../>`` becomes the
  text X (what ChatGPT shows). A line left empty by the removal is dropped,
  and so is a caption left empty.

After conversion a lint runs (before anything is written, and in --check):
outside code and math, an escaped tag start (``\\<`` + letter) or a template
leftover (``{#each``, ``{/each}``, ``{@body``) means a DIL construct leaked
into the page; the run fails with exit 1 and the fragment line numbers.
``--no-lint`` skips it for a manual conversion.

Code spans, fenced code and math content are copied byte for byte.

The fragment is wrapped in ``{/* chatgpt:begin <segment> */}`` and
``{/* chatgpt:end <segment> */}`` markers. A sidecar JSON records the input
sha256, all parameters and the script version.

Usage:
    import_chatgpt.py <raw.md> --lesson-id <id> --segment <name> [--base-level 3]
        [--image-map <map.json>] [--visual-map <visuals.json>]
        [-o <fragment.mdx> | --into <page.mdx>] [--sidecar <path>]
    import_chatgpt.py --check --lesson-id <id> [--repo <repo>]
    import_chatgpt.py --check --manifest <content-raw/<id>/manifest.json> [--repo <repo>]
    import_chatgpt.py --check --all [--repo <repo>]

Manifest (``content-raw/<lesson-id>/manifest.json``)::

    {
      "version": 1,
      "lesson_id": "self-attention",
      "segments": [
        {
          "name": "l1",
          "raw": "l1.md",                      # relative to the manifest directory
          "target": "content/docs/transformer/self-attention.mdx",  # relative to the repo root
          "base_level": 3,
          "image_map": "images.json",           # optional: path relative to the manifest, or an inline object
          "visual_map": "visuals.json"          # optional, same forms; needed when the raw text has visual blocks
        }
      ]
    }

Exit codes:
    0  conversion written, or every checked segment matches
    1  --check found a mismatch or a missing marker, a visual block has no
       --visual-map entry (or is never closed), or the lint found leftover
       DIL tags or template syntax
    2  usage or input error (bad arguments, missing file, invalid manifest)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

__version__ = "1.1.1"

SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
LESSON_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
SAFE_FILE_RE = re.compile(r"[A-Za-z0-9._-]+")

FENCE_OPEN_RE = re.compile(r"^([ \t]*)(`{3,}|~{3,})(.*)$")
LIST_ITEM_RE = re.compile(r"^[ \t]{0,3}(?:[-*+]|\d{1,9}[.)])(?:[ \t]|$)")
CONTAINER_PREFIX_RE = re.compile(r"((?:[ \t]*>)*[ \t]*)((?:[-*+]|\d{1,9}[.)])[ \t]+)?")
HEADING_RE = re.compile(r"[ ]{0,3}(#{1,6})(?=[ \t]|\n|$)")
ESM_RE = re.compile(r"(import|export)\b")
AUTOLINK_RE = re.compile(r"<(https?://[^\s<>]+)>")
HTML_IMG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
HTML_ATTR_RE = re.compile(r"""\b(src|alt)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""", re.IGNORECASE)
# ![alt](url "title"), optionally wrapped in a link: [![alt](url)](href)
MD_IMAGE_RE = re.compile(r"""!\[((?:[^\]\\]|\\.)*)\]\(\s*<?([^\s()<>]+)>?(?:\s+(?:"[^"]*"|'[^']*'))?\s*\)""")
LINKED_IMAGE_RE = re.compile(
    r"""\[!\[((?:[^\]\\]|\\.)*)\]\(\s*<?([^\s()<>]+)>?(?:\s+(?:"[^"]*"|'[^']*'))?\s*\)\]\([^)\s]*(?:\s+"[^"]*")?\)"""
)
FILE_ID_RE = re.compile(r"file[-_][A-Za-z0-9]+")
CJK_RE = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")
TEX_SIGNAL_RE = re.compile(r"[\\^_=+*/{}()|]")
TEXT_MACRO_RE = re.compile(r"\\(?:text|mbox|mathrm|operatorname|textrm)\b")
BLANK_LINE_RE = re.compile(r"\n[ \t]*\n")
LINE_START_MARK_RE = re.compile(r"[ \t]*(>|[-+*](?=[ \t])|(?<=\d)[.)](?=[ \t]))")
LITERAL_BRACKETS_RE = re.compile(r"[A-Za-z0-9_.,:;'+*/=-](?:[A-Za-z0-9_.,:;' +*/=-]{0,38}[A-Za-z0-9_.,:;'+*/=-])?")
ASCII_PUNCT = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")


VISUAL_OPEN_RE = re.compile(r"^<([A-Za-z][A-Za-z0-9-]*)(?=[\s>/]|$)")
NON_VISUAL_TAGS = {"caption", "text", "filecite", "img"}  # <img> keeps the --image-map handling
# One attribute-ish chunk: anything but < > { } quotes, or a {..} expression, or a quoted string.
# One attribute-text unit: a plain char, a {...} expression (which may hold one nested {...} level or a
# `template ${string}` whose own braces are skipped), or a quoted string. ChatGPT widgets write things
# like width={`${d[3]/16.47*100}%`} and style={{color: "red"}} inside self-closing tags.
_ATTR = r"(?:[^<>{}\"']|\{(?:[^{}`]|`[^`]*`|\{(?:[^{}`]|`[^`]*`)*\})*\}|\"[^\"]*\"|'[^']*')"
FILECITE_RE = re.compile(r"<\s*(?:FileCite|Cite|MemoryCite)\b" + _ATTR + r"*/>", re.IGNORECASE)
ENTITY_RE = re.compile(r"<\s*Entity\b(" + _ATTR + r"*)/>", re.IGNORECASE)
ENTITY_VALUE_RE = re.compile(r"""\bvalue\s*=\s*(?:"([^"]*)"|'([^']*)')""")
CAPTION_LINE_RE = re.compile(r"^<(caption|text)(?:\s" + _ATTR + r"*)?>(.*)</\1\s*>[ \t]*$", re.IGNORECASE)
LINT_RE = re.compile(
    r"(?<![A-Za-z0-9])\\</?[A-Za-z]|\\?\{(?:#each|/each|@body)"
    r"|\\?<\s*(?:/\s*)?(?:FileCite|Cite|MemoryCite|Entity)\b"  # leftover citation/entity tag
)
VISUAL_BODY_RE = re.compile(r"^\{@body\b")


class ImportError_(Exception):
    """Input problem that maps to exit code 2."""


class DuplicateMarkers(Exception):
    """A segment's begin or end marker appears more than once in the page."""


class LintError(Exception):
    """DIL tags or template syntax survived the conversion. Exit code 1."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


class VisualError(Exception):
    """A visual block cannot be replaced (no map entry, never closed). Exit code 1."""


# ---------------------------------------------------------------- block split


@dataclass
class Block:
    kind: str  # "text", "code" or "visual" (text is then the 1-based block number)
    text: str


def _opening_tag_end(lines: list[str], start: int) -> tuple[int, int, bool] | None:
    """Find the ">" that ends the opening tag at lines[start] (it may span lines).
    Returns (line index, column after ">", self-closing) or None if it never ends."""
    quote, braces, prev = "", 0, ""
    for j in range(start, len(lines)):
        line = lines[j]
        for col in range(1 if j == start else 0, len(line)):
            ch = line[col]
            if quote:
                quote = "" if ch == quote else quote
            elif ch in "\"'":
                quote = ch
            elif ch == "{":
                braces += 1
            elif ch == "}":
                braces = max(0, braces - 1)
            elif ch == ">" and braces == 0:
                return j, col + 1, prev == "/"
            if not ch.isspace():
                prev = ch
    return None


def _visual_end(lines: list[str], start: int, tag: str) -> tuple[int, int]:
    """(line index, column after the closing tag) where the visual block opened at
    lines[start] ends, or (-1, 0).

    It ends at a self-closing opening tag, at a close of the same tag on the
    opening line, or at the line holding the matching ``</tag>`` (nested tags
    of the same name are counted; other tags never end the block)."""
    head = _opening_tag_end(lines, start)
    if head is None:
        return -1, 0
    j0, col, self_closing = head
    if self_closing:
        return j0, col
    t = re.escape(tag)
    open_re = re.compile(r"<" + t + r"(?=[\s>/]|$)", re.IGNORECASE)
    self_close_re = re.compile(r"<" + t + r"(?=[\s/])" + _ATTR + r"*/>", re.IGNORECASE)
    close_re = re.compile(r"</" + t + r"\s*>", re.IGNORECASE)
    depth = 1
    for j in range(j0, len(lines)):
        offset = col if j == j0 else 0
        rest = lines[j][offset:]
        depth += len(open_re.findall(rest)) - len(self_close_re.findall(rest))
        for m in close_re.finditer(rest):
            depth -= 1
            if depth <= 0:
                return j, offset + m.end()
    return -1, 0


def _is_blank(line: str) -> bool:
    return line.strip() == ""


def _indent_width(line: str) -> int:
    width = 0
    for ch in line:
        if ch == " ":
            width += 1
        elif ch == "\t":
            width += 4 - (width % 4)
        else:
            break
    return width


def _strip_indent(line: str, n: int = 4) -> str:
    """Remove up to n columns of leading indentation."""
    width = 0
    i = 0
    while i < len(line) and width < n:
        if line[i] == " ":
            width += 1
        elif line[i] == "\t":
            width += 4 - (width % 4)
        else:
            break
        i += 1
    return line[i:]


def _fence_for(lines: list[str]) -> str:
    longest = 0
    for line in lines:
        for m in re.finditer(r"`{3,}", line):
            longest = max(longest, len(m.group(0)))
    return "`" * max(3, longest + 1)


def _entity_text(m: re.Match) -> str:
    """<Entity value="X" .../> is shown as X in ChatGPT; keep the words."""
    v = ENTITY_VALUE_RE.search(m.group(1))
    return (v.group(1) if v.group(1) is not None else v.group(2)) if v else ""


def _remove_filecites(line: str) -> str:
    """Outside inline code spans: drop citation tags (<FileCite/>, <Cite/>,
    <MemoryCite/>) and replace <Entity value="X"/> with X."""
    parts = re.split(r"(`+[^`]*?`+)", line)
    return "".join(p if p.startswith("`") else ENTITY_RE.sub(_entity_text, FILECITE_RE.sub("", p)) for p in parts)


def lint_mdx(body: str) -> list[str]:
    """Leftover DIL tags or template syntax outside code and math, as 'line N: token'."""
    problems = []
    fence = None
    in_math = False
    for n, line in enumerate(body.split("\n"), 1):
        stripped = line.strip()
        bare = re.sub(r"^(?:>[ \t]?)*", "", stripped)
        if fence:
            if re.fullmatch(re.escape(fence[0]) + "{" + str(len(fence)) + ",}", bare):
                fence = None
            continue
        fm = re.match(r"(`{3,}|~{3,})", bare)
        if fm:
            fence = fm.group(1)
            continue
        if bare == "$$":
            in_math = not in_math
            continue
        if in_math:
            continue
        text = re.sub(r"(`+).*?\1", "", line)  # inline code
        text = re.sub(r"(?<!\\)\$[^$\n]+?(?<!\\)\$", "", text)  # inline math
        for m in LINT_RE.finditer(text):
            problems.append(f"line {n}: {m.group(0)}")
    return problems


BODY_STATEMENT_MAX_LINES = 400


def _body_statement_end(lines: list[str], start: int) -> int | None:
    """Last line of the ``{@body ...}`` statement starting at lines[start]: the line
    where its ({[ brackets balance, skipping '..', "..", `..` strings (and counting
    brackets inside template ${..}). None if it never balances."""
    stack: list[str] = []  # open brackets; "`" marks a template string, "${" a template expression
    pairs = {")": "(", "]": "[", "}": "{"}
    quote = ""
    for j in range(start, min(len(lines), start + BODY_STATEMENT_MAX_LINES)):
        line = lines[j]
        k = 0
        while k < len(line):
            ch = line[k]
            in_template = bool(stack) and stack[-1] == "`"
            if quote:
                if ch == "\\":
                    k += 2
                    continue
                if ch == quote:
                    quote = ""
            elif in_template:
                if ch == "\\":
                    k += 2
                    continue
                if ch == "`":
                    stack.pop()
                elif line.startswith("${", k):
                    stack.append("${")
                    k += 2
                    continue
            elif ch in "'\"":
                quote = ch
            elif ch == "`":
                stack.append("`")
            elif ch in "([{":
                stack.append(ch)
            elif ch in ")]}":
                top = stack[-1] if stack else None
                if ch == "}" and top == "${":
                    stack.pop()
                elif top == pairs[ch]:
                    stack.pop()
                    if not stack:
                        return j
                else:
                    return None  # mismatched bracket: not a statement we understand
            k += 1
        if quote:  # '..' and ".." strings never span lines
            return None
    return None


def split_blocks(text: str) -> list[Block]:
    """Split into code blocks (copied verbatim, indented ones fenced) and text regions."""
    lines = text.split("\n")
    blocks: list[Block] = []
    buf: list[str] = []
    in_list = False
    prev_blank = True
    visual_count = 0

    body_chunks: list[tuple[int, int]] = []  # (len(buf) right after the chunk, chunk length)

    def flush_text():
        if buf:
            blocks.append(Block("text", "\n".join(buf)))
            buf.clear()
        body_chunks.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        m = FENCE_OPEN_RE.match(line)
        if m and not (m.group(2)[0] == "`" and "`" in m.group(3)):
            fence_char, fence_len = m.group(2)[0], len(m.group(2))
            close_re = re.compile(r"^[ \t]*" + re.escape(fence_char) + "{" + str(fence_len) + r",}[ \t]*$")
            j = i + 1
            while j < len(lines) and not close_re.match(lines[j]):
                j += 1
            flush_text()
            if j < len(lines):
                blocks.append(Block("code", "\n".join(lines[i : j + 1])))
            else:
                # Unclosed fence: close it so the end marker and the rest of the page stay outside the code.
                body = lines[i:]
                while len(body) > 1 and _is_blank(body[-1]):
                    body.pop()
                blocks.append(Block("code", "\n".join([*body, m.group(1) + fence_char * fence_len])))
            i = j + 1
            prev_blank = False
            continue

        if "<" in line and (FILECITE_RE.search(line) or ENTITY_RE.search(line)):
            line = _remove_filecites(line)
            if not line.strip():
                i += 1  # the line held only citations: drop it entirely
                continue

        cm = CAPTION_LINE_RE.match(line)
        if cm:
            content = cm.group(2).strip()
            i += 1
            if not content:
                continue  # a caption that only held a citation
            if buf and not _is_blank(buf[-1]):
                buf.append("")  # its own paragraph
            buf.append(("*%s*" if cm.group(1).lower() == "caption" else "**%s**") % content)
            if i < len(lines) and not _is_blank(lines[i]):
                buf.append("")
            prev_blank = True
            continue

        if VISUAL_BODY_RE.match(line):
            k = _body_statement_end(lines, i)
            if k is not None:
                # Keep the whole statement together; it joins a visual block that follows directly.
                buf.extend(lines[i : k + 1])
                body_chunks.append((len(buf), k + 1 - i))
                i = k + 1
                prev_blank = False
                continue

        vm = VISUAL_OPEN_RE.match(line)
        if vm and vm.group(1).lower() not in NON_VISUAL_TAGS:
            end, end_col = _visual_end(lines, i, vm.group(1))
            if end < 0:
                raise VisualError(f"visual block <{vm.group(1)}> starting at line {i + 1} is never closed")
            if lines[end][end_col:].strip():
                # Replacing the block would silently delete these words.
                raise VisualError(f"text follows the end of visual block <{vm.group(1)}> on line {end + 1}; move it to its own line")
            while body_chunks and body_chunks[-1][0] == len(buf):
                del buf[-body_chunks.pop()[1] :]  # {@body ...} statements right before belong to the block
            flush_text()
            visual_count += 1
            blocks.append(Block("visual", str(visual_count)))
            i = end + 1
            prev_blank = True
            continue

        if _is_blank(line):
            buf.append(line)
            prev_blank = True
            i += 1
            continue

        if LIST_ITEM_RE.match(line):
            in_list = True
        elif _indent_width(line) == 0:
            in_list = False

        if prev_blank and not in_list and _indent_width(line) >= 4:
            # Indented code block: runs until a non-blank line with less indentation.
            j = i
            while j < len(lines) and (_is_blank(lines[j]) or _indent_width(lines[j]) >= 4):
                j += 1
            while j > i and _is_blank(lines[j - 1]):
                j -= 1
            body = [_strip_indent(ln) for ln in lines[i:j]]
            fence = _fence_for(body)
            flush_text()
            blocks.append(Block("code", "\n".join([fence, *body, fence])))
            i = j
            prev_blank = False
            continue

        buf.append(line)
        prev_blank = False
        i += 1
    flush_text()
    return blocks


# ---------------------------------------------------------------- inline scan


@dataclass
class Heading:
    level: int


@dataclass
class ScanResult:
    parts: list = field(default_factory=list)  # str or Heading
    removed_images: int = 0


def _find_tex_close(s: str, start: int, closer: str) -> int:
    r"""Index of the backslash of ``\<closer>`` after start, or -1. Stops at a blank line."""
    i = start
    while i < len(s) - 1:
        if s[i] == "\\":
            if s[i + 1] == closer:
                return i
            i += 2
            continue
        if s[i] == "\n" and BLANK_LINE_RE.match(s, i):
            return -1
        i += 1
    return -1


def _find_dollar_close(s: str, start: int, double: bool) -> int:
    """Index of the closing ``$`` (or ``$$``) after start, or -1."""
    i = start
    while i < len(s):
        ch = s[i]
        if ch == "\\" and double:
            i += 2
            continue
        if double:
            if s.startswith("$$", i):
                return i
            if ch == "\n" and BLANK_LINE_RE.match(s, i):
                return -1
        else:
            if ch == "\n":
                return -1
            if ch == "$":
                return i
        i += 1
    return -1


def _is_inline_formula(s: str, open_idx: int, close_idx: int) -> bool:
    """Heuristic: does ``$...$`` at these positions delimit a formula (not currency)?"""
    content = s[open_idx + 1 : close_idx]
    if not content or content[0].isspace() or content[-1].isspace():
        return False
    if content.endswith("\\") or s.startswith("$$", close_idx):
        return False  # remark-math would close at a "\\$" or misread a "$$" run
    if content[0].isdigit() and close_idx + 1 < len(s) and s[close_idx + 1].isdigit():
        return False  # "between $5-$10": the second $ opens a number
    if CJK_RE.search(content) and not TEXT_MACRO_RE.search(content):
        return False  # "价格$5，公式$x": prose, not math
    if re.match(r"\d[\d,.]*\s", content) and not TEX_SIGNAL_RE.search(content):
        return False  # "$5 or 6$" style amounts
    return True


def _container_prefix(line: str) -> str:
    """Continuation prefix for a line: blockquote markers kept, list marker turned into spaces."""
    m = CONTAINER_PREFIX_RE.match(line)
    return m.group(1) + " " * len(m.group(2) or "")


def _needs_lt_escape(s: str, i: int) -> bool:
    """Every ``<`` outside code and math is escaped. MDX starts JSX at ``<`` before
    a letter, ``/`` or ``!`` and fails on ``<=``, ``<3``, a trailing ``<`` or ``<``
    before a non-breaking space; ``\\<`` renders as ``<`` in every position."""
    return s[i] == "<"


def _escape_plain(text: str, brackets: bool = False) -> str:
    """Escape MDX-sensitive characters in plain text. ``brackets`` also escapes
    ``[`` and ``]`` (for image alt text)."""
    out = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text) and text[i + 1] in ASCII_PUNCT:
            out.append(text[i : i + 2])
            i += 2
            continue
        if ch == "\\" and i + 1 == len(text):
            out.append("\\\\")  # a trailing backslash would escape the closing "]"
        elif ch in "{}":
            out.append("\\" + ch)
        elif ch == "<" and _needs_lt_escape(text, i):
            out.append("\\<")
        elif ch == "$":
            out.append("\\$")
        elif brackets and ch in "[]":
            out.append("\\" + ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out)


TABLE_DELIM_RE = re.compile(r"[ \t]*\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*")


def _table_row_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of GFM table rows: header, delimiter row and body rows."""
    lines = text.split("\n")
    offsets, pos = [], 0
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1
    spans = []
    k = 1
    while k < len(lines):
        if "|" in lines[k - 1] and "|" in lines[k] and TABLE_DELIM_RE.fullmatch(lines[k]):
            end = k + 1
            while end < len(lines) and lines[end].strip() and "|" in lines[end]:
                end += 1
            spans.extend((offsets[r], offsets[r] + len(lines[r])) for r in range(k - 1, end))
            k = end + 1
        else:
            k += 1
    return spans


class _Scanner:
    def __init__(self, text: str, lesson_id: str | None, image_map: dict[str, str]):
        self.s = text
        self.lesson_id = lesson_id
        self.image_map = image_map
        self.res = ScanResult()
        self.out: list[str] = []  # current text accumulator, flushed into res.parts
        self.last_formula = False  # the last thing emitted was an inline formula
        self.table_rows = _table_row_spans(text)

    def in_table(self, pos: int) -> bool:
        return any(a <= pos < b for a, b in self.table_rows)

    def protect_pipes(self, pos: int, span: str, math: bool) -> str:
        """GFM splits a table row on every unescaped "|", even inside code or math.
        Code spans take "\\|" (rendered as "|"); math takes "\\vert " (same glyph)."""
        if not self.in_table(pos):
            return span
        if math:
            return re.sub(r"(?<!\\)\|", r"\\vert ", span)
        return re.sub(r"(?<!\\)\|", r"\\|", span)

    # output helpers
    def emit(self, piece: str) -> None:
        self.out.append(piece)
        self.last_formula = False

    def emit_formula(self, content: str) -> None:
        """Inline math. Two formulas back to back ("$a$$b$") are misread by
        remark-math, so an adjacent one is merged: "$a b$" renders the same."""
        if self.last_formula and self.out and self.out[-1].endswith("$"):
            self.out[-1] = self.out[-1][:-1] + " " + content + "$"
        else:
            self.out.append("$" + content + "$")
        self.last_formula = True

    def flush(self) -> None:
        self.last_formula = False
        if self.out:
            self.res.parts.append("".join(self.out))
            self.out = []

    def current_out_line(self) -> str:
        tail = []
        for piece in reversed(self.out):
            nl = piece.rfind("\n")
            if nl >= 0:
                tail.append(piece[nl + 1 :])
                return "".join(reversed(tail))
            tail.append(piece)
        # Continue into already flushed parts; a heading marker is content on its line.
        for part in reversed(self.res.parts):
            if not isinstance(part, str):
                tail.append("#" * part.level)
                return "".join(reversed(tail))
            nl = part.rfind("\n")
            if nl >= 0:
                tail.append(part[nl + 1 :])
                return "".join(reversed(tail))
            tail.append(part)
        return "".join(reversed(tail))

    def rstrip_out(self) -> None:
        while self.out:
            stripped = self.out[-1].rstrip(" \t")
            if stripped:
                self.out[-1] = stripped
                return
            self.out.pop()

    def input_line_at(self, pos: int) -> str:
        start = self.s.rfind("\n", 0, pos) + 1
        end = self.s.find("\n", pos)
        return self.s[start : end if end >= 0 else len(self.s)]

    # image mapping
    def map_image(self, url: str) -> str | None:
        if self.lesson_id and url.startswith(f"/lessons/{self.lesson_id}/"):
            return url  # already rewritten by an earlier run
        name = self.image_map.get(url)
        if name is None:
            for m in FILE_ID_RE.finditer(url):
                name = self.image_map.get(m.group(0))
                if name is not None:
                    break
        if name is None:
            return None
        if not self.lesson_id:
            raise ImportError_("--lesson-id is required to rewrite mapped images")
        return f"/lessons/{self.lesson_id}/{name}"

    def guard_line_start(self, j: int) -> int:
        """Text at j may start an output line after a removal or a split; it was not
        a line start in the input, so keep it from turning into a heading or ESM."""
        before = self.current_out_line()
        if before.strip() and not CONTAINER_PREFIX_RE.fullmatch(before):
            return j
        hm = HEADING_RE.match(self.s, j)
        if hm:
            self.emit(self.s[j : hm.start(1)] + "\\")
            return hm.start(1)
        if not before and ESM_RE.match(self.s, j):
            self.emit("&#%d;" % ord(self.s[j]))
            return j + 1
        m = LINE_START_MARK_RE.match(self.s, j)
        if m:  # blockquote or list marker would swallow a character of the text
            self.emit(self.s[j : m.start(1)] + "\\" + m.group(1))
            return m.end(1)
        if re.match(r"[ \t]*(?:`{3}|~{3})", self.s[j:]):
            k = j + len(self.s[j:]) - len(self.s[j:].lstrip(" \t"))
            self.emit(self.s[j:k] + "\\" + self.s[k])  # a fence would open a code block here
            return k + 1
        return j

    def emit_image(self, alt: str, url: str) -> None:
        local = self.map_image(url)
        if local is None:
            self.res.removed_images += 1
            return
        self.emit(f"![{_escape_plain(alt, brackets=True)}]({local})")

    def emit_math_at(self, pos: int, inner: str, after: int) -> int:
        """Display math, except inside a table row, where a line break would end the row."""
        if self.in_table(pos):
            self.emit("$" + self.protect_pipes(pos, " ".join(inner.split()), math=True) + "$")
            return after
        return self.emit_display(pos, inner, after)

    def is_literal_brackets(self, inner: str) -> bool:
        """``arr\\[0\\]`` or ``cite \\[1\\]``: escaped brackets inside a sentence, not display math."""
        before = self.current_out_line()
        mid_line = before.strip() and not CONTAINER_PREFIX_RE.fullmatch(before)
        return bool(mid_line) and LITERAL_BRACKETS_RE.fullmatch(inner) is not None

    # display math
    def emit_display(self, pos: int, inner: str, after: int) -> int:
        prefix_src = self.input_line_at(pos)
        cont = _container_prefix(prefix_src)
        before = self.current_out_line()
        if before.strip() and not CONTAINER_PREFIX_RE.fullmatch(before):
            self.rstrip_out()
            self.emit("\n" + cont)
        quote = cont.rstrip()
        if ">" in quote:
            # Inner lines of a block inside a blockquote carry the "> " prefix; drop it before re-adding.
            inner = "\n".join(
                ln[len(cont) :] if ln.startswith(cont) else (ln[len(quote) :] if ln.startswith(quote) else ln)
                for ln in inner.split("\n")
            )
        body = textwrap.dedent(inner.strip("\n")).strip()
        self.emit("$$\n")
        for line in body.split("\n"):
            self.emit((cont + line).rstrip() + "\n" if line.strip() else "\n")
        self.emit(cont + "$$")
        # Text after the closing delimiter on the same line moves to its own line.
        j = after
        while j < len(self.s) and self.s[j] in " \t":
            j += 1
        if j < len(self.s) and self.s[j] != "\n":
            self.emit("\n" + cont)
            j = self.guard_line_start(j)
        return j

    def run(self) -> ScanResult:
        s = self.s
        i = 0
        n = len(s)
        while i < n:
            at_line_start = i == 0 or s[i - 1] == "\n"
            if at_line_start:
                hm = HEADING_RE.match(s, i)
                if hm:
                    self.emit(s[i : hm.start(1)])
                    self.flush()
                    self.res.parts.append(Heading(len(hm.group(1))))
                    i = hm.end(1)
                    continue
                em = ESM_RE.match(s, i)
                if em:
                    self.emit("&#%d;" % ord(s[i]))
                    i += 1
                    continue
            ch = s[i]

            if ch == "`":
                run_end = i
                while run_end < n and s[run_end] == "`":
                    run_end += 1
                ticks = s[i:run_end]
                close = re.compile(r"(?<!`)" + ticks + r"(?!`)")
                m = close.search(s, run_end)
                if m and not BLANK_LINE_RE.search(s, run_end, m.start()):
                    self.emit(self.protect_pipes(i, s[i : m.end()], math=False))
                    i = m.end()
                else:
                    self.emit(ticks)
                    i = run_end
                continue

            if ch == "\\" and i + 1 < n:
                nxt = s[i + 1]
                if nxt == "(":
                    close = _find_tex_close(s, i + 2, ")")
                    inner = s[i + 2 : close] if close >= 0 else ""
                    if ">" in _container_prefix(self.input_line_at(i)):
                        inner = re.sub(r"\n[ \t]*(?:>[ \t]?)+", "\n", inner)
                    inner = " ".join(inner.split())
                    # An empty \(\) stays literal, and so does one holding "$" (remark-math has no
                    # escape for it inside $..$). Line breaks inside become spaces.
                    if inner and "$" not in inner:
                        self.emit_formula(self.protect_pipes(i, inner, math=True))
                        i = close + 2
                        continue
                elif nxt == "[":
                    close = _find_tex_close(s, i + 2, "]")
                    if close >= 0 and s[i + 2 : close].strip() and not self.is_literal_brackets(s[i + 2 : close]):
                        i = self.emit_math_at(i, s[i + 2 : close], close + 2)
                        continue
                if nxt in ASCII_PUNCT:
                    self.emit(s[i : i + 2])
                    i += 2
                    continue
                self.emit(ch)
                i += 1
                continue

            if ch == "$":
                if s.startswith("$$", i):
                    close = _find_dollar_close(s, i + 2, double=True)
                    if close >= 0 and s[i + 2 : close].strip():  # an empty $$$$ is not math
                        i = self.emit_math_at(i, s[i + 2 : close], close + 2)
                    else:
                        self.emit("\\$\\$")
                        i += 2
                    continue
                close = _find_dollar_close(s, i + 1, double=False)
                if close >= 0 and _is_inline_formula(s, i, close):
                    self.emit_formula(self.protect_pipes(i, s[i + 1 : close], math=True))
                    i = close + 1
                else:
                    self.emit("\\$")
                    i += 1
                continue

            if ch == "<":
                if s.startswith("<!--", i):
                    end = s.find("-->", i + 4)
                    if end >= 0 and not BLANK_LINE_RE.search(s, i, end):
                        i = self.guard_line_start(end + 3)
                        continue
                m = AUTOLINK_RE.match(s, i)
                if m:
                    url = m.group(1)
                    self.emit(f"[{_escape_plain(url)}]({url})")
                    i = m.end()
                    continue
                m = HTML_IMG_RE.match(s, i)
                if m:
                    attrs = {a.group(1).lower(): next(g for g in a.groups()[1:] if g is not None) for a in HTML_ATTR_RE.finditer(m.group(0))}
                    if "src" in attrs:
                        self.emit_image(attrs.get("alt", ""), attrs["src"])
                    else:
                        self.res.removed_images += 1
                    i = self.guard_line_start(m.end())
                    continue
                if _needs_lt_escape(s, i):
                    self.emit("\\<")
                    i += 1
                    continue
                self.emit(ch)
                i += 1
                continue

            if ch == "[":
                m = LINKED_IMAGE_RE.match(s, i)
                if m:
                    self.emit_image(m.group(1), m.group(2))
                    i = self.guard_line_start(m.end())
                    continue

            if ch == "!":
                m = MD_IMAGE_RE.match(s, i)
                if m:
                    self.emit_image(m.group(1), m.group(2))
                    i = self.guard_line_start(m.end())
                    continue

            if ch in "{}":
                self.emit("\\" + ch)
                i += 1
                continue

            self.emit(ch)
            i += 1
        self.flush()
        return self.res


# ---------------------------------------------------------------- conversion


@dataclass
class Conversion:
    body: str
    removed_images: int
    visual_blocks: int = 0


@dataclass(frozen=True)
class _Visual:
    markdown: str


def convert(
    raw: str,
    *,
    base_level: int = 3,
    lesson_id: str | None = None,
    image_map: dict[str, str] | None = None,
    visual_map: dict[str, dict] | None = None,
) -> Conversion:
    """Convert raw ChatGPT markdown to the MDX body (without markers)."""
    if not 1 <= base_level <= 6:
        raise ImportError_("--base-level must be between 1 and 6")
    text = raw.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    image_map = image_map or {}
    visual_map = visual_map or {}
    pieces: list = []
    removed = 0
    visuals = 0
    for block in split_blocks(text):
        if block.kind == "code":
            pieces.append(block.text)
        elif block.kind == "visual":
            visuals += 1
            entry = visual_map.get(block.text)
            if entry is None:
                raise VisualError(f"visual block {block.text} has no entry in --visual-map")
            if not lesson_id:
                raise ImportError_("--lesson-id is required to replace visual blocks")
            pieces.append(_Visual(f"![{_escape_plain(entry.get('alt', ''), brackets=True)}](/lessons/{lesson_id}/{entry['file']})"))
        else:
            res = _Scanner(block.text, lesson_id, image_map).run()
            removed += res.removed_images
            pieces.append(res.parts)

    unused = sorted(set(visual_map) - {str(k) for k in range(1, visuals + 1)}, key=int)
    if unused:
        # Numbering is positional; extra entries mean the screenshots no longer line up with the blocks.
        raise VisualError(f"visual map entries {', '.join(unused)} match no visual block ({visuals} found)")

    levels = [p.level for blk in pieces if isinstance(blk, list) for p in blk if isinstance(p, Heading)]
    shift = (base_level - min(levels)) if levels else 0

    rendered: list = []
    for blk in pieces:
        if isinstance(blk, (str, _Visual)):
            rendered.append(blk)
            continue
        rendered.append("".join(p if isinstance(p, str) else "#" * min(6, max(1, p.level + shift)) for p in blk))
    out: list[str] = []
    after_visual = False
    for blk in rendered:
        if isinstance(blk, _Visual):
            # Exactly one blank line on each side of the screenshot line.
            prev = "".join(out).rstrip()
            out = [prev + "\n\n" if prev else "", blk.markdown]
            after_visual = True
            continue
        if after_visual:
            blk = re.sub(r"\A(?:[ \t]*\n)*", "", blk)
            if not blk.strip():
                continue  # only blank lines between the block and what follows
            out.append("\n\n")
            after_visual = False
        elif out:
            out.append("\n")
        out.append(blk)
    body = "".join(out)
    body = "\n".join(line.rstrip() if not line.strip() else line for line in body.split("\n"))
    body = body.strip("\n")
    return Conversion(body=body, removed_images=removed, visual_blocks=visuals)


def begin_marker(segment: str) -> str:
    return "{/* chatgpt:begin %s */}" % segment


def end_marker(segment: str) -> str:
    return "{/* chatgpt:end %s */}" % segment


def wrap(segment: str, body: str) -> str:
    return f"{begin_marker(segment)}\n{body}\n{end_marker(segment)}"


def extract_marked(mdx: str, segment: str) -> tuple[str, int] | None:
    """Return (content between markers, 1-based line of first content line) or None."""
    b, e = begin_marker(segment) + "\n", "\n" + end_marker(segment)
    if mdx.count(begin_marker(segment)) > 1 or mdx.count(end_marker(segment)) > 1:
        raise DuplicateMarkers(segment)
    start = mdx.find(b)
    if start < 0:
        return None
    content_start = start + len(b)
    end = mdx.find(e, content_start - 1)
    if end < 0:
        return None
    if end < content_start:  # empty body
        return "", mdx.count("\n", 0, content_start) + 1
    return mdx[content_start:end], mdx.count("\n", 0, content_start) + 1


def splice(mdx: str, segment: str, fragment: str) -> str:
    """Replace the marked block for segment, or append the fragment if absent."""
    b, e = begin_marker(segment), end_marker(segment)
    start = mdx.find(b)
    end = mdx.find(e, start) if start >= 0 else -1
    if start >= 0 and end >= 0:
        return mdx[:start] + fragment + mdx[end + len(e) :]
    sep = "" if mdx.endswith("\n\n") or not mdx else ("\n" if mdx.endswith("\n") else "\n\n")
    return mdx + sep + fragment + "\n"


# ---------------------------------------------------------------- io helpers


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def repo_root(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    try:
        out = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip()
        return Path(out)
    except (OSError, subprocess.CalledProcessError):
        return Path.cwd()


def load_image_map(value, base: Path) -> tuple[dict[str, str], str | None]:
    """Accept a path (relative to base) or an inline dict. Returns (map, sha256 of file or None)."""
    if value is None:
        return {}, None
    data, digest = _read_json_map(value, base, "image map")
    if not isinstance(data, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in data.items()):
        raise ImportError_("image map must be a JSON object of string to string")
    for v in data.values():
        _check_file_name(v, "image map")
    return data, digest


def _read_json_map(value, base: Path, what: str):
    """Shared loader for map arguments: a path (relative to base) or an inline object."""
    if isinstance(value, dict):
        return value, None
    path = (base / value) if not os.path.isabs(value) else Path(value)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ImportError_(f"cannot read {what}: {Path(value).name}") from exc
    try:
        return json.loads(raw), sha256_bytes(raw)
    except json.JSONDecodeError as exc:
        raise ImportError_(f"{what} is not valid JSON: {Path(value).name}") from exc


def _check_file_name(v, what: str) -> None:
    # Bare names with URL-safe characters only, so the image destination needs no escaping.
    if not isinstance(v, str) or not SAFE_FILE_RE.fullmatch(v) or v.startswith("."):
        raise ImportError_(f"{what} values must be bare file names of letters, digits, '.', '_' or '-', got {v!r}")


def load_visual_map(value, base: Path) -> tuple[dict[str, dict], str | None]:
    """``{"1": {"file": "chatgpt-visual-1.png", "alt": "..."}}``. Returns (map, sha256 of file or None)."""
    if value is None:
        return {}, None
    data, digest = _read_json_map(value, base, "visual map")
    if not isinstance(data, dict):
        raise ImportError_("visual map must be a JSON object")
    for key, entry in data.items():
        if not (isinstance(key, str) and key.isdigit() and int(key) >= 1 and str(int(key)) == key):
            raise ImportError_(f"visual map keys must be block numbers starting at 1, got {key!r}")
        if not isinstance(entry, dict) or not isinstance(entry.get("alt", ""), str):
            raise ImportError_(f"visual map entry {key} must be an object with \"file\" and optional \"alt\"")
        _check_file_name(entry.get("file"), "visual map file")
    return data, digest


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        mode = path.stat().st_mode & 0o777
    else:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        os.chmod(tmp, mode)  # mkstemp creates 0600; keep normal permissions for repo files
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _display_path(path: Path, root: Path) -> str:
    """Repo-relative path when possible; otherwise the bare name (never a personal absolute path)."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


# ---------------------------------------------------------------- check mode


def _first_diff_line(a: str, b: str) -> int:
    al, bl = a.split("\n"), b.split("\n")
    for idx, (x, y) in enumerate(zip(al, bl)):
        if x != y:
            return idx
    return min(len(al), len(bl))


def _inside(base: Path, rel: str, what: str) -> Path:
    """Resolve rel under base; refuse absolute paths and paths that climb out."""
    path = (base / rel).resolve()
    if os.path.isabs(rel) or not path.is_relative_to(base.resolve()):
        raise ImportError_(f"{what} must be a relative path inside its directory")
    return path


def check_manifest(manifest_path: Path, root: Path) -> list[str]:
    """Return a list of failure messages (empty when everything matches)."""
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ImportError_(f"cannot read manifest {_display_path(manifest_path, root)}: {type(exc).__name__}") from exc
    if not isinstance(manifest, dict) or manifest.get("version") != 1 or not isinstance(manifest.get("segments"), list):
        raise ImportError_(f"manifest {_display_path(manifest_path, root)} must have version 1 and a segments list")
    lesson = manifest.get("lesson_id") or manifest_path.parent.name
    if not isinstance(lesson, str) or not LESSON_RE.match(lesson):
        raise ImportError_(f"manifest {_display_path(manifest_path, root)}: lesson_id must match [a-z0-9][a-z0-9-]*")
    base = manifest_path.parent
    failures = []
    for seg in manifest["segments"]:
        if not isinstance(seg, dict) or not all(isinstance(seg.get(k), str) for k in ("name", "raw", "target")):
            raise ImportError_(f"lesson {lesson}: each segment needs string name, raw and target")
        name = seg["name"]
        raw_path = _inside(base, seg["raw"], f"lesson {lesson} segment {name} raw")
        target = _inside(root, seg["target"], f"lesson {lesson} segment {name} target")
        base_level = seg.get("base_level", 3)
        if not isinstance(base_level, int) or isinstance(base_level, bool):
            raise ImportError_(f"lesson {lesson} segment {name}: base_level must be an integer")
        try:
            raw = raw_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ImportError_(f"lesson {lesson} segment {name}: cannot read raw file {seg['raw']}") from exc
        maps = {}
        for key in ("image_map", "visual_map"):
            value = seg.get(key)
            if isinstance(value, str):
                value = str(_inside(base, value, f"lesson {lesson} segment {name} {key}"))
            maps[key] = value
        image_map, _ = load_image_map(maps["image_map"], base)
        visual_map, _ = load_visual_map(maps["visual_map"], base)
        try:
            conv = convert(
                raw, base_level=base_level, lesson_id=lesson, image_map=image_map, visual_map=visual_map
            )
        except VisualError as exc:
            failures.append(f"lesson {lesson} segment {name}: {exc}")
            continue
        try:
            mdx = target.read_text(encoding="utf-8")
        except OSError:
            failures.append(f"lesson {lesson} segment {name}: target {seg['target']} not found")
            continue
        lint = lint_mdx(conv.body)
        if lint:
            failures.append(f"lesson {lesson} segment {name}: leftover DIL syntax at " + ", ".join(lint))
            continue
        try:
            found = extract_marked(mdx, name)
        except DuplicateMarkers:
            failures.append(f"lesson {lesson} segment {name}: markers appear more than once in {seg['target']}")
            continue
        if found is None:
            failures.append(f"lesson {lesson} segment {name}: markers not found in {seg['target']}")
            continue
        actual, first_line = found
        if actual != conv.body:
            offset = _first_diff_line(conv.body, actual)
            failures.append(
                f"lesson {lesson} segment {name}: {seg['target']}:{first_line + offset}: "
                f"content differs from conversion (fragment line {offset + 1})"
            )
    return failures


# ---------------------------------------------------------------- cli


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Convert a raw ChatGPT markdown answer into an MDX fragment (format changes only), "
        "or verify committed MDX against content-raw manifests with --check.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Exit codes: 0 ok, 1 check mismatch, 2 usage or input error.",
    )
    p.add_argument("input", nargs="?", type=Path, help="raw ChatGPT markdown file")
    p.add_argument("--lesson-id", help="lesson id, used for image paths and to locate the manifest in --check")
    p.add_argument("--segment", help="segment name used in the begin/end markers")
    p.add_argument("--base-level", type=int, default=3, help="heading level for the highest input heading (default 3)")
    p.add_argument("--image-map", help="JSON object: original image URL or file id to local file name")
    p.add_argument("--visual-map", help='JSON object: visual block number to {"file": .., "alt": ..}')
    out = p.add_mutually_exclusive_group()
    out.add_argument("-o", "--output", type=Path, help="write the marked fragment to this file (default stdout)")
    out.add_argument("--into", type=Path, help="replace (or append) the marked block inside this MDX page")
    p.add_argument("--sidecar", type=Path, help="sidecar JSON path (default <input stem>.import.json next to the input)")
    p.add_argument("--no-sidecar", action="store_true", help="do not write the sidecar JSON")
    p.add_argument("--no-lint", action="store_true", help="skip the leftover DIL syntax lint (convert mode only)")
    p.add_argument("--check", action="store_true", help="re-run conversions from manifests and compare with the MDX")
    p.add_argument("--manifest", type=Path, help="with --check: a single manifest file")
    p.add_argument("--all", action="store_true", help="with --check: every content-raw/*/manifest.json")
    p.add_argument("--repo", help="repo root (default: git toplevel of the current directory)")
    p.add_argument("--version", action="version", version=__version__)
    return p


def _run_check(args, root: Path) -> int:
    if args.all:
        manifests = sorted((root / "content-raw").glob("*/manifest.json"))
        if not manifests:
            print("import_chatgpt: no content-raw/*/manifest.json found", file=sys.stderr)
            return 0
    elif args.manifest:
        manifests = [args.manifest]
    elif args.lesson_id:
        if not LESSON_RE.match(args.lesson_id):
            print("import_chatgpt: --lesson-id must match [a-z0-9][a-z0-9-]*", file=sys.stderr)
            return 2
        manifests = [root / "content-raw" / args.lesson_id / "manifest.json"]
    else:
        print("import_chatgpt: --check needs --all, --manifest or --lesson-id", file=sys.stderr)
        return 2
    failures = []
    for m in manifests:
        failures.extend(check_manifest(m, root))
    for f in failures:
        print(f)
    if failures:
        return 1
    print(f"import_chatgpt: {len(manifests)} manifest(s) match", file=sys.stderr)
    return 0


def _run_convert(args, root: Path) -> int:
    if args.input is None or not args.segment:
        print("import_chatgpt: input file and --segment are required", file=sys.stderr)
        return 2
    if not SEGMENT_RE.match(args.segment):
        print("import_chatgpt: --segment must match [A-Za-z0-9][A-Za-z0-9_.-]*", file=sys.stderr)
        return 2
    if args.lesson_id and not LESSON_RE.match(args.lesson_id):
        print("import_chatgpt: --lesson-id must match [a-z0-9][a-z0-9-]*", file=sys.stderr)
        return 2
    try:
        raw_bytes = args.input.read_bytes()
    except OSError:
        print(f"import_chatgpt: cannot read {args.input.name}", file=sys.stderr)
        return 2
    image_map, map_sha = load_image_map(args.image_map, Path.cwd())
    visual_map, visual_sha = load_visual_map(args.visual_map, Path.cwd())
    conv = convert(
        raw_bytes.decode("utf-8"),
        base_level=args.base_level,
        lesson_id=args.lesson_id,
        image_map=image_map,
        visual_map=visual_map,
    )
    if not args.no_lint:
        problems = lint_mdx(conv.body)
        if problems:
            raise LintError(problems)
    fragment = wrap(args.segment, conv.body)

    if args.into:
        existing = args.into.read_text(encoding="utf-8") if args.into.exists() else ""
        atomic_write(args.into, splice(existing, args.segment, fragment))
    elif args.output:
        atomic_write(args.output, fragment + "\n")
    else:
        sys.stdout.write(fragment + "\n")

    if conv.removed_images:
        print(f"import_chatgpt: removed {conv.removed_images} image reference(s) not in the image map", file=sys.stderr)

    if not args.no_sidecar:
        sidecar = args.sidecar or args.input.with_name(args.input.stem + ".import.json")
        meta = {
            "script": "pipeline/import_chatgpt.py",
            "version": __version__,
            "input": _display_path(args.input, root),
            "input_sha256": sha256_bytes(raw_bytes),
            "params": {
                "lesson_id": args.lesson_id,
                "segment": args.segment,
                "base_level": args.base_level,
                "image_map": _display_path(Path(args.image_map), root) if args.image_map else None,
                "image_map_sha256": map_sha,
                "visual_map": _display_path(Path(args.visual_map), root) if args.visual_map else None,
                "visual_map_sha256": visual_sha,
                "visual_map_entries": visual_map,
            },
            "visual_blocks": conv.visual_blocks,
            "output": _display_path(args.into or args.output, root) if (args.into or args.output) else None,
            "removed_images": conv.removed_images,
        }
        atomic_write(sidecar, json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root = repo_root(args.repo)
    try:
        if args.check:
            return _run_check(args, root)
        if args.all or args.manifest:
            print("import_chatgpt: --all and --manifest only apply with --check", file=sys.stderr)
            return 2
        return _run_convert(args, root)
    except LintError as exc:
        for problem in exc.problems:
            print(f"import_chatgpt: lint: fragment {problem}", file=sys.stderr)
        print("import_chatgpt: error: leftover DIL tags or template syntax; nothing written", file=sys.stderr)
        return 1
    except VisualError as exc:
        print(f"import_chatgpt: error: {exc}", file=sys.stderr)
        return 1
    except ImportError_ as exc:
        print(f"import_chatgpt: error: {exc}", file=sys.stderr)
        return 2
    except UnicodeDecodeError:
        print("import_chatgpt: error: input is not valid UTF-8", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
