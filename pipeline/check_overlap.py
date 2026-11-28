#!/usr/bin/env python3
"""Detect long verbatim runs shared by a generated text and a private transcript.

The check lowercases both texts, drops punctuation and compares them word by
word. Any run of at least ``--min-words`` (default 20) consecutive English
words that appears in both texts is a hit. Runs of CJK characters act as word
breakers, so a run never bridges across Chinese text.

The transcript is private input. Output only ever names positions in the
generated text and the overlap length; transcript text is never printed.

Usage:
    check_overlap.py <generated.md> --transcript <transcript.json|transcript.txt>
    check_overlap.py <generated.md> --transcript <file> --min-words 25

The transcript may be the JSON list written by fetch_transcript.py
(``[{"start": .., "end": .., "text": ".."}]``) or plain text. Raw subtitle
files (.vtt, .json3, .srt) are rejected: their timestamps would hide overlaps.

Output (one line per hit):
    <generated>:<line>:<col>: overlap of <n> words (words <a>..<b>)

Exit codes:
    0  no overlap at or above the threshold
    1  at least one overlap found
    2  usage or input error (missing file, unreadable transcript)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

__version__ = "1.0.0"

DEFAULT_MIN_WORDS = 20

# An English word, with internal apostrophes kept together ("don't" -> "dont").
# CJK runs are captured as breaker tokens that never match anything.
_TOKEN_RE = re.compile(
    r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*"
    r"|[　-〿぀-ヿ㐀-䶿一-鿿가-힯＀-￯]+"
)
_BREAK = None  # sentinel token for CJK runs


@dataclass(frozen=True)
class Token:
    word: str | None
    offset: int  # character offset in the source text


@dataclass(frozen=True)
class Hit:
    start: int  # index of first word in the generated token list
    length: int  # number of words
    line: int
    col: int


def tokenize(text: str) -> list[Token]:
    tokens = []
    for m in _TOKEN_RE.finditer(text):
        raw = m.group(0)
        if raw[0].isascii():
            word = raw.lower().replace("'", "").replace("’", "")
            tokens.append(Token(word, m.start()))
        else:
            tokens.append(Token(_BREAK, m.start()))
    return tokens


STAMP_RE = re.compile(r"^\[\d{1,2}(?::\d{2}){1,2}\][ \t]*", re.MULTILINE)
RAW_SUBTITLE_SUFFIXES = {".vtt", ".json3", ".srt", ".srv3", ".ttml"}


def load_transcript(path: Path) -> str:
    if path.suffix.lower() in RAW_SUBTITLE_SUFFIXES:
        # Timestamps in raw subtitle files break every word run, so the check would pass silently.
        raise ValueError(f"{path.suffix} is a raw subtitle file; pass transcript.json from fetch_transcript.py")
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError("transcript JSON must be a list of segments")
        parts = []
        for seg in data:
            if not isinstance(seg, dict) or not isinstance(seg.get("text"), str):
                raise ValueError("each transcript segment needs a string 'text'")
            parts.append(seg["text"])
        return "\n".join(parts)
    # Plain text from `fetch_transcript.py --from/--to` carries a [mm:ss] stamp per segment;
    # the stamp digits would break every word run, so drop them.
    return STAMP_RE.sub(" ", raw)


def _line_col(text: str, offset: int) -> tuple[int, int]:
    line = text.count("\n", 0, offset) + 1
    col = offset - (text.rfind("\n", 0, offset) + 1) + 1
    return line, col


def find_overlaps(generated: str, transcript: str, min_words: int = DEFAULT_MIN_WORDS) -> list[Hit]:
    """Return maximal runs of >= min_words shared words, as positions in ``generated``."""
    if min_words < 1:
        raise ValueError("min_words must be >= 1")
    gen = tokenize(generated)
    ref = [t.word for t in tokenize(transcript)]
    gwords = [t.word for t in gen]

    # Index every min_words-gram of the transcript that contains no breaker.
    index: dict[tuple[str, ...], list[int]] = {}
    for i in range(len(ref) - min_words + 1):
        gram = tuple(ref[i : i + min_words])
        if _BREAK in gram:
            continue
        index.setdefault(gram, []).append(i)

    hits: list[Hit] = []
    i = 0
    n = len(gwords)
    while i <= n - min_words:
        gram = tuple(gwords[i : i + min_words])
        starts = index.get(gram) if _BREAK not in gram else None
        if not starts:
            i += 1
            continue
        best = 0
        for j in starts:
            k = min_words
            while i + k < n and j + k < len(ref) and gwords[i + k] is not _BREAK and gwords[i + k] == ref[j + k]:
                k += 1
            best = max(best, k)
        line, col = _line_col(generated, gen[i].offset)
        hits.append(Hit(start=i, length=best, line=line, col=col))
        i += best  # report each maximal run once
    return hits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Report runs of >= N consecutive English words shared with a private transcript. "
        "Never prints transcript text.",
    )
    parser.add_argument("generated", type=Path, help="generated text (markdown or MDX)")
    parser.add_argument("--transcript", required=True, type=Path, help="transcript.json or plain text (private)")
    parser.add_argument("--min-words", type=int, default=DEFAULT_MIN_WORDS, help="threshold (default 20)")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)

    try:
        generated = args.generated.read_text(encoding="utf-8")
        transcript = load_transcript(args.transcript)
        if len([t for t in tokenize(transcript) if t.word]) < args.min_words:
            raise ValueError("transcript has fewer words than --min-words; wrong or empty file?")
        hits = find_overlaps(generated, transcript, args.min_words)
    except (OSError, ValueError) as exc:
        # Do not echo transcript content; the exception text only names the problem.
        print(f"check_overlap: error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    for h in hits:
        print(f"{args.generated}:{h.line}:{h.col}: overlap of {h.length} words (words {h.start}..{h.start + h.length - 1})")
    if hits:
        print(f"check_overlap: {len(hits)} overlap(s) of >= {args.min_words} words", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
