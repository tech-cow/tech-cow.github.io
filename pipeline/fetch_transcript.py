#!/usr/bin/env python3
"""Fetch English subtitles for a lesson video with yt-dlp and normalize them.

Transcripts are private input for content generation. They are written only
to $LS_PRIVATE_DIR/<lesson-id>/transcript.json (default: .cache/lessons/ in
the main checkout) and are never committed or published.

Track preference: manual "en", then "en-orig", then automatic "en". When
yt-dlp reports HTTP 429 the download is retried with exponential backoff, at
most 3 times, and retries ask only for "en-orig".

Output format (transcript.json):
  [{"start": 12.34, "end": 15.0, "text": "..."}, ...]   seconds, 3 decimals

Usage:
  fetch_transcript.py <lesson-id> --url <video-url>
  fetch_transcript.py <lesson-id> --from <sec> --to <sec>
  fetch_transcript.py <lesson-id> --url <video-url> --from 1:02:00 --to 1:05:30

--from/--to print the segments overlapping that window to stdout as plain
text, one "[mm:ss] text" line per segment ("[h:mm:ss]" past one hour). They
read an existing transcript.json unless --url is also given. Times accept
seconds, mm:ss or hh:mm:ss.

Exit codes:
  0  success
  1  input error (transcript.json missing or unreadable, bad time range)
  2  usage error
  3  yt-dlp failed (not installed, bad URL, unexpected error)
  4  still rate limited (HTTP 429) after 3 retries
  5  the video has no English subtitles
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

__version__ = "1.0.0"

MAX_RETRIES = 3
DEFAULT_BACKOFF = 5.0
SUB_FORMAT = "json3/vtt"
SUB_PREFIX = "subs"

EXIT_OK = 0
EXIT_INPUT = 1
EXIT_USAGE = 2
EXIT_YTDLP = 3
EXIT_RATE_LIMITED = 4
EXIT_NO_SUBS = 5


class YtDlpError(Exception):
    def __init__(self, message: str, rate_limited: bool = False):
        super().__init__(message)
        self.rate_limited = rate_limited


class NoSubtitles(Exception):
    pass


def main_checkout() -> Path:
    out = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return Path(out).parent


def private_dir() -> Path:
    env = os.environ.get("LS_PRIVATE_DIR")
    return Path(env) if env else main_checkout() / ".cache" / "lessons"


# yt-dlp

def _run_ytdlp(args: list[str]) -> subprocess.CompletedProcess:
    try:
        proc = subprocess.run(["yt-dlp", *args], capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise YtDlpError("yt-dlp is not installed") from exc
    if proc.returncode != 0:
        stderr = proc.stderr or ""
        limited = "HTTP Error 429" in stderr or re.search(r"\b429\b", stderr) is not None
        last = stderr.strip().splitlines()[-1] if stderr.strip() else "exit %d" % proc.returncode
        raise YtDlpError(last, rate_limited=limited)
    return proc


def choose_track(info: dict) -> tuple[str, bool]:
    """Return (language, is_automatic) following the preference order."""
    manual = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}
    if "en" in manual:
        return "en", False
    if "en-orig" in manual:
        return "en-orig", False
    if "en-orig" in auto:
        return "en-orig", True
    if "en" in auto:
        return "en", True
    raise NoSubtitles("no English subtitles")


def _download_args(url: str, outdir: Path, lang: str, flags: list[str]) -> list[str]:
    return [
        "--skip-download", *flags,
        "--sub-langs", lang,
        "--sub-format", SUB_FORMAT,
        "--no-progress",
        "-o", str(outdir / ("%s.%%(ext)s" % SUB_PREFIX)),
        "--", url,  # "--": a value starting with "-" is never read as a yt-dlp option
    ]


def _clear_raw_subs(outdir: Path) -> None:
    for old in outdir.glob(SUB_PREFIX + ".*"):
        if old.suffix in (".json3", ".vtt"):
            old.unlink()


def _find_raw_subs(outdir: Path) -> Path:
    found = sorted(p for p in outdir.glob(SUB_PREFIX + ".*") if p.suffix in (".json3", ".vtt"))
    if not found:
        raise NoSubtitles("yt-dlp wrote no subtitle file")
    return found[0]


def download_subtitles(url: str, outdir: Path, backoff: float = DEFAULT_BACKOFF) -> Path:
    """Download the preferred English track into outdir and return its path."""
    outdir.mkdir(parents=True, exist_ok=True)
    _clear_raw_subs(outdir)
    try:
        info = json.loads(_run_ytdlp(["--dump-single-json", "--skip-download", "--no-warnings", "--", url]).stdout)
        lang, automatic = choose_track(info)
        flags = ["--write-auto-subs"] if automatic else ["--write-subs"]
        _run_ytdlp(_download_args(url, outdir, lang, flags))
        return _find_raw_subs(outdir)
    except YtDlpError as exc:
        if not exc.rate_limited:
            raise
    except json.JSONDecodeError as exc:
        raise YtDlpError("yt-dlp printed invalid JSON") from exc

    for attempt in range(MAX_RETRIES):
        delay = backoff * (2 ** attempt)
        print("fetch_transcript: HTTP 429, retry %d/%d in %.0fs (en-orig only)"
              % (attempt + 1, MAX_RETRIES, delay), file=sys.stderr)
        time.sleep(delay)
        try:
            _run_ytdlp(_download_args(url, outdir, "en-orig", ["--write-subs", "--write-auto-subs"]))
        except YtDlpError as exc:
            if exc.rate_limited:
                continue
            raise
        return _find_raw_subs(outdir)
    raise YtDlpError("still rate limited after %d retries" % MAX_RETRIES, rate_limited=True)


# Parsing

def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def parse_json3(raw: str) -> list[dict]:
    data = json.loads(raw)
    segments = []
    for event in data.get("events", []):
        segs = event.get("segs")
        if not segs:
            continue
        text = _clean_text("".join(s.get("utf8", "") for s in segs))
        if not text:
            continue
        start = event.get("tStartMs", 0) / 1000.0
        end = start + event.get("dDurationMs", 0) / 1000.0
        segments.append({"start": round(start, 3), "end": round(end, 3), "text": text})
    return segments


_VTT_TIME = re.compile(
    r"((?:\d+:)?\d{1,2}:\d{2}[.,]\d{3})\s+-->\s+((?:\d+:)?\d{1,2}:\d{2}[.,]\d{3})"
)


def _vtt_seconds(stamp: str) -> float:
    parts = stamp.replace(",", ".").split(":")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    return seconds


def parse_vtt(raw: str) -> list[dict]:
    """Parse WebVTT. Rolling automatic captions repeat the previous line in
    each cue; lines already emitted by the previous cue are dropped."""
    segments = []
    previous_lines: list[str] = []
    for block in re.split(r"\n\s*\n", raw.replace("\r\n", "\n")):
        lines = block.strip("\n").split("\n")
        for i, line in enumerate(lines):
            match = _VTT_TIME.search(line)
            if match:
                break
        else:
            continue
        start, end = _vtt_seconds(match.group(1)), _vtt_seconds(match.group(2))
        cue_lines = [_clean_text(re.sub(r"<[^>]+>", "", l)) for l in lines[i + 1:]]
        cue_lines = [l for l in cue_lines if l]
        new_lines = [l for l in cue_lines if l not in previous_lines]
        if cue_lines:
            previous_lines = cue_lines
        text = " ".join(new_lines)
        if text:
            segments.append({"start": round(start, 3), "end": round(end, 3), "text": text})
    return segments


def parse_subtitles(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix == ".json3":
        return parse_json3(raw)
    return parse_vtt(raw)


def write_json_atomic(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".transcript-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=1)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


# Export

def parse_time(value: str) -> float:
    """Accept seconds ("75.5"), mm:ss or hh:mm:ss."""
    parts = value.strip().split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError("bad time: %s" % value)
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    if seconds < 0:
        raise ValueError("bad time: %s" % value)
    return seconds


def format_stamp(seconds: float) -> str:
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return "[%d:%02d:%02d]" % (h, m, s)
    return "[%02d:%02d]" % (m, s)


def export_range(segments: list[dict], start: float, end: float) -> str:
    lines = [
        "%s %s" % (format_stamp(seg["start"]), seg["text"])
        for seg in segments
        if seg["end"] > start and seg["start"] < end
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch English subtitles with yt-dlp into $LS_PRIVATE_DIR/<lesson-id>/transcript.json, "
                    "or print a time window as plain text.",
        epilog="Exit codes: 0 ok, 1 input error, 2 usage, 3 yt-dlp failed, 4 rate limited after retries, "
               "5 no English subtitles.",
    )
    parser.add_argument("lesson_id", help="lesson id, for example self-attention")
    parser.add_argument("--url", help="video URL to fetch subtitles from")
    parser.add_argument("--from", dest="start", help="window start (seconds, mm:ss or hh:mm:ss)")
    parser.add_argument("--to", dest="end", help="window end (seconds, mm:ss or hh:mm:ss)")
    parser.add_argument("--backoff", type=float, default=DEFAULT_BACKOFF,
                        help="first 429 backoff in seconds, doubled each retry (default %(default)s)")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)

    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", args.lesson_id):
        parser.error("lesson id must be lowercase letters, digits and hyphens")
    if (args.start is None) != (args.end is None):
        parser.error("--from and --to must be given together")
    if args.url is None and args.start is None:
        parser.error("give --url to fetch, --from/--to to export, or both")

    window = None
    if args.start is not None:
        try:
            window = (parse_time(args.start), parse_time(args.end))
        except ValueError as exc:
            print("fetch_transcript: %s" % exc, file=sys.stderr)
            return EXIT_INPUT
        if window[1] <= window[0]:
            print("fetch_transcript: --to must be after --from", file=sys.stderr)
            return EXIT_INPUT

    lesson_dir = private_dir() / args.lesson_id
    transcript_path = lesson_dir / "transcript.json"

    if args.url is not None:
        try:
            raw_path = download_subtitles(args.url, lesson_dir, backoff=args.backoff)
            segments = parse_subtitles(raw_path)
        except YtDlpError as exc:
            print("fetch_transcript: yt-dlp: %s" % exc, file=sys.stderr)
            return EXIT_RATE_LIMITED if exc.rate_limited else EXIT_YTDLP
        except NoSubtitles as exc:
            print("fetch_transcript: %s" % exc, file=sys.stderr)
            return EXIT_NO_SUBS
        except (ValueError, OSError) as exc:
            print("fetch_transcript: could not parse subtitles: %s" % exc, file=sys.stderr)
            return EXIT_YTDLP
        if not segments:
            print("fetch_transcript: subtitle file has no text", file=sys.stderr)
            return EXIT_NO_SUBS
        write_json_atomic(transcript_path, segments)
        print("fetch_transcript: wrote %d segments for %s" % (len(segments), args.lesson_id), file=sys.stderr)

    if window is not None:
        try:
            segments = json.loads(transcript_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print("fetch_transcript: cannot read transcript for %s: %s" % (args.lesson_id, exc), file=sys.stderr)
            return EXIT_INPUT
        sys.stdout.write(export_range(segments, *window))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
