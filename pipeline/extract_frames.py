#!/usr/bin/env python3
"""Download a lesson video (720p at most) and grab WebP frames at timestamps.

The video is private input. It is downloaded with yt-dlp to
$LS_PRIVATE_DIR/<lesson-id>/video.<ext> (default: .cache/lessons/ in the main
checkout) and reused when it already exists. Frames are cut with ffmpeg
(encoded to WebP with cwebp when installed, otherwise ffmpeg),
written as WebP to the output directory and cleaned with strip_metadata.

Frame names carry the timestamp, for example frame-01h02m13s.webp
(fractions of a second are dropped from the name only).

Usage:
  extract_frames.py <lesson-id> --url <video-url> --out <dir> 1:02:13 75 03:20
  extract_frames.py <lesson-id> --out <dir> --timestamps-file <file>

Timestamps accept seconds, mm:ss or hh:mm:ss. A timestamps file holds one
per line; blank lines and lines starting with # are ignored. --url is only
needed when the video is not cached yet.

Exit codes:
  0  success
  1  input error (bad or missing timestamps, no cached video and no --url)
  2  usage error
  3  yt-dlp failed or is not installed
  4  ffmpeg or cwebp failed or is not installed
  5  metadata could not be stripped from a frame
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import strip_metadata  # sibling module; the script directory is on sys.path

__version__ = "1.0.0"

VIDEO_FORMAT = "bv*[height<=720]+ba/b[height<=720]"
WEBP_QUALITY = 85
UNFINISHED_RE = re.compile(r"^video\.(?:f\d+|temp)\.|\.part-Frag\d*$|\.part$")
PARTIAL_SUFFIXES = (".part", ".ytdl", ".temp", ".tmp")

EXIT_OK = 0
EXIT_INPUT = 1
EXIT_USAGE = 2
EXIT_YTDLP = 3
EXIT_FFMPEG = 4
EXIT_STRIP = 5


class StepError(Exception):
    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.code = code


def main_checkout() -> Path:
    out = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return Path(out).parent


def private_dir() -> Path:
    env = os.environ.get("LS_PRIVATE_DIR")
    return Path(env) if env else main_checkout() / ".cache" / "lessons"


def parse_timestamp(value: str) -> float:
    """Accept seconds ("75", "75.5"), mm:ss or hh:mm:ss."""
    text = value.strip()
    if not re.fullmatch(r"\d+(?:\.\d+)?|\d+:\d{1,2}(?:\.\d+)?|\d+:\d{1,2}:\d{1,2}(?:\.\d+)?", text):
        raise ValueError("bad timestamp: %r" % value)
    seconds = 0.0
    for part in text.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def frame_name(seconds: float) -> str:
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return "frame-%02dh%02dm%02ds.webp" % (h, m, s)


def read_timestamps_file(path: Path) -> list[str]:
    values = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            values.append(line)
    return values


def find_video(lesson_dir: Path) -> Path | None:
    if not lesson_dir.is_dir():
        return None
    for path in sorted(lesson_dir.glob("video.*")):
        # Interrupted downloads leave per-format pieces (video.f140.m4a), fragments
        # (video.mp4.part-Frag3) and temp merges (video.temp.mp4); none is the video.
        if path.is_file() and not path.name.endswith(PARTIAL_SUFFIXES) and not UNFINISHED_RE.search(path.name):
            return path
    return None


def ensure_video(lesson_dir: Path, url: str | None) -> Path:
    video = find_video(lesson_dir)
    if video is not None:
        return video
    if not url:
        raise StepError("no cached video in the private dir; pass --url", EXIT_INPUT)
    lesson_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "yt-dlp", "-f", VIDEO_FORMAT,
        "--merge-output-format", "mp4",
        "--no-progress", "--no-playlist",
        "-o", str(lesson_dir / "video.%(ext)s"),
        "--", url,  # "--": a value starting with "-" is never read as a yt-dlp option
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise StepError("yt-dlp is not installed", EXIT_YTDLP) from exc
    if proc.returncode != 0:
        raise StepError("yt-dlp failed: %s" % _last_line(proc.stderr, proc.returncode), EXIT_YTDLP)
    video = find_video(lesson_dir)
    if video is None:
        raise StepError("yt-dlp finished but no video file was found", EXIT_YTDLP)
    return video


def _last_line(stderr: str | None, code: int) -> str:
    text = (stderr or "").strip()
    return text.splitlines()[-1] if text else "exit %d" % code


def _run_tool(cmd: list[str], what: str) -> None:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise StepError("%s is not installed" % cmd[0], EXIT_FFMPEG) from exc
    if proc.returncode != 0:
        raise StepError("%s failed at %s: %s" % (cmd[0], what, _last_line(proc.stderr, proc.returncode)), EXIT_FFMPEG)


def grab_frame(video: Path, seconds: float, out_path: Path) -> None:
    """Cut one frame to a temporary PNG, encode it as WebP, strip metadata.

    Some ffmpeg builds ship without a WebP encoder, so encoding uses cwebp
    when it is installed and falls back to ffmpeg otherwise.
    """
    png = out_path.with_name("." + out_path.stem + ".tmp.png")
    try:
        _run_tool([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-ss", "%.3f" % seconds,
            "-i", str(video),
            "-frames:v", "1",
            "-map_metadata", "-1",
            str(png),
        ], out_path.name)
        if shutil.which("cwebp"):
            encode = ["cwebp", "-quiet", "-q", str(WEBP_QUALITY), "-metadata", "none", str(png), "-o", str(out_path)]
        else:
            encode = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(png),
                      "-quality", str(WEBP_QUALITY), "-map_metadata", "-1", str(out_path)]
        _run_tool(encode, out_path.name)
    finally:
        if png.exists():
            png.unlink()
    if not out_path.exists():
        raise StepError("no frame was written for %s" % out_path.name, EXIT_FFMPEG)
    try:
        strip_metadata.strip_file(out_path)
    except (ValueError, OSError) as exc:
        raise StepError("could not strip metadata from %s: %s" % (out_path.name, exc), EXIT_STRIP) from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download a lesson video (720p max) into the private dir and grab WebP frames.",
        epilog="Exit codes: 0 ok, 1 input error, 2 usage, 3 yt-dlp failed, 4 ffmpeg/cwebp failed, 5 metadata strip failed.",
    )
    parser.add_argument("lesson_id", help="lesson id, for example self-attention")
    parser.add_argument("timestamps", nargs="*", help="seconds, mm:ss or hh:mm:ss")
    parser.add_argument("--out", required=True, help="directory for the WebP frames")
    parser.add_argument("--url", help="video URL, needed only when the video is not cached")
    parser.add_argument("--timestamps-file", help="file with one timestamp per line")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)

    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", args.lesson_id):
        parser.error("lesson id must be lowercase letters, digits and hyphens")

    raw = list(args.timestamps)
    if args.timestamps_file:
        try:
            raw += read_timestamps_file(Path(args.timestamps_file))
        except OSError as exc:
            print("extract_frames: %s" % exc, file=sys.stderr)
            return EXIT_INPUT
    if not raw:
        print("extract_frames: no timestamps given", file=sys.stderr)
        return EXIT_INPUT
    try:
        seconds = [parse_timestamp(v) for v in raw]
    except ValueError as exc:
        print("extract_frames: %s" % exc, file=sys.stderr)
        return EXIT_INPUT

    jobs: dict[str, float] = {}
    for value in seconds:
        name = frame_name(value)
        if name in jobs:
            print("extract_frames: skipping duplicate %s" % name, file=sys.stderr)
            continue
        jobs[name] = value

    out_dir = Path(args.out)
    try:
        video = ensure_video(private_dir() / args.lesson_id, args.url)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, value in jobs.items():
            grab_frame(video, value, out_dir / name)
            print(out_dir / name)
    except StepError as exc:
        print("extract_frames: %s" % exc, file=sys.stderr)
        return exc.code
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
