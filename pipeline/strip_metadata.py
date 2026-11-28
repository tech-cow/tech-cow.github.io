#!/usr/bin/env python3
"""Remove metadata from PNG, JPEG, WebP and SVG images.

Images published on the site (frames, ChatGPT figures, diagrams) must not
carry camera data, editor paths, author names or timestamps. This script
drops metadata containers and keeps everything needed to render the image.

What is removed:
  PNG   every ancillary chunk that is not on the rendering whitelist
        (tEXt, zTXt, iTXt, eXIf, tIME and any unknown ancillary chunk).
        Whitelist: IHDR PLTE IDAT IEND tRNS cHRM gAMA iCCP sBIT sRGB pHYs
        bKGD hIST sPLT cICP mDCv cLLi acTL fcTL fdAT. Unknown critical
        chunks are kept so the image never breaks.
  JPEG  APP1 to APP15 and COM segments, except the APP2 ICC profile and the
        APP14 Adobe color-transform segment (needed to render colors). APP0
        (JFIF) and the scan data up to EOI are copied byte for byte; anything
        after EOI (embedded second images, motion-photo trailers, their EXIF)
        is dropped.
  WebP  EXIF and XMP chunks; the VP8X flags for EXIF (0x08) and XMP (0x04)
        are cleared and the RIFF size is recomputed.
  SVG   <metadata> elements, XML comments, sodipodi:* and inkscape:*
        elements and attributes, and their xmlns declarations. All other
        bytes are kept as they are.

Usage:
  strip_metadata.py <input> [-o <output>]

Without -o the input file is rewritten in place (temporary file plus atomic
rename). The format is detected from magic bytes, then from the extension.

Exit codes:
  0  success
  1  input could not be read or output could not be written
  2  usage error or unsupported format
  3  malformed image (structure could not be parsed)
"""

from __future__ import annotations

import argparse
import os
import re
import struct
import sys
import tempfile
from pathlib import Path

__version__ = "1.0.0"

KINDS = ("png", "jpeg", "webp", "svg")


class UnsupportedFormat(ValueError):
    """The input is not one of the supported image formats."""


class MalformedImage(ValueError):
    """The input looks like a supported format but cannot be parsed."""


# PNG

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_KEEP = frozenset(
    {
        b"IHDR", b"PLTE", b"IDAT", b"IEND",
        b"tRNS", b"cHRM", b"gAMA", b"iCCP", b"sBIT", b"sRGB", b"pHYs",
        b"bKGD", b"hIST", b"sPLT", b"cICP", b"mDCv", b"cLLi",
        b"acTL", b"fcTL", b"fdAT",
    }
)


def _strip_png(data: bytes) -> bytes:
    if not data.startswith(PNG_SIGNATURE):
        raise MalformedImage("missing PNG signature")
    out = [PNG_SIGNATURE]
    pos = len(PNG_SIGNATURE)
    seen_iend = False
    while pos < len(data):
        if pos + 8 > len(data):
            raise MalformedImage("truncated PNG chunk header")
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        ctype = data[pos + 4:pos + 8]
        end = pos + 12 + length
        if end > len(data):
            raise MalformedImage("truncated PNG chunk %r" % ctype)
        critical = not (ctype[0] & 0x20)  # lowercase first letter means ancillary
        if ctype in PNG_KEEP or critical:
            out.append(data[pos:end])
        pos = end
        if ctype == b"IEND":
            seen_iend = True
            break
    if not seen_iend:
        raise MalformedImage("PNG has no IEND chunk")
    return b"".join(out)


# JPEG

def _keep_jpeg_app(marker: int, payload: bytes) -> bool:
    """Color data needed to render, not metadata: ICC profile and Adobe transform flag."""
    return (marker == 0xE2 and payload.startswith(b"ICC_PROFILE\x00")) or (
        marker == 0xEE and payload.startswith(b"Adobe")
    )


def _strip_jpeg(data: bytes) -> bytes:
    if not data.startswith(b"\xff\xd8"):
        raise MalformedImage("missing JPEG SOI marker")
    out = [b"\xff\xd8"]
    pos = 2
    n = len(data)
    while pos < n:
        if data[pos] != 0xFF:
            raise MalformedImage("expected JPEG marker at offset %d" % pos)
        # Skip fill bytes (0xFF padding before a marker).
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            raise MalformedImage("truncated JPEG marker")
        marker = data[pos]
        pos += 1
        if marker == 0xD9:  # EOI
            out.append(b"\xff\xd9")
            return b"".join(out)
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:  # standalone markers
            out.append(bytes((0xFF, marker)))
            continue
        if pos + 2 > n:
            raise MalformedImage("truncated JPEG segment length")
        (length,) = struct.unpack(">H", data[pos:pos + 2])
        if length < 2 or pos + length > n:
            raise MalformedImage("bad JPEG segment length")
        segment = bytes((0xFF, marker)) + data[pos:pos + length]
        pos += length
        if marker == 0xDA:  # SOS: entropy coded data follows, copy verbatim up to EOI
            out.append(segment)
            # In scan data 0xFF is always followed by 0x00 or a marker, so the first FF D9 is EOI.
            eoi = data.find(b"\xff\xd9", pos)
            out.append(data[pos:] if eoi < 0 else data[pos:eoi + 2])
            return b"".join(out)
        if _keep_jpeg_app(marker, segment[4:]):
            out.append(segment)
            continue
        if 0xE1 <= marker <= 0xEF or marker == 0xFE:
            continue
        out.append(segment)
    raise MalformedImage("JPEG ended without SOS or EOI")


# WebP

VP8X_FLAG_EXIF = 0x08
VP8X_FLAG_XMP = 0x04


def _strip_webp(data: bytes) -> bytes:
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        raise MalformedImage("missing RIFF WEBP header")
    (riff_size,) = struct.unpack("<I", data[4:8])
    limit = min(len(data), 8 + riff_size)
    chunks = []
    pos = 12
    while pos < limit:
        if pos + 8 > limit:
            raise MalformedImage("truncated WebP chunk header")
        fourcc = data[pos:pos + 4]
        (size,) = struct.unpack("<I", data[pos + 4:pos + 8])
        payload_end = pos + 8 + size
        if payload_end > limit:
            raise MalformedImage("truncated WebP chunk %r" % fourcc)
        payload = data[pos + 8:payload_end]
        pos = payload_end + (size & 1)
        if fourcc in (b"EXIF", b"XMP "):
            continue
        if fourcc == b"VP8X" and payload:
            flags = payload[0] & ~(VP8X_FLAG_EXIF | VP8X_FLAG_XMP) & 0xFF
            payload = bytes((flags,)) + payload[1:]
        chunks.append((fourcc, payload))
    body = bytearray(b"WEBP")
    for fourcc, payload in chunks:
        body += fourcc + struct.pack("<I", len(payload)) + payload
        if len(payload) & 1:
            body += b"\x00"
    return b"RIFF" + struct.pack("<I", len(body)) + bytes(body)


# SVG

_SVG_COMMENT = re.compile(r"<!--.*?-->", re.S)
_SVG_METADATA = re.compile(
    r"<metadata\b[^>]*/>|<metadata\b[^>]*>.*?</metadata\s*>", re.S
)
_SVG_EDITOR_SELF_CLOSING = re.compile(
    r"<(?:sodipodi|inkscape):[\w.-]+\b[^>]*/>", re.S
)
_SVG_EDITOR_PAIRED = re.compile(
    r"<((?:sodipodi|inkscape):[\w.-]+)\b[^>]*>.*?</\1\s*>", re.S
)
_SVG_TAG = re.compile(r"<[A-Za-z][^>]*>", re.S)
_SVG_EDITOR_ATTR = re.compile(
    r"\s+(?:xmlns:(?:sodipodi|inkscape)|(?:sodipodi|inkscape):[\w.-]+)"
    r"\s*=\s*(?:\"[^\"]*\"|'[^']*')",
    re.S,
)


def _strip_svg(data: bytes) -> bytes:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise MalformedImage("SVG is not valid UTF-8") from exc
    text = _SVG_COMMENT.sub("", text)
    text = _SVG_METADATA.sub("", text)
    text = _SVG_EDITOR_SELF_CLOSING.sub("", text)
    text = _SVG_EDITOR_PAIRED.sub("", text)
    text = _SVG_TAG.sub(lambda m: _SVG_EDITOR_ATTR.sub("", m.group(0)), text)
    return text.encode("utf-8")


_STRIPPERS = {
    "png": _strip_png,
    "jpeg": _strip_jpeg,
    "webp": _strip_webp,
    "svg": _strip_svg,
}

_EXTENSIONS = {
    ".png": "png",
    ".jpg": "jpeg",
    ".jpeg": "jpeg",
    ".webp": "webp",
    ".svg": "svg",
}


def detect_kind(data: bytes, name: str | os.PathLike | None = None) -> str:
    """Return one of KINDS, using magic bytes first and the extension second."""
    if data.startswith(PNG_SIGNATURE):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    head = data[:4096].lstrip(b"\xef\xbb\xbf").lstrip()
    if head.startswith(b"<") and b"<svg" in head:
        return "svg"
    if name is not None:
        kind = _EXTENSIONS.get(Path(name).suffix.lower())
        if kind:
            return kind
    raise UnsupportedFormat("unsupported image format")


def strip_bytes(data: bytes, kind: str) -> bytes:
    """Return data with metadata removed. kind is one of KINDS."""
    try:
        stripper = _STRIPPERS[kind]
    except KeyError:
        raise UnsupportedFormat("unsupported image format: %s" % kind) from None
    return stripper(data)


def strip_file(src: str | os.PathLike, dst: str | os.PathLike | None = None) -> Path:
    """Strip metadata from src. Writes dst, or rewrites src when dst is None.

    The write goes through a temporary file in the destination directory and
    an atomic rename. Returns the destination path.
    """
    src = Path(src)
    data = src.read_bytes()
    cleaned = strip_bytes(data, detect_kind(data, src))
    target = Path(dst) if dst is not None else src
    target.parent.mkdir(parents=True, exist_ok=True)
    # mkstemp creates 0600; keep the source file's permissions so public images stay readable.
    mode = src.stat().st_mode & 0o777
    fd, tmp = tempfile.mkstemp(prefix=".strip-", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(cleaned)
        os.chmod(tmp, mode)
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Remove metadata from PNG, JPEG, WebP and SVG images.",
        epilog="Exit codes: 0 ok, 1 I/O error, 2 usage or unsupported format, 3 malformed image.",
    )
    parser.add_argument("input", help="image file to clean")
    parser.add_argument("-o", "--output", help="write here instead of rewriting the input in place")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)
    try:
        strip_file(args.input, args.output)
    except UnsupportedFormat as exc:
        print("strip_metadata: %s: %s" % (args.input, exc), file=sys.stderr)
        return 2
    except MalformedImage as exc:
        print("strip_metadata: %s: %s" % (args.input, exc), file=sys.stderr)
        return 3
    except OSError as exc:
        print("strip_metadata: %s" % exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
