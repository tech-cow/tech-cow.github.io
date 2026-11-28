import contextlib
import io
import os
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import strip_metadata as sm  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "strip_metadata"


def png_chunk(ctype: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)


def make_png(extra: list[bytes]) -> bytes:
    ihdr = png_chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    idat = png_chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00"))
    iend = png_chunk(b"IEND", b"")
    return sm.PNG_SIGNATURE + ihdr + b"".join(extra) + idat + iend


def jpeg_segment(marker: int, payload: bytes) -> bytes:
    return bytes((0xFF, marker)) + struct.pack(">H", len(payload) + 2) + payload


def make_jpeg(segments: list[bytes]) -> bytes:
    app0 = jpeg_segment(0xE0, b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00")
    dqt = jpeg_segment(0xDB, b"\x00" + bytes(range(64)))
    sos = jpeg_segment(0xDA, b"\x01\x01\x00\x00\x3f\x00")
    # Entropy data deliberately contains bytes that look like markers.
    scan = b"\x12\x34\xff\x00\xff\xe1\x56\xff\xd0\x78"
    return b"\xff\xd8" + app0 + b"".join(segments) + dqt + sos + scan + b"\xff\xd9"


def riff_chunk(fourcc: bytes, payload: bytes) -> bytes:
    pad = b"\x00" if len(payload) & 1 else b""
    return fourcc + struct.pack("<I", len(payload)) + payload + pad


def make_webp(chunks: list[bytes]) -> bytes:
    body = b"WEBP" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def vp8x(flags: int) -> bytes:
    return riff_chunk(b"VP8X", bytes((flags, 0, 0, 0)) + b"\x00\x00\x00" + b"\x00\x00\x00")


def iter_riff(data: bytes):
    pos = 12
    while pos < len(data):
        fourcc = data[pos:pos + 4]
        (size,) = struct.unpack("<I", data[pos + 4:pos + 8])
        yield fourcc, data[pos + 8:pos + 8 + size]
        pos += 8 + size + (size & 1)


class PngTests(unittest.TestCase):
    def test_removes_text_chunks_and_keeps_render_chunks(self):
        srgb = png_chunk(b"sRGB", b"\x00")
        phys = png_chunk(b"pHYs", struct.pack(">IIB", 2835, 2835, 1))
        text = png_chunk(b"tEXt", b"Author\x00Zhang Weiwei")
        ztxt = png_chunk(b"zTXt", b"Comment\x00\x00" + zlib.compress(b"fictional"))
        itxt = png_chunk(b"iTXt", b"Software\x00\x00\x00\x00\x00ExampleEditor")
        exif = png_chunk(b"eXIf", b"MM\x00*fake")
        time = png_chunk(b"tIME", b"\x07\xea\x0b\x1b\x0c\x00\x00")
        unknown = png_chunk(b"zzZz", b"private")
        src = make_png([srgb, phys, text, ztxt, itxt, exif, time, unknown])
        out = sm.strip_bytes(src, "png")
        self.assertEqual(out, make_png([srgb, phys]))
        self.assertNotIn(b"Zhang", out)

    def test_unknown_critical_chunk_is_kept(self):
        crit = png_chunk(b"ZZZZ", b"x")
        src = make_png([crit])
        self.assertEqual(sm.strip_bytes(src, "png"), src)

    def test_truncated_png_is_malformed(self):
        src = make_png([])[:-6]
        with self.assertRaises(sm.MalformedImage):
            sm.strip_bytes(src, "png")


class JpegTests(unittest.TestCase):
    def test_removes_app1_to_app15_and_com(self):
        exif = jpeg_segment(0xE1, b"Exif\x00\x00Zhang Weiwei camera")
        xmp = jpeg_segment(0xE1, b"http://ns.adobe.com/xap/1.0/\x00<x/>")
        app2 = jpeg_segment(0xE2, b"ICC_PROFILE\x00")
        app13 = jpeg_segment(0xED, b"Photoshop 3.0\x00")
        app15 = jpeg_segment(0xEF, b"vendor")
        com = jpeg_segment(0xFE, b"made by Zhang Weiwei")
        src = make_jpeg([exif, xmp, app13, app15, com])
        out = sm.strip_bytes(src, "jpeg")
        self.assertEqual(out, make_jpeg([]))
        self.assertNotIn(b"Zhang", out)
        self.assertIn(b"JFIF", out)

    def test_keeps_icc_profile_and_adobe_segments(self):
        icc = jpeg_segment(0xE2, b"ICC_PROFILE\x00\x01\x01data")
        adobe = jpeg_segment(0xEE, b"Adobe\x00\x64\x00\x00\x00\x00\x02")
        other_app2 = jpeg_segment(0xE2, b"MPF\x00secondary image index")
        src = make_jpeg([icc, adobe, other_app2])
        self.assertEqual(sm.strip_bytes(src, "jpeg"), make_jpeg([icc, adobe]))

    def test_data_after_eoi_is_dropped(self):
        clean = make_jpeg([])
        trailer = b"\xff\xd8\xff\xe1\x00\x10Exif\x00\x00GPS Zhang"  # embedded second image with EXIF
        out = sm.strip_bytes(clean + trailer, "jpeg")
        self.assertEqual(out, clean)
        self.assertNotIn(b"GPS", out)

    def test_scan_data_is_copied_verbatim(self):
        src = make_jpeg([])
        self.assertEqual(sm.strip_bytes(src, "jpeg"), src)

    def test_fill_bytes_before_marker(self):
        com = jpeg_segment(0xFE, b"note")
        src = make_jpeg([b"\xff" + com])
        self.assertEqual(sm.strip_bytes(src, "jpeg"), make_jpeg([]))

    def test_bad_length_is_malformed(self):
        with self.assertRaises(sm.MalformedImage):
            sm.strip_bytes(b"\xff\xd8\xff\xe1\xff\xff", "jpeg")


class WebpTests(unittest.TestCase):
    def test_removes_exif_xmp_and_fixes_flags_and_size(self):
        iccp = riff_chunk(b"ICCP", b"icc")
        vp8l = riff_chunk(b"VP8L", b"\x2f\x00\x00\x00\x00")
        exif = riff_chunk(b"EXIF", b"MM\x00*Zhang Weiwei")
        xmp = riff_chunk(b"XMP ", b"<x:xmpmeta>Zhang</x:xmpmeta>")
        flags = 0x20 | 0x08 | 0x04 | 0x10  # ICC, EXIF, XMP, alpha
        src = make_webp([vp8x(flags), iccp, vp8l, exif, xmp])
        out = sm.strip_bytes(src, "webp")
        self.assertNotIn(b"Zhang", out)
        (riff_size,) = struct.unpack("<I", out[4:8])
        self.assertEqual(riff_size, len(out) - 8)
        chunks = list(iter_riff(out))
        self.assertEqual([c[0] for c in chunks], [b"VP8X", b"ICCP", b"VP8L"])
        self.assertEqual(chunks[0][1][0], 0x20 | 0x10)
        self.assertEqual(out, make_webp([vp8x(0x30), iccp, vp8l]))

    def test_simple_webp_unchanged(self):
        src = make_webp([riff_chunk(b"VP8 ", b"\x00" * 10)])
        self.assertEqual(sm.strip_bytes(src, "webp"), src)

    def test_truncated_chunk_is_malformed(self):
        broken = make_webp([b"VP8 " + struct.pack("<I", 100) + b"\x00" * 10])
        with self.assertRaises(sm.MalformedImage):
            sm.strip_bytes(broken, "webp")


class SvgTests(unittest.TestCase):
    def test_strips_editor_data(self):
        src = (FIXTURES / "editor.svg").read_bytes()
        out = sm.strip_bytes(src, "svg").decode()
        self.assertEqual(out, (FIXTURES / "editor.expected.svg").read_text())

    def test_plain_svg_unchanged(self):
        src = b'<svg xmlns="http://www.w3.org/2000/svg"><rect width="1" height="1"/></svg>\n'
        self.assertEqual(sm.strip_bytes(src, "svg"), src)


class DetectAndCliTests(unittest.TestCase):
    def setUp(self):
        stderr = contextlib.redirect_stderr(io.StringIO())
        stderr.__enter__()
        self.addCleanup(stderr.__exit__, None, None, None)

    def test_detect_kind(self):
        self.assertEqual(sm.detect_kind(make_png([])), "png")
        self.assertEqual(sm.detect_kind(make_jpeg([])), "jpeg")
        self.assertEqual(sm.detect_kind(make_webp([])), "webp")
        self.assertEqual(sm.detect_kind(b'<?xml version="1.0"?>\n<svg/>'), "svg")
        self.assertEqual(sm.detect_kind(b"", "x.SVG"), "svg")
        with self.assertRaises(sm.UnsupportedFormat):
            sm.detect_kind(b"GIF89a", "x.gif")

    def test_in_place_rewrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.png"
            path.write_bytes(make_png([png_chunk(b"tEXt", b"k\x00v")]))
            self.assertEqual(sm.main([str(path)]), 0)
            self.assertEqual(path.read_bytes(), make_png([]))
            self.assertEqual(os.listdir(tmp), ["a.png"])

    def test_permissions_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.png"
            path.write_bytes(make_png([png_chunk(b"tEXt", b"k\x00v")]))
            os.chmod(path, 0o644)
            self.assertEqual(sm.main([str(path)]), 0)
            self.assertEqual(path.stat().st_mode & 0o777, 0o644)

    def test_output_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "a.jpg"
            dst = Path(tmp) / "out" / "b.jpg"
            original = make_jpeg([jpeg_segment(0xFE, b"c")])
            src.write_bytes(original)
            self.assertEqual(sm.main([str(src), "-o", str(dst)]), 0)
            self.assertEqual(src.read_bytes(), original)
            self.assertEqual(dst.read_bytes(), make_jpeg([]))

    def test_unsupported_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.gif"
            path.write_bytes(b"GIF89a")
            self.assertEqual(sm.main([str(path)]), 2)

    def test_malformed_exits_3(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.png"
            path.write_bytes(sm.PNG_SIGNATURE + b"\x00\x00")
            self.assertEqual(sm.main([str(path)]), 3)

    def test_missing_file_exits_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(sm.main([str(Path(tmp) / "none.png")]), 1)


if __name__ == "__main__":
    unittest.main()
