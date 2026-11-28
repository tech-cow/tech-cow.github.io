import contextlib
import io
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import extract_frames as ef  # noqa: E402

URL = "https://video.example.invalid/watch?v=fictional"


def riff_chunk(fourcc: bytes, payload: bytes) -> bytes:
    pad = b"\x00" if len(payload) & 1 else b""
    return fourcc + struct.pack("<I", len(payload)) + payload + pad


def webp(chunks) -> bytes:
    body = b"WEBP" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


VP8X = riff_chunk(b"VP8X", bytes((0x08, 0, 0, 0)) + b"\x00" * 6)
VP8L = riff_chunk(b"VP8L", b"\x2f\x00\x00\x00\x00")
EXIF = riff_chunk(b"EXIF", b"MM\x00*fictional camera")
FRAME_WITH_EXIF = webp([VP8X, EXIF, VP8L])


class FakeTools:
    def __init__(self, ytdlp_rc=0, ffmpeg_rc=0, missing=()):
        self.calls = []
        self.ytdlp_rc = ytdlp_rc
        self.ffmpeg_rc = ffmpeg_rc
        self.missing = set(missing)

    def __call__(self, cmd, **kwargs):
        self.calls.append(cmd)
        tool = cmd[0]
        if tool in self.missing:
            raise FileNotFoundError(tool)
        if tool == "yt-dlp":
            if self.ytdlp_rc:
                return subprocess.CompletedProcess(cmd, self.ytdlp_rc, "", "ERROR: Video unavailable")
            target = Path(cmd[cmd.index("-o") + 1].replace("%(ext)s", "mp4"))
            target.write_bytes(b"fake video")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if tool in ("ffmpeg", "cwebp"):
            if self.ffmpeg_rc:
                return subprocess.CompletedProcess(cmd, self.ffmpeg_rc, "", "Invalid data")
            target = Path(cmd[-1])
            if target.suffix == ".png":
                assert not (tool == "ffmpeg" and "-ss" not in cmd), cmd
                target.write_bytes(b"\x89PNG fake")
            else:
                source = Path(cmd[cmd.index("-i") + 1] if tool == "ffmpeg" else cmd[-3])
                assert source.read_bytes().startswith(b"\x89PNG"), cmd
                target.write_bytes(FRAME_WITH_EXIF)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise AssertionError("unexpected command %r" % (cmd,))

    def by_tool(self, tool):
        return [c for c in self.calls if c[0] == tool]

    def grabs(self):
        return [c for c in self.calls if c[0] == "ffmpeg" and "-ss" in c]


class HelperTests(unittest.TestCase):
    def test_parse_timestamp(self):
        self.assertEqual(ef.parse_timestamp("75"), 75)
        self.assertEqual(ef.parse_timestamp("75.5"), 75.5)
        self.assertEqual(ef.parse_timestamp("03:20"), 200)
        self.assertEqual(ef.parse_timestamp("1:02:13"), 3733)
        for bad in ("", "abc", "1:2:3:4", "-5", "1:"):
            with self.assertRaises(ValueError):
                ef.parse_timestamp(bad)

    def test_unfinished_download_is_not_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name in ("video.f140.m4a", "video.f398.mp4", "video.temp.mp4", "video.mp4.part-Frag3", "video.mp4.part"):
                (d / name).write_bytes(b"x")
            self.assertIsNone(ef.find_video(d))
            (d / "video.mp4").write_bytes(b"x")
            self.assertEqual(ef.find_video(d), d / "video.mp4")

    def test_frame_name(self):
        self.assertEqual(ef.frame_name(3733.9), "frame-01h02m13s.webp")
        self.assertEqual(ef.frame_name(5), "frame-00h00m05s.webp")


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.private = Path(self.tmp.name) / "private"
        self.out = Path(self.tmp.name) / "public" / "lessons" / "self-attention"
        env = mock.patch.dict(os.environ, {"LS_PRIVATE_DIR": str(self.private)})
        env.start()
        self.addCleanup(env.stop)
        self.stdout = io.StringIO()
        self.stderr = io.StringIO()
        for redirect in (contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr)):
            redirect.__enter__()
            self.addCleanup(redirect.__exit__, None, None, None)

    def run_main(self, fake, argv, cwebp="/usr/bin/cwebp"):
        with mock.patch.object(ef.subprocess, "run", fake), \
                mock.patch.object(ef.shutil, "which", return_value=cwebp):
            return ef.main(argv)

    def test_downloads_then_grabs_and_strips(self):
        fake = FakeTools()
        code = self.run_main(fake, ["self-attention", "--url", URL, "--out", str(self.out), "1:02:13", "75"])
        self.assertEqual(code, 0)
        (dl,) = fake.by_tool("yt-dlp")
        self.assertEqual(dl[dl.index("-f") + 1], "bv*[height<=720]+ba/b[height<=720]")
        self.assertEqual(dl[dl.index("-o") + 1], str(self.private / "self-attention" / "video.%(ext)s"))
        self.assertEqual(dl[-2:], ["--", URL])  # URL can never be read as a yt-dlp option
        grabs = fake.grabs()
        self.assertEqual([g[g.index("-ss") + 1] for g in grabs], ["3733.000", "75.000"])
        self.assertEqual(grabs[0][grabs[0].index("-i") + 1], str(self.private / "self-attention" / "video.mp4"))
        self.assertEqual(sorted(p.name for p in self.out.iterdir()),
                         ["frame-00h01m15s.webp", "frame-01h02m13s.webp"])
        for frame in self.out.iterdir():
            data = frame.read_bytes()
            self.assertNotIn(b"EXIF", data)
            self.assertNotIn(b"fictional camera", data)
            self.assertEqual(data[20] & 0x08, 0)  # VP8X EXIF flag cleared
        encodes = fake.by_tool("cwebp")
        self.assertEqual(len(encodes), 2)
        self.assertIn("-metadata", encodes[0])

    def test_falls_back_to_ffmpeg_encoder_without_cwebp(self):
        fake = FakeTools()
        code = self.run_main(fake, ["self-attention", "--url", URL, "--out", str(self.out), "10"], cwebp=None)
        self.assertEqual(code, 0)
        self.assertEqual(fake.by_tool("cwebp"), [])
        self.assertEqual(len(fake.by_tool("ffmpeg")), 2)
        self.assertEqual([p.name for p in self.out.iterdir()], ["frame-00h00m10s.webp"])

    def test_reuses_cached_video(self):
        lesson = self.private / "self-attention"
        lesson.mkdir(parents=True)
        (lesson / "video.webm").write_bytes(b"cached")
        (lesson / "video.mp4.part").write_bytes(b"partial")
        fake = FakeTools()
        code = self.run_main(fake, ["self-attention", "--out", str(self.out), "10"])
        self.assertEqual(code, 0)
        self.assertEqual(fake.by_tool("yt-dlp"), [])
        (grab,) = fake.grabs()
        self.assertEqual(grab[grab.index("-i") + 1], str(lesson / "video.webm"))

    def test_timestamps_file_and_duplicates(self):
        ts = Path(self.tmp.name) / "ts.txt"
        ts.write_text("# frames for the fictional lesson\n\n00:10\n10.4\n1:00\n")
        fake = FakeTools()
        code = self.run_main(fake, ["self-attention", "--url", URL, "--out", str(self.out), "--timestamps-file", str(ts)])
        self.assertEqual(code, 0)
        self.assertEqual(len(fake.grabs()), 2)
        self.assertIn("duplicate", self.stderr.getvalue())

    def test_no_cached_video_and_no_url_exits_1(self):
        self.assertEqual(self.run_main(FakeTools(), ["self-attention", "--out", str(self.out), "10"]), 1)

    def test_no_timestamps_exits_1(self):
        self.assertEqual(self.run_main(FakeTools(), ["self-attention", "--url", URL, "--out", str(self.out)]), 1)

    def test_bad_timestamp_exits_1(self):
        self.assertEqual(self.run_main(FakeTools(), ["self-attention", "--url", URL, "--out", str(self.out), "x"]), 1)

    def test_ytdlp_failure_exits_3(self):
        fake = FakeTools(ytdlp_rc=1)
        self.assertEqual(self.run_main(fake, ["self-attention", "--url", URL, "--out", str(self.out), "10"]), 3)
        self.assertEqual(self.run_main(FakeTools(missing={"yt-dlp"}),
                                       ["self-attention", "--url", URL, "--out", str(self.out), "10"]), 3)

    def test_ffmpeg_failure_exits_4(self):
        fake = FakeTools(ffmpeg_rc=1)
        self.assertEqual(self.run_main(fake, ["self-attention", "--url", URL, "--out", str(self.out), "10"]), 4)

    def test_strip_failure_exits_5(self):
        fake = FakeTools()
        with mock.patch.object(ef.strip_metadata, "strip_file", side_effect=ValueError("broken")):
            self.assertEqual(self.run_main(fake, ["self-attention", "--url", URL, "--out", str(self.out), "10"]), 5)


if __name__ == "__main__":
    unittest.main()
