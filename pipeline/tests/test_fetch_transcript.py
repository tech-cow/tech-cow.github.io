import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fetch_transcript as ft  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "fetch_transcript"
URL = "https://video.example.invalid/watch?v=fictional"


def info(manual=(), auto=()):
    return {
        "id": "fictional",
        "subtitles": {lang: [{"ext": "vtt"}] for lang in manual},
        "automatic_captions": {lang: [{"ext": "vtt"}] for lang in auto},
    }


class FakeYtDlp:
    """Stands in for subprocess.run. Each download call pops one outcome:
    "ok" writes the json3 fixture, "429" fails with a rate limit, other
    strings fail with that message."""

    def __init__(self, info_obj, outcomes=("ok",), info_outcome="ok"):
        self.info_obj = info_obj
        self.outcomes = list(outcomes)
        self.info_outcome = info_outcome
        self.calls = []

    def __call__(self, cmd, **kwargs):
        self.calls.append(cmd)
        self.assertion_tool(cmd)
        if "--dump-single-json" in cmd:
            if self.info_outcome == "429":
                return subprocess.CompletedProcess(cmd, 1, "", "ERROR: HTTP Error 429: Too Many Requests")
            return subprocess.CompletedProcess(cmd, 0, json.dumps(self.info_obj), "")
        outcome = self.outcomes.pop(0)
        if outcome == "429":
            return subprocess.CompletedProcess(cmd, 1, "", "ERROR: Unable to download: HTTP Error 429: Too Many Requests")
        if outcome != "ok":
            return subprocess.CompletedProcess(cmd, 1, "", "ERROR: " + outcome)
        template = cmd[cmd.index("-o") + 1]
        lang = cmd[cmd.index("--sub-langs") + 1]
        target = Path(template.replace("%(ext)s", lang + ".json3"))
        target.write_text((FIXTURES / "sample.json3").read_text())
        return subprocess.CompletedProcess(cmd, 0, "", "")

    @staticmethod
    def assertion_tool(cmd):
        assert cmd[0] == "yt-dlp", cmd

    def downloads(self):
        return [c for c in self.calls if "--dump-single-json" not in c]


class TrackChoiceTests(unittest.TestCase):
    def test_preference_order(self):
        self.assertEqual(ft.choose_track(info(manual=["en", "fr"], auto=["en-orig", "en"])), ("en", False))
        self.assertEqual(ft.choose_track(info(auto=["en-orig", "en"])), ("en-orig", True))
        self.assertEqual(ft.choose_track(info(manual=["en-orig"])), ("en-orig", False))
        self.assertEqual(ft.choose_track(info(auto=["en", "de"])), ("en", True))
        with self.assertRaises(ft.NoSubtitles):
            ft.choose_track(info(manual=["fr"], auto=["de"]))


class ParseTests(unittest.TestCase):
    def test_json3(self):
        segs = ft.parse_json3((FIXTURES / "sample.json3").read_text())
        self.assertEqual(segs, [
            {"start": 0.0, "end": 2.5, "text": "hello and welcome to the lesson"},
            {"start": 61.25, "end": 65.25, "text": "every token looks at the others"},
            {"start": 3725.5, "end": 3727.0, "text": "that is the whole idea"},
        ])

    def test_vtt_drops_rolling_duplicates_and_tags(self):
        segs = ft.parse_vtt((FIXTURES / "sample.vtt").read_text())
        self.assertEqual(segs, [
            {"start": 0.0, "end": 2.5, "text": "hello and welcome"},
            {"start": 2.51, "end": 5.0, "text": "every token"},
            {"start": 3725.5, "end": 3727.0, "text": "that is the whole idea"},
        ])

    def test_time_formats(self):
        self.assertEqual(ft.parse_time("75.5"), 75.5)
        self.assertEqual(ft.parse_time("1:15"), 75)
        self.assertEqual(ft.parse_time("1:02:13"), 3733)
        with self.assertRaises(ValueError):
            ft.parse_time("a:b")
        self.assertEqual(ft.format_stamp(61.9), "[01:01]")
        self.assertEqual(ft.format_stamp(3733), "[1:02:13]")


class FetchCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = mock.patch.dict(os.environ, {"LS_PRIVATE_DIR": self.tmp.name})
        env.start()
        self.addCleanup(env.stop)
        self.sleep = mock.patch.object(ft.time, "sleep").start()
        self.addCleanup(mock.patch.stopall)
        self.stderr = io.StringIO()
        redirect = contextlib.redirect_stderr(self.stderr)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def run_main(self, fake, argv):
        with mock.patch.object(ft.subprocess, "run", fake):
            return ft.main(argv)

    def transcript(self):
        return json.loads((Path(self.tmp.name) / "self-attention" / "transcript.json").read_text())

    def test_fetch_manual_en(self):
        fake = FakeYtDlp(info(manual=["en"], auto=["en-orig"]))
        self.assertEqual(self.run_main(fake, ["self-attention", "--url", URL]), 0)
        (dl,) = fake.downloads()
        self.assertIn("--write-subs", dl)
        self.assertNotIn("--write-auto-subs", dl)
        self.assertEqual(dl[dl.index("--sub-langs") + 1], "en")
        self.assertIn("--skip-download", dl)
        self.assertTrue(dl[dl.index("-o") + 1].startswith(self.tmp.name))
        self.assertEqual(len(self.transcript()), 3)
        self.sleep.assert_not_called()
        for call in fake.calls:  # the URL always follows "--" so it can never be read as an option
            self.assertEqual(call[-2:], ["--", URL])

    def test_fetch_auto_en_orig(self):
        fake = FakeYtDlp(info(auto=["en", "en-orig"]))
        self.assertEqual(self.run_main(fake, ["self-attention", "--url", URL]), 0)
        (dl,) = fake.downloads()
        self.assertIn("--write-auto-subs", dl)
        self.assertEqual(dl[dl.index("--sub-langs") + 1], "en-orig")

    def test_429_retries_with_backoff_and_en_orig_only(self):
        fake = FakeYtDlp(info(manual=["en"]), outcomes=["429", "429", "ok"])
        self.assertEqual(self.run_main(fake, ["self-attention", "--url", URL, "--backoff", "2"]), 0)
        downloads = fake.downloads()
        self.assertEqual(len(downloads), 3)
        for retry in downloads[1:]:
            self.assertEqual(retry[retry.index("--sub-langs") + 1], "en-orig")
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [2, 4])
        self.assertEqual(len(self.transcript()), 3)

    def test_429_on_info_goes_straight_to_en_orig_retry(self):
        fake = FakeYtDlp(info(manual=["en"]), outcomes=["ok"], info_outcome="429")
        self.assertEqual(self.run_main(fake, ["self-attention", "--url", URL]), 0)
        (dl,) = fake.downloads()
        self.assertEqual(dl[dl.index("--sub-langs") + 1], "en-orig")

    def test_gives_up_after_three_retries(self):
        fake = FakeYtDlp(info(manual=["en"]), outcomes=["429"] * 4)
        self.assertEqual(self.run_main(fake, ["self-attention", "--url", URL, "--backoff", "1"]), 4)
        self.assertEqual(len(fake.downloads()), 4)
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [1, 2, 4])
        self.assertFalse((Path(self.tmp.name) / "self-attention" / "transcript.json").exists())

    def test_other_failure_exits_3_without_retry(self):
        fake = FakeYtDlp(info(manual=["en"]), outcomes=["Video unavailable"])
        self.assertEqual(self.run_main(fake, ["self-attention", "--url", URL]), 3)
        self.assertEqual(len(fake.downloads()), 1)

    def test_missing_ytdlp_exits_3(self):
        def raise_missing(cmd, **kwargs):
            raise FileNotFoundError("yt-dlp")
        self.assertEqual(self.run_main(raise_missing, ["self-attention", "--url", URL]), 3)

    def test_no_english_exits_5(self):
        fake = FakeYtDlp(info(manual=["fr"]))
        self.assertEqual(self.run_main(fake, ["self-attention", "--url", URL]), 5)

    def test_export_window(self):
        fake = FakeYtDlp(info(manual=["en"]))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = self.run_main(fake, ["self-attention", "--url", URL, "--from", "60", "--to", "1:02:10"])
        self.assertEqual(code, 0)
        self.assertEqual(out.getvalue(), "[01:01] every token looks at the others\n[1:02:05] that is the whole idea\n")

    def test_export_from_existing_transcript_does_not_call_ytdlp(self):
        lesson = Path(self.tmp.name) / "self-attention"
        lesson.mkdir()
        (lesson / "transcript.json").write_text(json.dumps([{"start": 1, "end": 2, "text": "a"}]))
        out = io.StringIO()

        def no_run(*a, **k):
            raise AssertionError("subprocess must not be called")
        with contextlib.redirect_stdout(out):
            code = self.run_main(no_run, ["self-attention", "--from", "0", "--to", "5"])
        self.assertEqual(code, 0)
        self.assertEqual(out.getvalue(), "[00:01] a\n")

    def test_export_missing_transcript_exits_1(self):
        self.assertEqual(self.run_main(None, ["self-attention", "--from", "0", "--to", "5"]), 1)

    def test_bad_range_exits_1(self):
        self.assertEqual(self.run_main(None, ["self-attention", "--from", "9", "--to", "5"]), 1)

    def test_usage_errors_exit_2(self):
        for argv in (["self-attention"], ["self-attention", "--from", "1"], ["Bad/Id", "--url", URL]):
            with self.assertRaises(SystemExit) as cm:
                self.run_main(None, argv)
            self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
