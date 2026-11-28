import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import check_overlap  # noqa: E402

# Fictional transcript text written for these tests.
TRANSCRIPT_TEXT = (
    "Okay so now we take the queries and the keys and we multiply them together "
    "to get a matrix of affinities between every pair of tokens in the block, and "
    "then we normalize those affinities with a softmax so every row sums to one."
)
SECRET_WORD = "affinities"


class TokenizeTest(unittest.TestCase):
    def test_lowercase_and_punctuation(self):
        words = [t.word for t in check_overlap.tokenize("Don't STOP, now!")]
        self.assertEqual(words, ["dont", "stop", "now"])

    def test_cjk_is_breaker(self):
        words = [t.word for t in check_overlap.tokenize("query 注意力 key")]
        self.assertEqual(words, ["query", None, "key"])


class FindOverlapsTest(unittest.TestCase):
    def test_no_overlap_below_threshold(self):
        gen = "We take the queries and the keys and we multiply them together."  # 12 words
        self.assertEqual(check_overlap.find_overlaps(gen, TRANSCRIPT_TEXT), [])

    def test_exactly_twenty_words_hits(self):
        words = TRANSCRIPT_TEXT.split()[3:23]
        gen = "Intro line.\n\n" + " ".join(words).upper()
        hits = check_overlap.find_overlaps(gen, TRANSCRIPT_TEXT)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].length, 20)
        self.assertEqual((hits[0].line, hits[0].col), (3, 1))

    def test_nineteen_words_does_not_hit(self):
        words = TRANSCRIPT_TEXT.split()[3:22]
        self.assertEqual(check_overlap.find_overlaps(" ".join(words), TRANSCRIPT_TEXT), [])

    def test_maximal_run_reported_once(self):
        words = TRANSCRIPT_TEXT.split()[0:30]
        gen = "Some framing text. " + " ".join(words) + " and then something new entirely."
        hits = check_overlap.find_overlaps(gen, TRANSCRIPT_TEXT)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].length, 30)

    def test_punctuation_differences_ignored(self):
        gen = (
            "okay, so: now we take the queries -- and the keys; and we multiply them together "
            "to get a matrix of affinities between every pair"
        )
        hits = check_overlap.find_overlaps(gen, TRANSCRIPT_TEXT)
        self.assertEqual(len(hits), 1)
        self.assertGreaterEqual(hits[0].length, 20)

    def test_cjk_interruption_breaks_run(self):
        words = TRANSCRIPT_TEXT.split()[0:24]
        gen = " ".join(words[:12]) + " 中文插入 " + " ".join(words[12:])
        self.assertEqual(check_overlap.find_overlaps(gen, TRANSCRIPT_TEXT), [])

    def test_custom_threshold(self):
        words = TRANSCRIPT_TEXT.split()[0:8]
        self.assertEqual(len(check_overlap.find_overlaps(" ".join(words), TRANSCRIPT_TEXT, 8)), 1)


class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = check_overlap.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_json_transcript_hit_never_prints_transcript(self):
        tr = self.dir / "transcript.json"
        segs = [{"start": 0.0, "end": 5.0, "text": TRANSCRIPT_TEXT[:90]}, {"start": 5.0, "end": 9.0, "text": TRANSCRIPT_TEXT[90:]}]
        tr.write_text(json.dumps(segs), encoding="utf-8")
        gen = self.dir / "gen.md"
        gen.write_text("# Title\n\n" + " ".join(TRANSCRIPT_TEXT.split()[5:30]) + "\n", encoding="utf-8")
        code, out, err = self.run_main([str(gen), "--transcript", str(tr)])
        self.assertEqual(code, 1)
        self.assertIn(":3:1: overlap of 25 words", out)
        self.assertNotIn(SECRET_WORD, out + err)

    def test_plain_text_transcript_clean(self):
        tr = self.dir / "transcript.txt"
        tr.write_text(TRANSCRIPT_TEXT, encoding="utf-8")
        gen = self.dir / "gen.md"
        gen.write_text("Attention lets each token look at earlier tokens and mix their values.", encoding="utf-8")
        code, out, _ = self.run_main([str(gen), "--transcript", str(tr)])
        self.assertEqual(code, 0)
        self.assertEqual(out, "")

    def test_missing_transcript_exit_2(self):
        gen = self.dir / "gen.md"
        gen.write_text("text", encoding="utf-8")
        code, _, err = self.run_main([str(gen), "--transcript", str(self.dir / "nope.json")])
        self.assertEqual(code, 2)
        self.assertIn("error", err)

    def test_stamped_window_text_still_detects_overlap(self):
        words = TRANSCRIPT_TEXT.split()
        stamped = "\n".join(f"[00:{i:02d}] " + " ".join(words[i * 6 : i * 6 + 6]) for i in range(6))
        tr = self.dir / "window.txt"
        tr.write_text(stamped, encoding="utf-8")
        gen = self.dir / "gen.md"
        gen.write_text(" ".join(words[0:30]), encoding="utf-8")
        code, out, _ = self.run_main([str(gen), "--transcript", str(tr)])
        self.assertEqual(code, 1)
        self.assertIn("overlap of 30 words", out)

    def test_empty_transcript_exit_2(self):
        tr = self.dir / "empty.txt"
        tr.write_text("", encoding="utf-8")
        gen = self.dir / "gen.md"
        gen.write_text("text", encoding="utf-8")
        self.assertEqual(self.run_main([str(gen), "--transcript", str(tr)])[0], 2)

    def test_raw_subtitle_file_rejected(self):
        tr = self.dir / "subs.vtt"
        tr.write_text("WEBVTT\n\n00:00:00.000 --> 00:00:05.000\n" + TRANSCRIPT_TEXT, encoding="utf-8")
        gen = self.dir / "gen.md"
        gen.write_text(TRANSCRIPT_TEXT, encoding="utf-8")
        code, _, err = self.run_main([str(gen), "--transcript", str(tr)])
        self.assertEqual(code, 2)
        self.assertIn("raw subtitle file", err)
        self.assertNotIn(SECRET_WORD, err)

    def test_bad_json_shape_exit_2(self):
        tr = self.dir / "transcript.json"
        tr.write_text(json.dumps({"text": "x"}), encoding="utf-8")
        gen = self.dir / "gen.md"
        gen.write_text("text", encoding="utf-8")
        code, _, _ = self.run_main([str(gen), "--transcript", str(tr)])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
