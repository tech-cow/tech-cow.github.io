import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import lesson_state  # noqa: E402


class LessonStateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"LS_PRIVATE_DIR": self.tmp.name})
        self.env.start()
        self.state_dir = Path(self.tmp.name) / "state"

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def run_cmd(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = lesson_state.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def state(self, lesson="self-attention"):
        return json.loads((self.state_dir / f"{lesson}.json").read_text())

    def test_budget_shared_across_reasons(self):
        self.assertEqual(self.run_cmd("bump", "self-attention", "L1", "overlap")[0], 0)
        code, out, _ = self.run_cmd("bump", "self-attention", "L1", "depersonalize")
        self.assertEqual(code, 0)
        self.assertIn("0 left", out)
        code, out, _ = self.run_cmd("bump", "self-attention", "L1", "reviewer-fail")
        self.assertEqual(code, 3)
        self.assertIn("需作者处理", out)
        s = self.state()
        self.assertEqual(s["attempts"]["L1"], {"count": 3, "reasons": ["overlap", "depersonalize", "reviewer-fail"]})
        self.assertIn("redo budget", s["last_error"])
        # further bumps keep returning 3
        self.assertEqual(self.run_cmd("bump", "self-attention", "L1", "overlap")[0], 3)

    def test_layers_are_independent(self):
        self.run_cmd("bump", "self-attention", "L1", "overlap")
        self.run_cmd("bump", "self-attention", "L1", "overlap")
        self.assertEqual(self.run_cmd("bump", "self-attention", "L2", "overlap")[0], 0)
        self.assertEqual(self.state()["attempts"]["L2"]["count"], 1)

    def test_set_and_show(self):
        self.assertEqual(self.run_cmd("set", "vectors", "phase", "L2")[0], 0)
        self.run_cmd("set", "vectors", "tier", "high")
        self.run_cmd("set", "vectors", "conversation_url", "https://chatgpt.com/c/fake-1")
        self.run_cmd("set", "vectors", "conversation_url", "https://chatgpt.com/c/fake-1")
        self.run_cmd("set", "vectors", "conversation_url", "https://chatgpt.com/c/fake-2")
        self.run_cmd("set", "vectors", "last_error", "LS_E_TIMEOUT")
        s = self.state("vectors")
        self.assertEqual(s["phase"], "L2")
        self.assertEqual(s["tier"], "high")
        self.assertEqual(s["conversation_urls"], ["https://chatgpt.com/c/fake-1", "https://chatgpt.com/c/fake-2"])
        self.assertEqual(s["last_error"], "LS_E_TIMEOUT")
        self.assertRegex(s["updated_at"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
        self.run_cmd("set", "vectors", "last_error", "-")
        self.assertIsNone(self.state("vectors")["last_error"])
        code, out, _ = self.run_cmd("show", "vectors")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["tier"], "high")

    def test_show_missing_lesson_is_empty_state(self):
        code, out, _ = self.run_cmd("show", "embedding")
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["attempts"], {})
        self.assertFalse((self.state_dir / "embedding.json").exists())

    def test_usage_errors(self):
        cases = [
            ("bump", "self-attention", "L9", "overlap"),
            ("bump", "self-attention", "L1", "typo"),
            ("set", "self-attention", "score", "9"),
            ("show", "../etc"),
            ("show", "Self-Attention"),
            ("bump", "self-attention"),
            ("frobnicate",),
        ]
        for argv in cases:
            code, _, err = self.run_cmd(*argv)
            self.assertEqual(code, 2, argv)
            self.assertTrue(err, argv)
        self.assertFalse(self.state_dir.exists())

    def test_corrupt_state_is_usage_error(self):
        self.state_dir.mkdir(parents=True)
        (self.state_dir / "vectors.json").write_text("{oops")
        self.assertEqual(self.run_cmd("show", "vectors")[0], 2)

    def test_wrong_field_types_are_usage_errors(self):
        self.state_dir.mkdir(parents=True)
        (self.state_dir / "vectors.json").write_text('{"attempts": []}')
        self.assertEqual(self.run_cmd("bump", "vectors", "L1", "overlap")[0], 2)
        (self.state_dir / "vectors.json").write_text('{"conversation_urls": null}')
        self.assertEqual(self.run_cmd("set", "vectors", "conversation_url", "https://chatgpt.example/c/1")[0], 2)

    def test_atomic_write_leaves_no_temp_files(self):
        self.run_cmd("bump", "self-attention", "L2", "reviewer-fail")
        self.run_cmd("set", "self-attention", "phase", "L3")
        self.assertEqual(sorted(p.name for p in self.state_dir.iterdir()), ["self-attention.json"])

    def test_failed_write_keeps_old_file(self):
        self.run_cmd("set", "self-attention", "phase", "L1")
        before = (self.state_dir / "self-attention.json").read_text()
        with mock.patch.object(lesson_state.os, "replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                lesson_state.set_key("self-attention", "phase", "L2")
        self.assertEqual((self.state_dir / "self-attention.json").read_text(), before)
        self.assertEqual(sorted(p.name for p in self.state_dir.iterdir()), ["self-attention.json"])


if __name__ == "__main__":
    unittest.main()
