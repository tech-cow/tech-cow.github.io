import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sync_learning_log as sll  # noqa: E402

NOTES = Path(__file__).resolve().parent / "fixtures" / "sync_learning_log" / "notes"


class ParserTest(unittest.TestCase):
    def test_scalars_quotes_nulls_dates(self):
        fm = sll.parse_frontmatter(
            "---\n"
            "a: plain value\n"
            "b: \"double \\\"q\\\" # not comment\"\n"
            "c: 'single ''q'''\n"
            "d:\n"
            "e: ~\n"
            "f: null\n"
            "g: 2026-12-01\n"
            "h: 42 # trailing comment\n"
            "# full comment line\n"
            "list:\n"
            "  - x\n"
            "inline: [a, b]\n"
            "---\n"
            "body: not frontmatter\n"
        )
        self.assertEqual(fm["a"], "plain value")
        self.assertEqual(fm["b"], 'double "q" # not comment')
        self.assertEqual(fm["c"], "single 'q'")
        self.assertIsNone(fm["d"])
        self.assertIsNone(fm["e"])
        self.assertIsNone(fm["f"])
        self.assertEqual(fm["g"], "2026-12-01")
        self.assertEqual(fm["h"], "42")
        self.assertIsNone(fm["list"])  # nested list items are skipped
        self.assertNotIn("inline", fm)
        self.assertNotIn("body", fm)

    def test_no_frontmatter(self):
        self.assertIsNone(sll.parse_frontmatter("# title\n"))
        with self.assertRaises(sll.UnclosedFrontmatter):  # never closed: must not be skipped silently
            sll.parse_frontmatter("---\na: 1\n")
        self.assertEqual(sll.parse_frontmatter("\ufeff---\nstatus: passed\n---\n"), {"status": "passed"})

    def test_to_date(self):
        self.assertEqual(sll.to_date("2026-12-01"), "2026-12-01")
        self.assertEqual(sll.to_date("2026-12-01T09:30:00"), "2026-12-01")
        self.assertEqual(sll.to_date("2026-12-01 09:30"), "2026-12-01")
        self.assertEqual(sll.to_date("2026-12-01T09:30:00Z"), "2026-12-01")
        self.assertIsNone(sll.to_date("2026-13-01"))
        self.assertIsNone(sll.to_date("yesterday"))
        self.assertIsNone(sll.to_date(None))


class SyncTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.notes = self.root / "notes"
        shutil.copytree(NOTES, self.notes)
        self.log = self.repo / "data" / "learning-log.json"

    def tearDown(self):
        self.tmp.cleanup()

    def run_sync(self, *extra, env=None):
        out, err = io.StringIO(), io.StringIO()
        argv = ["--repo", str(self.repo), *extra]
        with mock.patch.dict(os.environ, env or {}, clear=False), redirect_stdout(out), redirect_stderr(err):
            code = sll.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_writes_only_passed_sorted_minimal_fields(self):
        code, out, err = self.run_sync("--obsidian-dir", str(self.notes))
        self.assertEqual(code, 0, err)
        text = self.log.read_text(encoding="utf-8")
        data = json.loads(text)
        self.assertEqual(data, {
            "version": 1,
            "entries": [
                {"lesson_id": "self-attention", "status": "passed", "passed_at": "2026-12-01"},
                {"lesson_id": "vectors", "status": "passed", "passed_at": "2026-11-28"},
            ],
        })
        for leaked in ("score", "next_retest", "site_url", "stage", "Zhang", "reviewer_note", "tags"):
            self.assertNotIn(leaked, text)
        self.assertTrue(text.endswith("}\n"))
        self.assertIn("add self-attention", out)

    def test_env_var_default_and_unchanged(self):
        env = {"LS_OBSIDIAN_LESSONS_DIR": str(self.notes)}
        self.assertEqual(self.run_sync(env=env)[0], 0)
        os.utime(self.log, (1_000_000, 1_000_000))
        code, out, _ = self.run_sync(env=env)
        self.assertEqual(code, 0)
        self.assertIn("unchanged", out)
        self.assertEqual(self.log.stat().st_mtime, 1_000_000)

    def test_dry_run_does_not_write(self):
        code, out, _ = self.run_sync("--obsidian-dir", str(self.notes), "--dry-run")
        self.assertEqual(code, 0)
        self.assertIn("would add self-attention passed_at=2026-12-01", out)
        self.assertIn("would add vectors", out)
        self.assertFalse(self.log.exists())

    def test_dry_run_reports_update_and_remove(self):
        self.log.parent.mkdir()
        self.log.write_text(json.dumps({"version": 1, "entries": [
            {"lesson_id": "self-attention", "status": "passed", "passed_at": "2026-11-30"},
            {"lesson_id": "embedding", "status": "passed", "passed_at": "2026-11-29"},
        ]}))
        code, out, _ = self.run_sync("--obsidian-dir", str(self.notes), "--dry-run")
        self.assertEqual(code, 0)
        self.assertIn("would update self-attention passed_at 2026-11-30 -> 2026-12-01", out)
        self.assertIn("would remove embedding", out)

    def test_free_text_lesson_id_is_never_published(self):
        (self.notes / "zz-private.md").write_text(
            "---\nlesson_id: a private reflection by Zhang Weiwei\nstatus: passed\nlast_validated: 2026-12-02\n---\n",
            encoding="utf-8",
        )
        code, _, err = self.run_sync("--obsidian-dir", str(self.notes))
        self.assertEqual(code, 1)
        self.assertIn("zz-private.md", err)
        self.assertNotIn("reflection", err)
        self.assertFalse(self.log.exists())

    def test_unclosed_frontmatter_is_data_error(self):
        (self.notes / "zz-conflict.md").write_text("---\nlesson_id: vectors\nstatus: passed\n", encoding="utf-8")
        code, _, err = self.run_sync("--obsidian-dir", str(self.notes))
        self.assertEqual(code, 1)
        self.assertIn("zz-conflict.md", err)

    def test_empty_notes_dir_does_not_wipe_log(self):
        self.assertEqual(self.run_sync("--obsidian-dir", str(self.notes))[0], 0)
        before = self.log.read_text(encoding="utf-8")
        empty = self.root / "empty"
        empty.mkdir()
        code, _, err = self.run_sync("--obsidian-dir", str(empty))
        self.assertEqual(code, 2)
        self.assertIn("no *.md notes", err)
        self.assertEqual(self.log.read_text(encoding="utf-8"), before)

    def test_missing_dir_exits_2(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LS_OBSIDIAN_LESSONS_DIR", None)
            self.assertEqual(self.run_sync()[0], 2)
        self.assertEqual(self.run_sync("--obsidian-dir", str(self.root / "nope"))[0], 2)

    def test_passed_without_valid_date_exits_1(self):
        (self.notes / "embedding.md").write_text(
            "---\nlesson_id: embedding\nstatus: passed\nlast_validated: soon\nscore: 10\n---\n")
        code, _, err = self.run_sync("--obsidian-dir", str(self.notes))
        self.assertEqual(code, 1)
        self.assertIn("embedding.md", err)
        self.assertFalse(self.log.exists())

    def test_duplicate_lesson_id_exits_1(self):
        (self.notes / "copy.md").write_text(
            "---\nlesson_id: vectors\nstatus: passed\nlast_validated: 2026-11-29\n---\n")
        code, _, err = self.run_sync("--obsidian-dir", str(self.notes))
        self.assertEqual(code, 1)
        self.assertIn("vectors", err)

    def test_unknown_status_exits_1(self):
        (self.notes / "odd.md").write_text("---\nlesson_id: odd\nstatus: done\n---\n")
        code, _, err = self.run_sync("--obsidian-dir", str(self.notes))
        self.assertEqual(code, 1)
        self.assertIn("odd.md", err)


if __name__ == "__main__":
    unittest.main()
