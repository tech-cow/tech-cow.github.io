import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SCRIPT = Path(__file__).resolve().parent.parent / "notify.sh"
LINE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2} \| (.*) \| (.*)$")

FAKE_CURL = """#!/bin/sh
# Records its arguments (one per line) and exits with $FAKE_CURL_EXIT.
for a in "$@"; do printf '%s\\n' "$a"; done > "$FAKE_CURL_LOG"
exit "${FAKE_CURL_EXIT:-0}"
"""


class NotifyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.blockers = self.dir / "sub" / "BLOCKERS.md"
        bindir = self.dir / "bin"
        bindir.mkdir()
        curl = bindir / "curl"
        curl.write_text(FAKE_CURL)
        curl.chmod(curl.stat().st_mode | stat.S_IEXEC)
        self.curl_log = self.dir / "curl.log"
        self.env = {
            k: v for k, v in os.environ.items() if k not in ("LS_NOTIFY_URL", "FAKE_CURL_EXIT")
        }
        self.env.update({
            "LS_BLOCKERS_FILE": str(self.blockers),
            "PATH": f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}",
            "FAKE_CURL_LOG": str(self.curl_log),
        })

    def tearDown(self):
        self.tmp.cleanup()

    def run_notify(self, *args, **env):
        return subprocess.run(
            ["bash", str(SCRIPT), *args], capture_output=True, text=True, env={**self.env, **env}
        )

    def lines(self):
        return self.blockers.read_text(encoding="utf-8").splitlines()

    def test_appends_line_and_creates_dir(self):
        r = self.run_notify("ChatGPT login expired", "Log in again in GStack Browser")
        self.assertEqual(r.returncode, 0, r.stderr)
        r = self.run_notify("second", "do the second thing")
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = self.lines()
        self.assertEqual(len(lines), 2)
        m = LINE.match(lines[0])
        self.assertIsNotNone(m, lines[0])
        self.assertEqual(m.groups(), ("ChatGPT login expired", "Log in again in GStack Browser"))
        self.assertFalse(self.curl_log.exists(), "curl must not run without LS_NOTIFY_URL")

    def test_sanitizes_newlines_and_pipes(self):
        r = self.run_notify("a|b\nc", "x\ny")
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = self.lines()
        self.assertEqual(len(lines), 1)
        self.assertEqual(LINE.match(lines[0]).groups(), ("a/b c", "x y"))

    def test_usage_error(self):
        r = self.run_notify("only one")
        self.assertEqual(r.returncode, 2)
        self.assertIn("usage", r.stderr)
        self.assertFalse(self.blockers.exists())

    def test_posts_json_when_url_set(self):
        r = self.run_notify("Quota hit", "Wait for reset", LS_NOTIFY_URL="https://example.invalid/hook")
        self.assertEqual(r.returncode, 0, r.stderr)
        args = self.curl_log.read_text().splitlines()
        self.assertIn("POST", args)
        self.assertEqual(args[-1], "https://example.invalid/hook")
        payload = json.loads(args[args.index("--data-binary") + 1])
        self.assertEqual(payload["blocker"], "Quota hit")
        self.assertEqual(payload["action"], "Wait for reset")
        self.assertRegex(payload["time"], r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")

    def test_post_failure_does_not_fail(self):
        r = self.run_notify("Quota hit", "Wait", LS_NOTIFY_URL="https://example.invalid/hook", FAKE_CURL_EXIT="7")
        self.assertEqual(r.returncode, 0)
        self.assertIn("warning", r.stderr)
        self.assertEqual(len(self.lines()), 1)


if __name__ == "__main__":
    unittest.main()
