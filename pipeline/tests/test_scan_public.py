"""Tests for pipeline/scan_public.py. Only fictional keywords and names are used."""

import hashlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import scan_public  # noqa: E402

# Built from pieces so this file never trips the scanner itself.
HOME_MAC = "/" + "Users" + "/zhangweiwei/"
HOME_LINUX = "/" + "home" + "/liulei/"
HOME_WIN = "C:" + "\\" + "Users" + "\\" + "zhangweiwei" + "\\"
AT = "@"


def reference_hashes(lines):
    """The CI secret format: casefold each keyword, '<len>:<sha256>', deduplicated."""
    out, seen = [], set()
    for line in lines:
        k = line.strip()
        if not k or k.startswith("#"):
            continue
        c = k.casefold()
        entry = f"{len(c)}:{hashlib.sha256(c.encode('utf-8')).hexdigest()}"
        if entry not in seen:
            seen.add(entry)
            out.append(entry)
    return out


class KeywordFileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.kw = self.dir / "keywords.txt"
        self.kw.write_text("# fictional people\nZhang Weiwei\n\n示例公司\n  Straße Co  \nzhang weiwei\n", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_make_hashes_matches_reference_format(self):
        lines = self.kw.read_text(encoding="utf-8").splitlines()
        self.assertEqual(scan_public.make_hashes(self.kw), reference_hashes(lines))

    def test_make_hashes_dedupes_case_variants(self):
        self.assertEqual(len(scan_public.make_hashes(self.kw)), 3)

    def test_plain_keyword_case_insensitive_substring(self):
        scanner = scan_public.Scanner(scan_public.Keywords(plain=scan_public.read_keyword_file(self.kw)))
        self.assertEqual(scanner.scan_line("met ZHANG WEIWEI today"), ["keyword:1"])
        self.assertEqual(scanner.scan_line("在示例公司工作"), ["keyword:2"])
        self.assertEqual(scanner.scan_line("nothing here"), [])

    def test_hashed_keywords_match_like_plain(self):
        hashes = scan_public.parse_hashes("\n".join(scan_public.make_hashes(self.kw)))
        scanner = scan_public.Scanner(scan_public.Keywords(hashes=hashes))
        self.assertEqual(scanner.scan_line("met ZHANG WEIWEI today"), ["keyword:h1"])
        self.assertEqual(scanner.scan_line("在示例公司工作"), ["keyword:h2"])
        # casefold: "STRASSE CO" folds to the same text as "Straße Co"
        self.assertEqual(scanner.scan_line("STRASSE CO ltd"), ["keyword:h3"])
        # sliding window matches inside a longer word too
        self.assertEqual(scanner.scan_line("xzhang weiweix"), ["keyword:h1"])
        self.assertEqual(scanner.scan_line("Zhang Wei"), [])

    def test_short_ascii_keyword_matches_whole_tokens_only(self):
        words = ["abc", "示例"]
        hashes = scan_public.parse_hashes("\n".join(reference_hashes(words)))
        for kw in (scan_public.Keywords(plain=words), scan_public.Keywords(hashes=hashes)):
            scanner = scan_public.Scanner(kw)
            hit = scanner.scan_line("the ABC team")
            self.assertEqual(len(hit), 1, kw)
            self.assertEqual(len(scanner.scan_line("abc-cli and abc_sdk")), 1)
            self.assertEqual(scanner.scan_line("xabcx labcoat AbCdef"), [])
            # CJK keywords still match inside running text
            self.assertEqual(len(scanner.scan_line("在一家示例单位")), 1)

    def test_bad_hash_line_is_rejected(self):
        with self.assertRaises(ValueError):
            scan_public.parse_hashes("12:not-a-hash")

    def test_both_sources_can_be_active(self):
        env = {"LS_KEYWORDS_FILE": str(self.kw), "PERSONAL_KEYWORD_HASHES": "\n".join(scan_public.make_hashes(self.kw))}
        kw = scan_public.load_keywords(env)
        self.assertTrue(kw.plain and kw.hashes)


class PathAndEmailTest(unittest.TestCase):
    def setUp(self):
        self.scanner = scan_public.Scanner(scan_public.Keywords())

    def test_home_paths(self):
        for line in (f"open {HOME_MAC}notes.md", f"cd {HOME_LINUX}x", f"type {HOME_WIN}a.txt"):
            self.assertEqual(self.scanner.scan_line(line), ["home-path"], line)

    def test_placeholder_home_paths_pass(self):
        for name in ("you", "<user>", "USER", "runner", "<name>"):
            self.assertEqual(self.scanner.scan_line("/" + "Users/" + name + "/project"), [], name)

    def test_emails(self):
        self.assertEqual(self.scanner.scan_line(f"mail zhang.weiwei{AT}fictional-mail.cn now"), ["email"])
        for ok in (f"a{AT}example.com", f"123+bot{AT}users.noreply.github.com", f"noreply{AT}fictional.ai",
                   f"logo{AT}2x.png"):
            self.assertEqual(self.scanner.scan_line(ok), [], ok)


class ScanTextTest(unittest.TestCase):
    def test_output_never_contains_matched_text(self):
        scanner = scan_public.Scanner(scan_public.Keywords(plain=["zhang weiwei"]))
        hits = scanner.scan_text("docs/a.md", "line one\nhello Zhang Weiwei\n")
        self.assertEqual([str(h) for h in hits], ["docs/a.md:2 rule=keyword:1"])
        self.assertNotIn("weiwei", str(hits[0]).casefold())

    def test_allowlist_by_location_and_substring(self):
        kw = scan_public.Keywords(plain=["zhang weiwei"])
        text = "Zhang Weiwei one\nZhang Weiwei (quoted in a test fixture)\n"
        scanner = scan_public.Scanner(kw, {("a.md", 1)}, ["test fixture"])
        self.assertEqual(scanner.scan_text("a.md", text), [])

    def test_binary_files_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.bin"
            p.write_bytes(b"\0\0zhang weiwei")
            scanner = scan_public.Scanner(scan_public.Keywords(plain=["zhang weiwei"]))
            self.assertIsNone(scanner.scan_file(p, "x.bin"))


class CliTest(unittest.TestCase):
    """Runs the CLI against a throwaway git repo."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        subprocess.run(["git", "init", "-q"], cwd=self.repo, check=True)
        (self.repo / "clean.md").write_text("nothing personal\n", encoding="utf-8")
        (self.repo / "dirty.md").write_text("intro\nwritten by Zhang Weiwei\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=self.repo, check=True)
        self.kw = self.repo.parent / f"{self.repo.name}-kw.txt"
        self.kw.write_text("Zhang Weiwei\n", encoding="utf-8")
        self.env = {**os.environ, "LS_KEYWORDS_FILE": str(self.kw), "LS_ALLOWLIST_FILE": "/nonexistent",
                    "PERSONAL_KEYWORD_HASHES": ""}

    def tearDown(self):
        self.kw.unlink(missing_ok=True)
        self.tmp.cleanup()

    def run_cli(self, *args, env=None):
        script = Path(__file__).resolve().parents[1] / "scan_public.py"
        return subprocess.run([sys.executable, str(script), *args], cwd=self.repo, env=env or self.env,
                              capture_output=True, text=True)

    def test_hit_exits_1_and_prints_location_only(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout.strip(), "dirty.md:2 rule=keyword:1")
        self.assertNotIn("Weiwei", result.stdout + result.stderr)

    def test_extra_path(self):
        (self.repo / "dirty.md").write_text("clean now\n", encoding="utf-8")
        extra = self.repo / "out"
        extra.mkdir()
        (extra / "page.html").write_text(f"<p>{HOME_MAC}</p>\n", encoding="utf-8")
        result = self.run_cli("--path", "out")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout.strip(), "out/page.html:1 rule=home-path")

    def test_extra_path_skips_next_static_bundles(self):
        (self.repo / "dirty.md").write_text("clean now\n", encoding="utf-8")
        chunks = self.repo / "out" / "_next" / "static" / "chunks"
        chunks.mkdir(parents=True)
        (chunks / "a.js").write_text("var zhangWeiwei=1;zhang weiwei\n", encoding="utf-8")
        result = self.run_cli("--path", "out")
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_hash_source_only(self):
        env = {**self.env, "LS_KEYWORDS_FILE": "/nonexistent",
               "PERSONAL_KEYWORD_HASHES": "\n".join(reference_hashes(["Zhang Weiwei"]))}
        result = self.run_cli(env=env)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout.strip(), "dirty.md:2 rule=keyword:h1")

    def test_no_keyword_source_warns(self):
        (self.repo / "dirty.md").write_text("clean now\n", encoding="utf-8")
        env = {**self.env, "LS_KEYWORDS_FILE": "/nonexistent"}
        result = self.run_cli(env=env)
        self.assertEqual(result.returncode, 0)
        self.assertIn("warning", result.stderr)

    def test_make_hashes_cli(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = scan_public.main(["--make-hashes", str(self.kw)])
        self.assertEqual(code, 0)
        self.assertEqual(buf.getvalue().split(), reference_hashes(["Zhang Weiwei"]))


if __name__ == "__main__":
    unittest.main()
