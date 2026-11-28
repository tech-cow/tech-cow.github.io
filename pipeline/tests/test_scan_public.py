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

    def test_entities_tags_and_fullwidth_are_normalized(self):
        scanner = scan_public.Scanner(scan_public.Keywords(plain=["zhang weiwei"]))
        for line in ("<p>Zhang <b>Weiwei</b></p>", "Zhang&#32;Weiwei", "Ｚｈａｎｇ Ｗｅｉｗｅｉ"):
            self.assertEqual(scanner.scan_line(line), ["keyword:1"], line)

    def test_diff_parser_does_not_drop_lines(self):
        scanner = scan_public.Scanner(scan_public.Keywords(plain=["zhang weiwei"]))
        head = ["commit " + "c" * 40, "    msg", "    diff --git looks like a header but is message text Zhang Weiwei", ""]
        cases = {
            "quoted non-ASCII path": ['diff --git "a/\\347\\254\\224.md" "b/\\347\\254\\224.md"', "--- /dev/null",
                                      '+++ "b/\\347\\254\\224.md"', "@@ -0,0 +1 @@", "+zhang weiwei"],
            "content that looks like a header": ["diff --git a/x.md b/x.md", "--- a/x.md", "+++ b/x.md", "@@ -1 +1,3 @@",
                                                 " keep", "+++ b/other", "+commit " + "d" * 40 + " Zhang Weiwei"],
            "carriage return inside a line": ["diff --git a/x.md b/x.md", "--- a/x.md", "+++ b/x.md", "@@ -0,0 +1 @@",
                                              "+progress 10%\rdone Zhang Weiwei"],
        }
        for name, body in cases.items():
            hits = scanner.scan_git_log("\n".join(head + body))
            rules = [str(h) for h in hits]
            self.assertIn("cccccccccccc:message:2 rule=keyword:1", rules, name)
            self.assertTrue(any(":message:" not in r for r in rules), (name, rules))

    def test_diff_parser_checks_binary_and_renamed_file_names(self):
        scanner = scan_public.Scanner(scan_public.Keywords(plain=["zhang weiwei"]))
        log = "\n".join(["commit " + "e" * 40, "    msg", "",
                         "diff --git a/zhang weiwei.png b/zhang weiwei.png", "new file mode 100644",
                         "Binary files /dev/null and b/zhang weiwei.png differ"])
        rules = [h.rule for h in scanner.scan_git_log(log)]
        self.assertIn("path-keyword:1", rules)
        self.assertNotIn("weiwei", "".join(str(h) for h in scanner.scan_git_log(log)).casefold())

    def test_format_characters_and_url_encoding_are_normalized(self):
        scanner = scan_public.Scanner(scan_public.Keywords(plain=["zhang weiwei"]))
        for line in ("Zhang Wei\u00adwei", "Zhang Wei\u200bwei", "Zhang%20Weiwei"):
            self.assertEqual(scanner.scan_line(line), ["keyword:1"], line)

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

    def test_home_path_without_trailing_slash(self):
        bare = HOME_MAC.rstrip("/")
        for line in (f"cd {bare}", f'"{bare}"', f"{HOME_WIN}".replace("\\", "\\\\")):
            self.assertEqual(self.scanner.scan_line(line), ["home-path"], line)
        self.assertEqual(self.scanner.scan_line("see https://example.com" + "/" + "home/feed"), [])
        for line in ("file://" + HOME_MAC + "a.md", "PATH=/bin:" + HOME_MAC + "bin"):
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

    def test_allowlist_location_requires_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.md").write_text("x\n", encoding="utf-8")
            allow = root / "allow.txt"
            allow.write_text("a.md:3\nlocalhost:3000\n", encoding="utf-8")
            locs, subs = scan_public.load_allowlist({"LS_ALLOWLIST_FILE": str(allow)}, root)
            self.assertEqual(locs, {("a.md", 3)})
            self.assertEqual(subs, ["localhost:3000"])

    def test_utf16_files_are_scanned(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.txt"
            p.write_bytes("hello Zhang Weiwei\n".encode("utf-16"))
            scanner = scan_public.Scanner(scan_public.Keywords(plain=["zhang weiwei"]))
            self.assertEqual([h.rule for h in scanner.scan_file(p, "x.txt")], ["keyword:1"])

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

    def test_extra_path_includes_next_static_bundles(self):
        (self.repo / "dirty.md").write_text("clean now\n", encoding="utf-8")
        chunks = self.repo / "out" / "_next" / "static" / "chunks"
        chunks.mkdir(parents=True)
        (chunks / "a.js").write_text("var a=1;zhang weiwei\n", encoding="utf-8")
        result = self.run_cli("--path", "out")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout.strip(), "out/_next/static/chunks/a.js:1 rule=keyword:1")

    def test_bad_hash_secret_exits_2(self):
        result = self.run_cli(env={**self.env, "PERSONAL_KEYWORD_HASHES": "12:not-a-hash"})
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")

    def test_missing_extra_path_exits_2(self):
        self.assertEqual(self.run_cli("--path", "nope").returncode, 2)

    def test_keyword_in_file_name_is_withheld(self):
        (self.repo / "dirty.md").write_text("clean now\n", encoding="utf-8")
        (self.repo / "zhang weiwei notes.md").write_text("mentions Zhang Weiwei\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=self.repo, check=True)
        result = self.run_cli()
        self.assertEqual(result.returncode, 1)
        self.assertNotIn("weiwei", result.stdout.casefold())
        self.assertIn("rule=path-keyword:1", result.stdout)
        self.assertIn(":1 rule=keyword:1", result.stdout)

    def test_oversize_file_is_reported_not_skipped(self):
        (self.repo / "dirty.md").write_text("clean now\n", encoding="utf-8")
        old = scan_public.MAX_FILE_BYTES
        scan_public.MAX_FILE_BYTES = 4
        try:
            hits = scan_public.Scanner(scan_public.Keywords()).scan_file(self.repo / "clean.md", "clean.md")
        finally:
            scan_public.MAX_FILE_BYTES = old
        self.assertEqual([str(h) for h in hits], ["clean.md:0 rule=unscanned:too-large"])

    def test_diff_stdin_scans_messages_and_added_lines_of_every_commit(self):
        (self.repo / "dirty.md").write_text("clean now\n", encoding="utf-8")
        log = "\n".join([
            "commit " + "a" * 40,
            "    Remove a name",
            "",
            "diff --git a/n.md b/n.md",
            "--- a/n.md",
            "+++ b/n.md",
            "@@ -1,2 +1,1 @@",
            " keep",
            "-written by Zhang Weiwei",
            "commit " + "b" * 40,
            "    Add notes for Zhang Weiwei",
            "",
            "diff --git a/n.md b/n.md",
            "--- /dev/null",
            "+++ b/n.md",
            "@@ -0,0 +1,2 @@",
            "+keep",
            "+written by Zhang Weiwei",
        ])
        script = Path(__file__).resolve().parents[1] / "scan_public.py"
        result = subprocess.run([sys.executable, str(script), "--diff-stdin"], cwd=self.repo, env=self.env,
                                input=log, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout.split("\n")[:2], [
            "bbbbbbbbbbbb:message:1 rule=keyword:1",
            "bbbbbbbbbbbb:n.md:2 rule=keyword:1",
        ])
        self.assertNotIn("aaaaaaaaaaaa:n.md", result.stdout)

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
