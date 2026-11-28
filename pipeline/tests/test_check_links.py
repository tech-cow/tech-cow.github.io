"""Tests for pipeline/check_links.py."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check_links  # noqa: E402


def write(root: Path, rel: str, body: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"<!doctype html><html><body>{body}</body></html>", encoding="utf-8")


class CheckLinksTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write(self.root, "index.html", '<a href="/docs/">docs</a><script src="/_next/app.js"></script>')
        (self.root / "_next").mkdir()
        (self.root / "_next" / "app.js").write_text("", encoding="utf-8")
        write(self.root, "docs/index.html", '<a href="a/">a</a><a href="/docs/b/#kv-cache">b</a>'
                                            '<a href="https://example.com/x">ext</a><a href="#top">top</a>'
                                            '<h1 id="top">t</h1>')
        write(self.root, "docs/a/index.html", '<a href="../b/">b</a><img src="/img.png">')
        (self.root / "img.png").write_bytes(b"png")
        write(self.root, "docs/b/index.html", '<h2 id="kv-cache">KV Cache</h2><a href="mailto:x">m</a>')

    def tearDown(self):
        self.tmp.cleanup()

    def test_clean_site(self):
        self.assertEqual(check_links.check(self.root), [])
        self.assertEqual(check_links.main([str(self.root)]), 0)

    def test_missing_page(self):
        write(self.root, "docs/c/index.html", '<a href="/docs/nope/">x</a>')
        problems = check_links.check(self.root)
        self.assertEqual(len(problems), 1)
        self.assertIn("docs/c/index.html", problems[0])
        self.assertIn("/docs/nope/", problems[0])
        self.assertEqual(check_links.main([str(self.root)]), 1)

    def test_missing_asset(self):
        write(self.root, "docs/d/index.html", '<img src="/missing.png">')
        self.assertEqual(len(check_links.check(self.root)), 1)

    def test_missing_anchor(self):
        write(self.root, "docs/e/index.html", '<a href="/docs/b/#flashattention">x</a>')
        problems = check_links.check(self.root)
        self.assertEqual(len(problems), 1)
        self.assertIn("missing anchor", problems[0])
        self.assertEqual(check_links.check(self.root, anchors=False), [])

    def test_extensionless_and_html_suffix(self):
        (self.root / "api").mkdir()
        (self.root / "api" / "search").write_text("{}", encoding="utf-8")
        write(self.root, "about.html", "")
        write(self.root, "docs/f/index.html", '<a href="/api/search">s</a><a href="/about">a</a>')
        self.assertEqual(check_links.check(self.root), [])

    def test_escape_root(self):
        write(self.root, "docs/g/index.html", '<a href="../../../../etc/passwd">x</a><a href="/../outside">y</a>')
        problems = check_links.check(self.root)
        self.assertEqual(len(problems), 2)
        self.assertTrue(all("escapes the export root" in p for p in problems), problems)

    def test_absolute_links_to_own_origin_are_checked(self):
        write(self.root, "docs/h/index.html",
              '<a href="https://tech-cow.github.io/docs/b/#kv-cache">ok</a>'
              '<a href="https://tech-cow.github.io/docs/gone/">bad</a>'
              '<a href="https://other.example/docs/gone/">external</a>')
        problems = check_links.check(self.root)
        self.assertEqual(len(problems), 1)
        self.assertIn("/docs/gone/", problems[0])

    def test_srcset_targets_are_checked(self):
        write(self.root, "docs/i/index.html", '<img srcset="/img.png 1x, /missing@2x.png 2x">')
        problems = check_links.check(self.root)
        self.assertEqual(len(problems), 1)
        self.assertIn("missing@2x.png", problems[0])

    def test_srcset_parsing(self):
        self.assertEqual(check_links.srcset_urls("/a.png 1x,/b.png\t2x, /c.png"), ["/a.png", "/b.png", "/c.png"])
        self.assertEqual(check_links.srcset_urls("data:image/png;base64,AAAA 1x, /d.png 2x"), ["/d.png"])

    def test_empty_export_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(check_links.main([tmp]), 1)


if __name__ == "__main__":
    unittest.main()
