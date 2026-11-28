#!/usr/bin/env python3
"""Check that every internal link in a static export resolves to an exported file.

Usage: python3 pipeline/check_links.py out/ [--site-origin https://tech-cow.github.io]

Scans href, src and srcset attributes in every .html file. Links to other origins (and mailto, data, ...)
are skipped; absolute links to the site's own origin are checked like root-relative ones. A path resolves when it maps to a file the way GitHub Pages serves it:
"/a/" -> a/index.html, "/a" -> a, a.html or a/index.html. When a link has a #fragment and points at
an HTML page, the target page must contain an element with that id (pass --no-anchors to skip).
Exit code 1 when a link is broken or the directory has no HTML pages.

Standard library only; Python 3.12 compatible.
"""

from __future__ import annotations

import argparse
import sys
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

LINK_ATTRS = {"href", "src"}
DEFAULT_ORIGIN = "https://tech-cow.github.io"


def srcset_urls(value: str) -> list[str]:
    """URLs in a srcset value, following the HTML candidate parsing rules (data: URIs skipped)."""
    urls, i, n = [], 0, len(value)
    while i < n:
        while i < n and (value[i].isspace() or value[i] == ","):
            i += 1
        start = i
        while i < n and not value[i].isspace():
            i += 1
        url = value[start:i]
        if url.endswith(","):
            url = url.rstrip(",")
        else:
            depth = 0  # skip descriptors up to the next top-level comma
            while i < n and not (value[i] == "," and depth == 0):
                depth += {"(": 1, ")": -1}.get(value[i], 0)
                i += 1
        if url and not url.startswith("data:"):
            urls.append(url)
    return urls


class PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[tuple[int, str]] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if value is None:
                continue
            if name == "id":
                self.ids.add(value)
            elif name in LINK_ATTRS:
                self.links.append((self.getpos()[0], value))
            elif name in ("srcset", "imagesrcset"):
                for url in srcset_urls(value):
                    self.links.append((self.getpos()[0], url))

    handle_startendtag = handle_starttag


def parse(path: Path) -> PageParser:
    parser = PageParser()
    parser.feed(path.read_text(encoding="utf-8", errors="replace"))
    parser.close()
    return parser


def page_url(root: Path, page: Path) -> str:
    rel = page.relative_to(root).as_posix()
    if rel == "index.html":
        return "/"
    if rel.endswith("/index.html"):
        return "/" + rel[: -len("index.html")]
    return "/" + rel


def resolve_path(root: Path, url_path: str) -> Path | None:
    rel = url_path.lstrip("/")
    candidates = [root / rel / "index.html"] if url_path.endswith("/") or not rel else [
        root / rel,
        root / f"{rel}.html",
        root / rel / "index.html",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def internal_form(link: str, origin: str) -> str | None:
    """The link as a same-site path (keeping query and fragment), or None when it is external."""
    if not link:
        return None
    parts = urlsplit(link)
    if not parts.scheme and not link.startswith("//"):
        return link
    site = urlsplit(origin)
    if parts.netloc.lower() == site.netloc.lower() and parts.scheme in ("", "http", "https"):
        rest = parts.path or "/"
        if parts.query:
            rest += "?" + parts.query
        if parts.fragment:
            rest += "#" + parts.fragment
        return rest
    return None


def check(root: Path, anchors: bool = True, origin: str = DEFAULT_ORIGIN) -> list[str]:
    root = root.resolve()
    pages = sorted(root.rglob("*.html"))
    cache: dict[Path, PageParser] = {}

    def parsed(path: Path) -> PageParser:
        if path not in cache:
            cache[path] = parse(path)
        return cache[path]

    problems: list[str] = []
    for page in pages:
        base = page_url(root, page)
        info = parsed(page)
        for line, original in info.links:
            link = internal_form(original, origin)
            if link is None:
                continue
            parts = urlsplit(link)
            path = unquote(parts.path)
            fragment = unquote(parts.fragment)
            shown = f"{page.relative_to(root).as_posix()}:{line}"
            if not path:
                target = page
            else:
                if not path.startswith("/"):
                    directory = base if base.endswith("/") else str(PurePosixPath(base).parent) + "/"
                    path = str(PurePosixPath(directory + path))
                    path = _normalize(path) + ("/" if parts.path.endswith("/") else "")
                else:
                    path = _normalize(path) + ("/" if path.endswith("/") and path != "/" else "")
                if ".." in PurePosixPath(path).parts or _escapes(parts.path, base):
                    problems.append(f"{shown} {link} (escapes the export root)")
                    continue
                target = resolve_path(root, path)
                if target is None:
                    problems.append(f"{shown} {link} (no exported file)")
                    continue
            if anchors and fragment and target.suffix == ".html" and fragment not in parsed(target).ids:
                problems.append(f"{shown} {link} (missing anchor #{fragment})")
    return problems


def _escapes(raw_path: str, base: str) -> bool:
    """Whether a link path climbs above the export root."""
    joined = raw_path if raw_path.startswith("/") else base.rsplit("/", 1)[0] + "/" + raw_path
    depth = 0
    for part in joined.split("/"):
        if part in ("", "."):
            continue
        depth = depth - 1 if part == ".." else depth + 1
        if depth < 0:
            return True
    return False


def _normalize(path: str) -> str:
    out: list[str] = []
    for part in path.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if out:
                out.pop()
            else:
                out.append("..")
            continue
        out.append(part)
    return "/" + "/".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check internal links in a static export.")
    parser.add_argument("root", type=Path, help="export directory, e.g. out/")
    parser.add_argument("--no-anchors", action="store_true", help="do not check #fragment targets")
    parser.add_argument("--site-origin", default=DEFAULT_ORIGIN, help="links to this origin count as internal")
    args = parser.parse_args(argv)
    if not args.root.is_dir():
        print(f"check_links: {args.root} is not a directory", file=sys.stderr)
        return 2
    pages = len(list(args.root.rglob("*.html")))
    if pages == 0:
        print(f"check_links: no HTML pages under {args.root}", file=sys.stderr)
        return 1
    problems = check(args.root, anchors=not args.no_anchors, origin=args.site_origin)
    if problems:
        for problem in problems:
            print(problem)
        print(f"check_links: {len(problems)} broken link(s) in {pages} pages", file=sys.stderr)
        return 1
    print(f"check_links: {pages} pages, all internal links resolve")
    return 0


if __name__ == "__main__":
    sys.exit(main())
