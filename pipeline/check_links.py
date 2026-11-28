#!/usr/bin/env python3
"""Check that every internal link in a static export resolves to an exported file.

Usage: python3 pipeline/check_links.py out/

Scans href and src attributes in every .html file. External links (http, https, mailto, data, ...)
are skipped. A path resolves when it maps to a file the way GitHub Pages serves it:
"/a/" -> a/index.html, "/a" -> a, a.html or a/index.html. When a link has a #fragment and points at
an HTML page, the target page must contain an element with that id (pass --no-anchors to skip).
Exit code 1 when a link is broken.

Standard library only; Python 3.12 compatible.
"""

from __future__ import annotations

import argparse
import sys
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

LINK_ATTRS = {"href", "src"}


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


def is_internal(link: str) -> bool:
    if not link or link.startswith("//"):
        return False
    scheme = urlsplit(link).scheme
    return scheme == ""


def check(root: Path, anchors: bool = True) -> list[str]:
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
        for line, link in info.links:
            if not is_internal(link):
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
                if ".." in PurePosixPath(path).parts:
                    problems.append(f"{shown} {link} (escapes the export root)")
                    continue
                target = resolve_path(root, path)
                if target is None:
                    problems.append(f"{shown} {link} (no exported file)")
                    continue
            if anchors and fragment and target.suffix == ".html" and fragment not in parsed(target).ids:
                problems.append(f"{shown} {link} (missing anchor #{fragment})")
    return problems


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
    args = parser.parse_args(argv)
    if not args.root.is_dir():
        print(f"check_links: {args.root} is not a directory", file=sys.stderr)
        return 2
    problems = check(args.root, anchors=not args.no_anchors)
    pages = len(list(args.root.rglob("*.html")))
    if problems:
        for problem in problems:
            print(problem)
        print(f"check_links: {len(problems)} broken link(s) in {pages} pages", file=sys.stderr)
        return 1
    print(f"check_links: {pages} pages, all internal links resolve")
    return 0


if __name__ == "__main__":
    sys.exit(main())
