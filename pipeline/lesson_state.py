#!/usr/bin/env python3
"""Per-lesson redo budget and pipeline state.

State lives in $LS_PRIVATE_DIR/state/<lesson-id>.json (default
<main checkout>/.cache/lessons/state/), never in the repo:

    {
      "lesson_id": "self-attention",
      "phase": "L2",
      "attempts": {"L1": {"count": 1, "reasons": ["overlap"]}},
      "tier": "extra-high",
      "conversation_urls": ["https://chatgpt.com/c/..."],
      "last_error": null,
      "updated_at": "2026-11-27T10:00:00Z"
    }

Every layer has one redo counter shared by the three redo reasons
(reviewer-fail, overlap, depersonalize). At most 2 redos are allowed per layer:
the third bump is still recorded, but exits 3 to mean "needs the author".

Usage:
    lesson_state.py bump <lesson-id> <layer> <reason>
    lesson_state.py set <lesson-id> <key> <value>
    lesson_state.py show <lesson-id>

    layer:  L1, L2, L3, validation
    reason: reviewer-fail, overlap, depersonalize
    key:    phase, tier, last_error (value "-" clears it),
            conversation_url (appended to conversation_urls, no duplicates)

Writes go to a temporary file in the same directory, are fsynced, then
atomically renamed over the state file.

Exit codes:
    0  ok
    2  usage error (bad lesson id, layer, reason or key; corrupt state file)
    3  redo budget used up for this layer: needs the author
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

__version__ = "1.0.0"

MAX_REDOS = 2
LAYERS = ("L1", "L2", "L3", "validation")
REASONS = ("reviewer-fail", "overlap", "depersonalize")
SET_KEYS = ("phase", "tier", "last_error", "conversation_url")
LESSON_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
EXIT_OK, EXIT_USAGE, EXIT_NEEDS_AUTHOR = 0, 2, 3


class UsageError(Exception):
    pass


def main_checkout() -> Path:
    out = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], capture_output=True, text=True, check=True).stdout.strip()
    return Path(out).parent


def private_dir() -> Path:
    env = os.environ.get("LS_PRIVATE_DIR")
    return Path(env) if env else main_checkout() / ".cache" / "lessons"


def state_path(lesson_id: str) -> Path:
    if not LESSON_ID_RE.match(lesson_id):
        raise UsageError(f"invalid lesson id {lesson_id!r} (expected [a-z0-9][a-z0-9-]*)")
    return private_dir() / "state" / f"{lesson_id}.json"


def empty_state(lesson_id: str) -> dict:
    return {
        "lesson_id": lesson_id,
        "phase": None,
        "attempts": {},
        "tier": None,
        "conversation_urls": [],
        "last_error": None,
        "updated_at": None,
    }


def load(lesson_id: str) -> dict:
    path = state_path(lesson_id)
    state = empty_state(lesson_id)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise UsageError(f"corrupt state file for {lesson_id}: {exc}") from exc
        if not isinstance(data, dict):
            raise UsageError(f"corrupt state file for {lesson_id}: not an object")
        state.update(data)
        attempts, urls = state.get("attempts"), state.get("conversation_urls")
        if not isinstance(attempts, dict) or not all(
            isinstance(v, dict) and isinstance(v.get("count", 0), int) and isinstance(v.get("reasons", []), list)
            for v in attempts.values()
        ):
            raise UsageError(f"corrupt state file for {lesson_id}: attempts must map layers to objects")
        if not isinstance(urls, list):
            raise UsageError(f"corrupt state file for {lesson_id}: conversation_urls must be a list")
    return state


def save(state: dict) -> Path:
    path = state_path(state["lesson_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    text = json.dumps(state, indent=2, ensure_ascii=False) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as fh:
        tmp = fh.name
        try:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        except BaseException:
            fh.close()
            os.unlink(tmp)
            raise
    try:
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
    return path


def bump(lesson_id: str, layer: str, reason: str) -> int:
    if layer not in LAYERS:
        raise UsageError(f"invalid layer {layer!r} (expected one of {', '.join(LAYERS)})")
    if reason not in REASONS:
        raise UsageError(f"invalid reason {reason!r} (expected one of {', '.join(REASONS)})")
    state = load(lesson_id)
    entry = state["attempts"].setdefault(layer, {"count": 0, "reasons": []})
    entry["count"] = int(entry.get("count", 0)) + 1
    entry.setdefault("reasons", []).append(reason)
    if entry["count"] > MAX_REDOS:
        state["last_error"] = f"redo budget used up for {layer} ({reason})"
    save(state)
    if entry["count"] > MAX_REDOS:
        print(f"{lesson_id} {layer}: redo {entry['count']} exceeds the limit of {MAX_REDOS}; needs the author (需作者处理)")
        return EXIT_NEEDS_AUTHOR
    print(f"{lesson_id} {layer}: redo {entry['count']}/{MAX_REDOS} ({reason}), {MAX_REDOS - entry['count']} left")
    return EXIT_OK


def set_key(lesson_id: str, key: str, value: str) -> int:
    if key not in SET_KEYS:
        raise UsageError(f"unknown key {key!r} (expected one of {', '.join(SET_KEYS)})")
    state = load(lesson_id)
    if key == "conversation_url":
        if value not in state["conversation_urls"]:
            state["conversation_urls"].append(value)
    elif key == "last_error" and value == "-":
        state["last_error"] = None
    else:
        state[key] = value
    save(state)
    print(f"{lesson_id}: {key} set")
    return EXIT_OK


def show(lesson_id: str) -> int:
    print(json.dumps(load(lesson_id), indent=2, ensure_ascii=False))
    return EXIT_OK


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # keep usage errors on exit code 2 without SystemExit surprises
        self.print_usage(sys.stderr)
        raise UsageError(message)


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(description="Per-lesson redo budget and pipeline state (exit 3 means needs the author).")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True, parser_class=_Parser)
    p = sub.add_parser("bump", help="count one redo of a layer")
    p.add_argument("lesson_id")
    p.add_argument("layer", help=", ".join(LAYERS))
    p.add_argument("reason", help=", ".join(REASONS))
    p = sub.add_parser("set", help="set a state field")
    p.add_argument("lesson_id")
    p.add_argument("key", help=", ".join(SET_KEYS))
    p.add_argument("value")
    p = sub.add_parser("show", help="print the state as JSON")
    p.add_argument("lesson_id")
    try:
        args = parser.parse_args(argv)
        if args.cmd == "bump":
            return bump(args.lesson_id, args.layer, args.reason)
        if args.cmd == "set":
            return set_key(args.lesson_id, args.key, args.value)
        return show(args.lesson_id)
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
