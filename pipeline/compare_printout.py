#!/usr/bin/env python3
"""Compare two structured printout files (output.json) produced by examples/<id>/run.py.

A printout file looks like:

    {"version": 1, "records": [
        {"name": "q.shape", "type": "shape", "value": [1, 12, 8, 64]},
        {"name": "att[0,0,-1,:]", "type": "floats", "decimals": 4, "value": [0.1234, 0.8766]},
        {"name": "tokens", "type": "strings", "value": ["Hello", " world"]},
        {"name": "n_params", "type": "int", "value": 124439808},
        {"name": "token_ids", "type": "ints", "value": [15496, 995]},
        {"name": "loss", "type": "float", "decimals": 4, "value": 10.8231}
    ], "meta": {"torch": "2.x", "commit": "..."}}

Rules:
  * Records are matched by name. A missing, extra or retyped record is a difference.
  * shape, int, ints and strings must match exactly. ints may be a list or a
    nested list (for example [[58, 64], [139, 154]]); its shape must match and
    every element is compared, each difference printed with its index.
  * floats (a list, or a nested list such as a 10 x 10 attention matrix) and
    float (a single number) are rounded to the record's "decimals" and then
    compared element by element with an absolute tolerance (--atol, default
    1e-4). For floats the shape of the nested list must match first.
  * The top-level "meta" object (torch version, commits) is ignored.

Usage:
    compare_printout.py <expected.json> <actual.json> [--atol 1e-4]

Exit codes:
    0  the two printouts match
    1  at least one difference (each one is printed)
    2  input error (unreadable file, invalid JSON, wrong version or schema)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

__version__ = "1.0.0"

TYPES = {"shape", "int", "ints", "strings", "floats", "float"}
DECIMAL_TYPES = {"floats", "float"}
EPS = 1e-12


class InputError(Exception):
    pass


def load(path: str) -> dict[str, dict]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError(f"{path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("version") != 1:
        raise InputError(f"{path}: expected an object with \"version\": 1")
    records = data.get("records")
    if not isinstance(records, list):
        raise InputError(f"{path}: \"records\" must be a list")
    out: dict[str, dict] = {}
    for i, rec in enumerate(records):
        if not isinstance(rec, dict) or not isinstance(rec.get("name"), str):
            raise InputError(f"{path}: record {i} needs a string \"name\"")
        if rec.get("type") not in TYPES:
            raise InputError(f"{path}: record {rec['name']!r} has unknown type {rec.get('type')!r}")
        if "value" not in rec:
            raise InputError(f"{path}: record {rec['name']!r} has no \"value\"")
        if rec["type"] in DECIMAL_TYPES:
            dec = rec.get("decimals")
            if not isinstance(dec, int) or isinstance(dec, bool) or dec < 0:
                raise InputError(f"{path}: {rec['type']} record {rec['name']!r} needs a non-negative int \"decimals\"")
        if rec["type"] in ("int",) and not _is_int(rec["value"]):
            raise InputError(f"{path}: int record {rec['name']!r} needs an integer value")
        if rec["type"] == "shape" and not (
            isinstance(rec["value"], list) and all(_is_int(v) for v in rec["value"])
        ):
            raise InputError(f"{path}: shape record {rec['name']!r} needs a list of integers")
        if rec["type"] == "ints" and not (isinstance(rec["value"], list) and _all_ints(rec["value"])):
            raise InputError(f"{path}: ints record {rec['name']!r} needs a (nested) list of integers")
        if rec["type"] == "float" and not _is_number(rec["value"]):
            raise InputError(f"{path}: float record {rec['name']!r} needs a single number")
        if rec["name"] in out:
            raise InputError(f"{path}: duplicate record name {rec['name']!r}")
        out[rec["name"]] = rec
    return out


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _all_ints(value) -> bool:
    """True for an integer or a (nested) list whose leaves are all integers."""
    return all(_all_ints(v) for v in value) if isinstance(value, list) else _is_int(value)


def _compare_ints(name, exp, act, index, diffs):
    """Element-wise exact comparison for (nested) integer lists of the same shape."""
    if isinstance(exp, list) and isinstance(act, list):
        for i, (e, a) in enumerate(zip(exp, act)):
            _compare_ints(name, e, a, f"{index}[{i}]", diffs)
    elif exp != act:
        diffs.append(f"{name}{index}: expected {exp}, actual {act}")


def nested_shape(value):
    """Shape of a rectangular nested list ([] for a scalar), or None when ragged."""
    if not isinstance(value, list):
        return []
    if not value:
        return [0]
    inner = [nested_shape(v) for v in value]
    if any(s is None for s in inner) or any(s != inner[0] for s in inner):
        return None
    return [len(value)] + inner[0]


def _compare_floats(name, exp, act, decimals, atol, index, diffs):
    if isinstance(exp, list) or isinstance(act, list):
        if not (isinstance(exp, list) and isinstance(act, list)):
            diffs.append(f"{name}{index}: structure differs: expected {exp!r}, actual {act!r}")
            return
        if len(exp) != len(act):
            diffs.append(f"{name}{index}: length differs: expected {len(exp)}, actual {len(act)}")
            return
        for i, (e, a) in enumerate(zip(exp, act)):
            _compare_floats(name, e, a, decimals, atol, f"{index}[{i}]", diffs)
        return
    if not (_is_number(exp) and _is_number(act)):
        diffs.append(f"{name}{index}: not a number: expected {exp!r}, actual {act!r}")
        return
    if math.isnan(exp) or math.isnan(act):
        if not (math.isnan(exp) and math.isnan(act)):
            diffs.append(f"{name}{index}: expected {exp!r}, actual {act!r}")
        return
    if math.isinf(exp) or math.isinf(act):
        if exp != act:
            diffs.append(f"{name}{index}: expected {exp!r}, actual {act!r}")
        return
    re_, ra = round(exp, decimals), round(act, decimals)
    if abs(re_ - ra) > atol + EPS:
        diffs.append(f"{name}{index}: expected {re_:.{decimals}f}, actual {ra:.{decimals}f} (diff {abs(re_ - ra):.3g} > atol {atol:g})")


def compare(expected: dict[str, dict], actual: dict[str, dict], atol: float = 1e-4) -> list[str]:
    diffs: list[str] = []
    for name, exp in expected.items():
        act = actual.get(name)
        if act is None:
            diffs.append(f"{name}: missing in actual")
            continue
        if exp["type"] != act["type"]:
            diffs.append(f"{name}: type differs: expected {exp['type']}, actual {act['type']}")
            continue
        if exp["type"] == "floats":
            es, as_ = nested_shape(exp["value"]), nested_shape(act["value"])
            if es is not None and as_ is not None and es != as_:
                diffs.append(f"{name}: shape differs: expected {es}, actual {as_}")
                continue
            # Compare at the precision the page shows (the expected record's decimals).
            _compare_floats(name, exp["value"], act["value"], exp["decimals"], atol, "", diffs)
        elif exp["type"] == "float":
            _compare_floats(name, exp["value"], act["value"], exp["decimals"], atol, "", diffs)
        elif exp["type"] == "ints":
            es, as_ = nested_shape(exp["value"]), nested_shape(act["value"])
            if es is None or as_ is None or es != as_:
                diffs.append(f"{name}: shape differs: expected {es or 'ragged'}, actual {as_ or 'ragged'}")
                continue
            _compare_ints(name, exp["value"], act["value"], "", diffs)
        elif exp["value"] != act["value"] or type(exp["value"]) is not type(act["value"]):
            diffs.append(f"{name}: expected {json.dumps(exp['value'], ensure_ascii=False)}, actual {json.dumps(act['value'], ensure_ascii=False)}")
    for name in actual:
        if name not in expected:
            diffs.append(f"{name}: extra record in actual")
    return diffs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare two output.json printouts (exit 0 match, 1 differences, 2 input error).")
    parser.add_argument("expected", help="reference output.json (for example the committed one)")
    parser.add_argument("actual", help="freshly produced output.json")
    parser.add_argument("--atol", type=float, default=1e-4, help="absolute tolerance for floats (default 1e-4)")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)
    if not math.isfinite(args.atol) or args.atol < 0:
        print("error: --atol must be a finite number >= 0", file=sys.stderr)  # nan would pass every comparison
        return 2
    try:
        expected = load(args.expected)
        actual = load(args.actual)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    diffs = compare(expected, actual, args.atol)
    for d in diffs:
        print(d)
    if diffs:
        print(f"{len(diffs)} difference(s)", file=sys.stderr)
        return 1
    print(f"ok: {len(expected)} record(s) match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
