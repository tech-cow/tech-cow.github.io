# Vectors, two small experiments for the question-path page (questions 3 and 5).
#
# Run from the repository root:
#
#     uv run python examples/vectors/questions/run.py
#
# What it does:
#   a. Order times weights. The input [1, 2, 3, 4] is multiplied position by position with a
#      fixed weight vector [2, 3, 4, 5] and the products are summed (this is the dot product).
#      Two fixed reorderings of the same four numbers give different sums: the values did not
#      change, only which weight each value meets.
#   b. List vs NumPy vs PyTorch. The same + (and 2 *) on [3, 4] and [2, 1] concatenates (or
#      repeats) a Python list, but adds (or scales) component by component for a NumPy array
#      and a PyTorch tensor. The operands are unchanged afterwards: the result is a new object.
#
# Writes output.txt (also printed to stdout) and output.json next to this file.
# CPU only, no randomness: two runs give byte-identical files.

import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent

INPUT = [1, 2, 3, 4]
WEIGHTS = [2, 3, 4, 5]
REORDERINGS = [[4, 3, 2, 1], [2, 1, 4, 3]]  # fixed, so the page can quote the sums
A = [3, 4]
B = [2, 1]


def type_name(obj):
    """'list', 'numpy.ndarray' or 'torch.Tensor'."""
    t = type(obj)
    module = t.__module__
    return t.__name__ if module == "builtins" else f"{module.split('.')[0]}.{t.__name__}"


def weighted_sum(values, weights):
    products = [v * w for v, w in zip(values, weights)]
    return products, sum(products)


def by_position(values, weights):
    return " + ".join(f"{v}x{w}" for v, w in zip(values, weights))


def main():
    lines = []
    out = lines.append
    records = []

    def rec(name, kind, value):
        records.append({"name": name, "type": kind, "value": value})

    out("Vectors: order times weights, and the same + on a list, an array and a tensor")
    out("")

    # ---------- a. order times weights ----------
    out("a. Order matters: the same numbers in another order are another vector")
    va, vb = [3, 4], [4, 3]
    out(f"  A = {va}, B = {vb}")
    checks = [
        ("A == B", va == vb, "(as vectors: different)"),
        ("A[0] == B[0]", va[0] == vb[0], "(first component: 3 vs 4)"),
        ("sorted(A) == sorted(B)", sorted(va) == sorted(vb), "(sorting throws the positions away)"),
        ("set(A) == set(B)", set(va) == set(vb), "(a set ignores order)"),
    ]
    for label, ok, note in checks:
        out(f"    {label:<24}{str(ok):<7}{note}")
    rec("a.A_equals_B", "int", int(va == vb))
    rec("a.A0_equals_B0", "int", int(va[0] == vb[0]))
    rec("a.sorted_A_equals_sorted_B", "int", int(sorted(va) == sorted(vb)))
    rec("a.set_A_equals_set_B", "int", int(set(va) == set(vb)))

    out(f"  Fixed weights w = {WEIGHTS}; multiply position by position, then add:")
    products, total = weighted_sum(INPUT, WEIGHTS)
    dot = int(np.dot(np.array(INPUT), np.array(WEIGHTS)))
    assert dot == total
    out(f"    x = {INPUT}: {by_position(INPUT, WEIGHTS)} = {' + '.join(str(p) for p in products)} = {total}")
    rec("a.input", "ints", INPUT)
    rec("a.weights", "ints", WEIGHTS)
    rec("a.products", "ints", products)
    rec("a.sum", "int", total)

    sums = [total]
    for i, order in enumerate(REORDERINGS, start=1):
        p, s = weighted_sum(order, WEIGHTS)
        same_values = sorted(order) == sorted(INPUT)
        out(f"    x = {order}: {by_position(order, WEIGHTS)} = {' + '.join(str(v) for v in p)} = {s}")
        rec(f"a.reorder{i}", "ints", order)
        rec(f"a.reorder{i}.products", "ints", p)
        rec(f"a.reorder{i}.sum", "int", s)
        rec(f"a.reorder{i}.same_sorted_values", "int", int(same_values))
        sums.append(s)
    all_same_values = all(sorted(o) == sorted(INPUT) for o in REORDERINGS)
    all_differ = len(set(sums)) == len(sums)
    out(f"    sorted values equal in all three: {all_same_values}; sums {sums} all different: {all_differ}")
    out(f"    np.dot(x, w) for the first x = {dot}: this multiply-then-add is the dot product")
    rec("a.sums", "ints", sums)
    rec("a.sums_all_different", "int", int(all_differ))
    rec("a.np_dot", "int", dot)
    out("")

    # ---------- b. list vs NumPy vs PyTorch ----------
    out("b. The same + on a list, a NumPy array and a PyTorch tensor")
    out(f"  a = {A}, b = {B}")
    a_list, b_list = list(A), list(B)
    a_np, b_np = np.array(A), np.array(B)
    a_t, b_t = torch.tensor(A), torch.tensor(B)

    cases = [
        ("list", a_list, b_list, "a + b"),
        ("numpy", a_np, b_np, "np.array(a) + np.array(b)"),
        ("torch", a_t, b_t, "torch.tensor(a) + torch.tensor(b)"),
    ]
    label_w = max(len(label) for _, _, _, label in cases)
    for key, x, y, label in cases:
        result = x + y
        new_object = result is not x and result is not y
        values = result if isinstance(result, list) else result.tolist()
        out(f"    {label:<{label_w}} = {ascii(result)}"
            f"  type {type_name(result)}, {len(values)} numbers, new object: {new_object}")
        rec(f"b.{key}.sum", "ints", values)
        rec(f"b.{key}.sum.type", "strings", [type_name(result)])
        rec(f"b.{key}.sum.len", "int", len(values))
        rec(f"b.{key}.sum.new_object", "int", int(new_object))

    out("  Scaling with the same * :")
    scale_cases = [
        ("list", a_list, "2 * a"),
        ("numpy", a_np, "2 * np.array(a)"),
        ("torch", a_t, "2 * torch.tensor(a)"),
    ]
    for key, x, label in scale_cases:
        result = 2 * x
        values = result if isinstance(result, list) else result.tolist()
        out(f"    {label:<{label_w}} = {ascii(result)}  type {type_name(result)}")
        rec(f"b.{key}.scaled", "ints", values)

    unchanged = [
        ("list", a_list == A and b_list == B, f"a = {a_list}, b = {b_list}"),
        ("numpy", a_np.tolist() == A and b_np.tolist() == B, f"a = {a_np.tolist()}, b = {b_np.tolist()}"),
        ("torch", a_t.tolist() == A and b_t.tolist() == B, f"a = {a_t.tolist()}, b = {b_t.tolist()}"),
    ]
    out("  After the additions the operands are unchanged:")
    for key, ok, shown in unchanged:
        assert ok, key
        out(f"    {key:<6} {shown}  unchanged: {ok}")
        rec(f"b.{key}.operands_unchanged", "int", int(ok))
    out("")

    out(f"numpy {np.__version__}, torch {torch.__version__.split('+')[0]}")
    text = "\n".join(lines) + "\n"
    assert text.isascii(), "output.txt must be ASCII"

    payload = {
        "version": 1,
        "records": records,
        "meta": {"numpy": np.__version__, "torch": torch.__version__.split("+")[0]},
    }
    body = json.dumps(payload, indent=2, ensure_ascii=True) + "\n"
    (HERE / "output.txt").write_bytes(text.encode("ascii"))
    (HERE / "output.json").write_bytes(body.encode("ascii"))
    print(text, end="")


if __name__ == "__main__":
    main()
