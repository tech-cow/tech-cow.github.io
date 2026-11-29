# Vectors, three small experiments for the question-path page (questions 3, 5 and 8).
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
#   c. Token IDs and positions. The pinned GPT-2 tokenizer (Hugging Face "gpt2", revision
#      607a30d) splits a few sentences into tokens, so the page can show that the same word gets
#      the same token ID, and at which position it sits. ' cat' (leading space) and 'cat' differ.
#
# Writes output.txt (also printed to stdout) and output.json next to this file.
# CPU only, no randomness: two runs give byte-identical files. Part c reads the tokenizer from the
# local Hugging Face cache (downloaded once on first run).

import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent

INPUT = [1, 2, 3, 4]
WEIGHTS = [2, 3, 4, 5]
REORDERINGS = [[4, 3, 2, 1], [2, 1, 4, 3]]  # fixed, so the page can quote the sums
A = [3, 4]
B = [2, 1]
GPT2_MODEL = "gpt2"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"  # same revision as examples/vectors/run.py
SENTENCES = [
    "The river bank",
    "The central bank",
    "I ate an apple",
    "I bought an apple",
    "The cat saw the cat",
]
# (token, sentence i, sentence j): compare its token ID and position across the two sentences
SAME_WORD = [(" bank", 0, 1), (" apple", 2, 3)]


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

    out("Vectors: order times weights; the same + on a list, an array and a tensor; token IDs and positions")
    out("")

    # ---------- a. order times weights ----------
    out("a. Order matters: the same numbers in another order are another vector")
    va, vb = [3, 4], [4, 3]
    out(f"  A = {va}, B = {vb}")
    checks = [
        ("A == B", va == vb, "(as lists: different)"),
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

    # ---------- c. token IDs and positions ----------
    transformers.utils.logging.set_verbosity_error()
    tokenizer = AutoTokenizer.from_pretrained(GPT2_MODEL, revision=GPT2_REVISION)
    out("c. Token IDs and positions (GPT-2 tokenizer): the lookup sees only these IDs")
    split = []
    for n, sentence in enumerate(SENTENCES):
        ids = tokenizer.encode(sentence)
        tokens = [tokenizer.decode([i]) for i in ids]
        split.append((ids, tokens))
        pairs = ", ".join(f"{pos}:{ascii(tok)}={tid}" for pos, (tid, tok) in enumerate(zip(ids, tokens)))
        out(f"  {ascii(sentence):<22} {len(ids)} tokens  {pairs}")
        rec(f"c.s{n}.tokens", "strings", tokens)
        rec(f"c.s{n}.ids", "ints", ids)
    for word, i, j in SAME_WORD:
        (ids_i, tok_i), (ids_j, tok_j) = split[i], split[j]
        pi, pj = tok_i.index(word), tok_j.index(word)
        same_id = ids_i[pi] == ids_j[pj]
        same_pos = pi == pj
        out(f"  {ascii(word)}: id {ids_i[pi]} at position {pi} vs id {ids_j[pj]} at position {pj}; "
            f"same id: {same_id}, same position: {same_pos}")
        rec(f"c.{word.strip()}.same_id", "int", int(same_id))
        rec(f"c.{word.strip()}.same_position", "int", int(same_pos))
    ids_cat, tok_cat = split[4]
    cat_positions = [p for p, t in enumerate(tok_cat) if t == " cat"]
    out(f"  ' cat' in 'The cat saw the cat': id {ids_cat[cat_positions[0]]} at positions {cat_positions}"
        " (same id, different positions)")
    rec("c.cat_positions", "ints", cat_positions)
    with_space = tokenizer.encode(" cat")
    no_space = tokenizer.encode("cat")
    out(f"  ' cat' (leading space) -> {with_space}, 'cat' (no space) -> {no_space}: different tokens")
    rec("c.cat_with_space", "ints", with_space)
    rec("c.cat_no_space", "ints", no_space)
    out("")

    out(f"numpy {np.__version__}, torch {torch.__version__.split('+')[0]}, "
        f"transformers {transformers.__version__}, gpt2 revision {GPT2_REVISION}")
    text = "\n".join(lines) + "\n"
    assert text.isascii(), "output.txt must be ASCII"

    payload = {
        "version": 1,
        "records": records,
        "meta": {
            "numpy": np.__version__,
            "torch": torch.__version__.split("+")[0],
            "transformers": transformers.__version__,
            "gpt2_revision": GPT2_REVISION,
        },
    }
    body = json.dumps(payload, indent=2, ensure_ascii=True) + "\n"
    (HERE / "output.txt").write_bytes(text.encode("ascii"))
    (HERE / "output.json").write_bytes(body.encode("ascii"))
    print(text, end="")


if __name__ == "__main__":
    main()
