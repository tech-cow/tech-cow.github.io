# Vectors: three views of a vector, from 2D arrows to the 768-number token vectors of GPT-2 small
# (L2 lesson code).
#
# Run from the repository root:
#
#     uv run python examples/vectors/run.py
#
# What it does:
#   1. Three views of one vector (3Blue1Brown, Essence of linear algebra, chapter 1): an arrow
#      from the origin (length and direction), an ordered list of numbers (the video's house
#      example, where order matters), and anything you can add and scale (the rules checked on
#      integer vectors).
#   2. The video's two operations on 2D vectors: (1, 2) + (3, -1) component by component, and
#      the scalars 2, 1/3 and -1.8 applied to (3, 1), with the length before and after.
#   3. Builds nanoGPT's GPT (vendored, unmodified, commit 3adf61e) with the Hugging Face "gpt2"
#      weights at a pinned revision and looks up token vectors: each token is one row of the
#      [50257, 768] embedding table, so it is a list of 768 numbers.
#   4. Adds a token vector and a position vector (wte + wpe) and checks the sum against the
#      tensor nanoGPT's own GPT.forward builds; scales a token vector; computes vector norms.
#
# Writes output.txt and output.json next to this file and prints output.txt to stdout.
# CPU only, seeded, deterministic algorithms, one thread: two runs give identical files.

import contextlib
import importlib.util
import io
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import transformers
from transformers import AutoTokenizer, GPT2LMHeadModel

GPT2_MODEL = "gpt2"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
NANOGPT_COMMIT = "3adf61e154c3fe3fca428ad6bc3818b27a3b8291"
SENTENCE = "The cat sat on the mat because it was tired"
LOOKUP_TOKENS = ["The", " cat", " mat"]  # tokens whose vectors are printed (skipped if not in SENTENCE)
ADD_TOKEN = " cat"  # token used for wte + wpe, scaling and norms
FIRST = 8  # how many of the 768 numbers to print
DECIMALS = 4

HERE = Path(__file__).resolve().parent
VENDORED_MODEL = HERE.parent / "_vendor" / "nanogpt" / "model.py"

torch.manual_seed(1337)
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
transformers.utils.logging.set_verbosity_error()
transformers.utils.logging.disable_progress_bar()
device = torch.device("cpu")


def load_nanogpt():
    """Import the vendored nanoGPT model.py by file path (it is never edited)."""
    sys.dont_write_bytecode = True  # keep the vendored folder free of __pycache__
    spec = importlib.util.spec_from_file_location("nanogpt_model", VENDORED_MODEL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_gpt2_small(nanogpt):
    """GPT-2 small in nanoGPT, weights copied from the pinned Hugging Face revision.

    Mirrors GPT.from_pretrained in examples/_vendor/nanogpt/model.py, lines 215 to 259.
    nanoGPT's own from_pretrained cannot take a revision, so the copy is repeated here.
    """
    config = nanogpt.GPTConfig(
        n_layer=12, n_head=12, n_embd=768,  # model.py line 217 ('gpt2')
        vocab_size=50257, block_size=1024, bias=True,  # model.py lines 223 to 225
    )
    with contextlib.redirect_stdout(io.StringIO()):  # GPT.__init__ prints a parameter count
        model = nanogpt.GPT(config)
    sd = model.state_dict()
    sd_keys = [k for k in sd.keys() if not k.endswith(".attn.bias")]

    model_hf = GPT2LMHeadModel.from_pretrained(GPT2_MODEL, revision=GPT2_REVISION)
    sd_hf = model_hf.state_dict()
    sd_keys_hf = [k for k in sd_hf.keys() if not k.endswith(".attn.masked_bias")]
    sd_keys_hf = [k for k in sd_keys_hf if not k.endswith(".attn.bias")]
    transposed = ["attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight"]
    assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
    for k in sd_keys_hf:
        if any(k.endswith(w) for w in transposed):
            # Hugging Face stores these as Conv1D (in, out); nanoGPT uses nn.Linear (out, in).
            assert sd_hf[k].shape[::-1] == sd[k].shape
            with torch.no_grad():
                sd[k].copy_(sd_hf[k].t())
        else:
            assert sd_hf[k].shape == sd[k].shape
            with torch.no_grad():
                sd[k].copy_(sd_hf[k])
    del model_hf, sd_hf
    model.to(device)
    model.eval()
    return model


def rnd(t):
    """Round a tensor (or float) to DECIMALS and return plain Python floats (no -0.0)."""
    if isinstance(t, torch.Tensor):
        t = t.tolist()
    if isinstance(t, list):
        return [rnd(v) for v in t]
    return round(float(t), DECIMALS) + 0.0


def shape(t):
    return list(t.shape)


def fmt_shape(s):
    return "[" + ", ".join(str(n) for n in s) + "]"


def fmt_ints(v):
    return "(" + ", ".join(str(int(n)) for n in v) + ")"


def fmt_floats(values):
    return "(" + ", ".join(f"{v:.{DECIMALS}f}" for v in values) + ")"


def fmt_row(values):
    return " ".join(f"{v:>{DECIMALS + 4}.{DECIMALS}f}" for v in values)


def fmt_int(n):
    return f"{n:,}"


def norm(t):
    return torch.linalg.vector_norm(t).item()


def main():
    lines = []
    out = lines.append
    records = []

    def rec(name, kind, value, decimals=None):
        r = {"name": name, "type": kind}
        if decimals is not None:
            r["decimals"] = decimals
        r["value"] = value
        records.append(r)

    out("Vectors: three views, from 2D arrows to the 768-number token vectors of GPT-2 small")
    out("")

    # ---------- a. three views of a vector ----------
    out("a. Three views of a vector")
    v = torch.tensor([1, 2], dtype=torch.float64)
    length_v = norm(v)
    angle_v = math.degrees(math.atan2(v[1].item(), v[0].item()))
    out("  Arrow view: an arrow from the origin, defined by its length and direction.")
    out(f"    v = {fmt_ints(v)}: length sqrt(1^2 + 2^2) = {length_v:.{DECIMALS}f}, "
        f"direction {angle_v:.{DECIMALS}f} degrees from the x-axis")
    coords = torch.tensor([-2, 3], dtype=torch.long)
    out(f"    coordinates {fmt_ints(coords)}: walk {abs(int(coords[0]))} left along the x-axis, "
        f"then {int(coords[1])} up; written as a column to tell it apart from a point")
    rec("a.v_length", "float", rnd(length_v), DECIMALS)
    rec("a.v_angle_deg", "float", rnd(angle_v), DECIMALS)

    house = torch.tensor([2600, 300000], dtype=torch.long)  # [square feet, price in dollars]
    swapped = house.flip(0)
    out("  List view: an ordered list of numbers; the length of the list is the dimension.")
    out(f"    house = [square feet, price] = {fmt_ints(house.tolist())}, shape {fmt_shape(shape(house))}")
    out(f"    same numbers, other order = {fmt_ints(swapped.tolist())}")
    out(f"    equal: {bool(torch.equal(house, swapped))}  (order matters)")
    rec("a.house", "ints", house.tolist())
    rec("a.house.shape", "shape", shape(house))
    rec("a.house_equals_swapped", "int", int(torch.equal(house, swapped)))

    out("  Rules view: anything you can add and multiply by a number, following these rules.")
    p = torch.tensor([1, 2], dtype=torch.long)
    q = torch.tensor([3, -1], dtype=torch.long)
    r = torch.tensor([-2, 3], dtype=torch.long)
    a, b = 2, -3
    rules = [
        ("p + q == q + p", torch.equal(p + q, q + p)),
        ("(p + q) + r == p + (q + r)", torch.equal((p + q) + r, p + (q + r))),
        ("a * (p + q) == a * p + a * q", torch.equal(a * (p + q), a * p + a * q)),
        ("(a + b) * p == a * p + b * p", torch.equal((a + b) * p, a * p + b * p)),
        ("a * (b * p) == (a * b) * p", torch.equal(a * (b * p), (a * b) * p)),
        ("1 * p == p", torch.equal(1 * p, p)),
    ]
    out(f"    p = {fmt_ints(p)}, q = {fmt_ints(q)}, r = {fmt_ints(r)}, a = {a}, b = {b}")
    for label, ok in rules:
        assert ok, label
        out(f"    {label:<30} {ok}")
    rec("a.rules_hold", "ints", [int(ok) for _, ok in rules])
    out("")

    # ---------- b. the two operations in 2D ----------
    out("b. The two operations in 2D (the video's numbers)")
    s = p + q
    out("  Addition, tip to tail = add matching components:")
    by_component = ", ".join(f"{int(x)} + {int(y)}" if y >= 0 else f"{int(x)} + ({int(y)})" for x, y in zip(p, q))
    out(f"    {fmt_ints(p)} + {fmt_ints(q)} = ({by_component}) = {fmt_ints(s)}")
    rec("b.sum", "ints", s.tolist())

    u = torch.tensor([3, 1], dtype=torch.float64)
    len_u = norm(u)
    out(f"  Scaling u = {fmt_ints(u)}, length {len_u:.{DECIMALS}f}: multiply every component by the scalar")
    scalars = [("2", 2.0), ("1/3", 1.0 / 3.0), ("-1.8", -1.8)]
    scaled_values = []
    scaled_lengths = []
    for label, c in scalars:
        su = c * u
        len_su = norm(su)
        assert abs(len_su - abs(c) * len_u) < 1e-12
        out(f"    {label:>4} * u = {fmt_floats(rnd(su)):<18} length {len_su:.{DECIMALS}f} = |{label}| x {len_u:.{DECIMALS}f}")
        scaled_values.append(rnd(su))
        scaled_lengths.append(rnd(len_su))
    out("    A negative scalar flips the arrow, then stretches it.")
    rec("b.u_length", "float", rnd(len_u), DECIMALS)
    rec("b.scaled", "floats", scaled_values, DECIMALS)
    rec("b.scaled_lengths", "floats", scaled_lengths, DECIMALS)
    out("")

    # ---------- c. GPT-2 small: a token is a 768-number vector ----------
    nanogpt = load_nanogpt()
    model = build_gpt2_small(nanogpt)
    cfg = model.config
    wte = model.transformer.wte.weight  # token embedding table
    wpe = model.transformer.wpe.weight  # position embedding table
    tokenizer = AutoTokenizer.from_pretrained(GPT2_MODEL, revision=GPT2_REVISION)
    ids = tokenizer.encode(SENTENCE)
    tokens = [tokenizer.decode([i]) for i in ids]
    T = len(ids)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    label_w = max(len(repr(t)) for t in tokens) + 2

    out("c. GPT-2 small: every token is a vector of n_embd = 768 numbers")
    out(f"  n_embd = {cfg.n_embd} = n_head {cfg.n_head} x head_size {cfg.n_embd // cfg.n_head}")
    out(f"  wte.weight.shape = {fmt_shape(shape(wte))}  [vocab_size, n_embd], one row per token")
    out(f"  wpe.weight.shape = {fmt_shape(shape(wpe))}  [block_size, n_embd], one row per position")
    out(f"  Sentence: {SENTENCE!r}, T = {T} tokens")
    for i, (tid, tok) in enumerate(zip(ids, tokens)):
        out(f"    {i:2d}  id {tid:5d}  {tok!r}")
    rec("c.tokens", "strings", tokens)
    rec("c.token_ids", "ints", ids)
    rec("c.wte.weight.shape", "shape", shape(wte))
    rec("c.wpe.weight.shape", "shape", shape(wpe))

    out(f"  Token vectors (rows of wte), first {FIRST} of 768 numbers:")
    with torch.no_grad():
        for tok in [t for t in LOOKUP_TOKENS if t in tokens]:
            tid = ids[tokens.index(tok)]
            row = wte[tid]
            out(f"    wte[{tid:5d}] {tok!r:<{label_w}} shape {fmt_shape(shape(row))}  "
                f"{fmt_row(rnd(row[:FIRST]))}")
            rec(f"c.wte[{tid}].shape", "shape", shape(row))
            rec(f"c.wte[{tid}][:{FIRST}]", "floats", rnd(row[:FIRST]), DECIMALS)

        tok_emb = model.transformer.wte(idx)  # model.py line 177
        same_rows = all(torch.equal(tok_emb[0, i], wte[ids[i]]) for i in range(T))
        assert same_rows
    out(f"  wte(idx).shape = {fmt_shape(shape(tok_emb))}  (B, T, n_embd): the sentence is {T} vectors of 768")
    out(f"  wte(idx)[0, i] equals row wte[id_i] exactly for every i: {same_rows}  (lookup = pick a row)")
    rec("c.tok_emb.shape", "shape", shape(tok_emb))
    rec("c.lookup_equals_row", "int", int(same_rows))
    out("")

    # ---------- d. addition and scaling in 768 dimensions ----------
    captured = {}

    def hook(_module, inputs, _output):
        captured["x"] = inputs[0].detach().clone()

    handle = model.transformer.drop.register_forward_hook(hook)
    with torch.no_grad():
        pos = torch.arange(0, T, dtype=torch.long, device=device)
        pos_emb = model.transformer.wpe(pos)  # model.py line 178, (T, n_embd)
        x = tok_emb + pos_emb  # broadcast over the batch dimension
        model(idx)  # GPT.forward, model.py line 179: x = self.transformer.drop(tok_emb + pos_emb)
    handle.remove()
    model_equal = bool(torch.equal(x, captured["x"]))
    assert model_equal

    k = tokens.index(ADD_TOKEN)
    e = tok_emb[0, k]
    pvec = pos_emb[k]
    xk = x[0, k]
    elementwise = bool(torch.equal(xk, torch.stack([e[i] + pvec[i] for i in range(cfg.n_embd)])))
    assert elementwise

    out("d. Addition and scaling with 768 numbers")
    out(f"  Addition: token vector + position vector, {ADD_TOKEN!r} at position {k}")
    add_rows = [
        (f"wte[{ids[k]}][:{FIRST}]", e),
        (f"wpe[{k}][:{FIRST}]", pvec),
        (f"(wte[{ids[k]}] + wpe[{k}])[:{FIRST}]", xk),
    ]
    add_w = max(len(label) for label, _ in add_rows)
    for label, t in add_rows:
        out(f"    {label:<{add_w}} {fmt_row(rnd(t[:FIRST]))}")
    out(f"    Printed values are rounded to {DECIMALS} decimals after the arithmetic, so the last digit can differ")
    out("    from adding or scaling the printed numbers by hand.")
    out(f"    sum computed one component at a time equals the tensor sum: {elementwise}")
    out(f"    pos_emb.shape = {fmt_shape(shape(pos_emb))}, x = wte(idx) + wpe(pos), x.shape = {fmt_shape(shape(x))}")
    out(f"    x equals the tok_emb + pos_emb inside nanoGPT's GPT.forward: {model_equal}")
    rec("d.wpe[k][:8]", "floats", rnd(pvec[:FIRST]), DECIMALS)
    rec("d.x[k][:8]", "floats", rnd(xk[:FIRST]), DECIMALS)
    rec("d.pos_emb.shape", "shape", shape(pos_emb))
    rec("d.x.shape", "shape", shape(x))
    rec("d.x_equals_model", "int", int(model_equal))

    norm_e = norm(e)
    out(f"  Scaling: multiply all 768 numbers of wte[{ids[k]}] by a scalar")
    scale_norms = []
    for c in [2.0, -1.0, 0.5]:
        se = c * e
        n_se = norm(se)
        out(f"    {c:>4} * wte[{ids[k]}][:{FIRST}] {fmt_row(rnd(se[:FIRST]))}   norm {n_se:.{DECIMALS}f}")
        scale_norms.append(rnd(n_se))
    out(f"    norm of wte[{ids[k]}] = {norm_e:.{DECIMALS}f}; scaling by c multiplies the norm by |c|")
    rec("d.scaled_norms", "floats", scale_norms, DECIMALS)
    out("")

    # ---------- e. norms ----------
    norm_p = norm(pvec)
    norm_x = norm(xk)
    triangle = norm_x <= norm_e + norm_p
    assert triangle
    with torch.no_grad():
        wte_norms = torch.linalg.vector_norm(wte, dim=1)
        wpe_norms = torch.linalg.vector_norm(wpe, dim=1)
    out("e. Norm = length of the arrow: sqrt of the sum of squares of all components")
    out(f"  2D: |{fmt_ints(v)}| = {length_v:.{DECIMALS}f}, |{fmt_ints(u)}| = {len_u:.{DECIMALS}f}")
    out(f"  |wte[{ids[k]}]|             = {norm_e:.{DECIMALS}f}  ({ADD_TOKEN!r})")
    out(f"  |wpe[{k}]|                = {norm_p:.{DECIMALS}f}  (position {k})")
    out(f"  |wte[{ids[k]}] + wpe[{k}]|    = {norm_x:.{DECIMALS}f}")
    out(f"  |a + b| <= |a| + |b|: {norm_x:.{DECIMALS}f} <= {norm_e + norm_p:.{DECIMALS}f}  {triangle}")
    out(f"  norms of all {wte.shape[0]} token vectors:  min {wte_norms.min().item():.{DECIMALS}f}  "
        f"mean {wte_norms.mean().item():.{DECIMALS}f}  max {wte_norms.max().item():.{DECIMALS}f}")
    out(f"  norms of all {wpe.shape[0]} position vectors: min {wpe_norms.min().item():.{DECIMALS}f}  "
        f"mean {wpe_norms.mean().item():.{DECIMALS}f}  max {wpe_norms.max().item():.{DECIMALS}f}")
    rec("e.norms", "floats", rnd([norm_e, norm_p, norm_x]), DECIMALS)
    rec("e.wte_norm_stats", "floats", rnd([wte_norms.min(), wte_norms.mean(), wte_norms.max()]), DECIMALS)
    rec("e.wpe_norm_stats", "floats", rnd([wpe_norms.min(), wpe_norms.mean(), wpe_norms.max()]), DECIMALS)
    out("")

    # ---------- f. what 768 numbers cost ----------
    bytes_fp32 = cfg.n_embd * wte.element_size()
    n_wte = wte.numel()
    n_x = x.numel()
    out("f. What 768 numbers cost in memory")
    out(f"  dtype {str(wte.dtype).replace('torch.', '')}, {wte.element_size()} bytes per number")
    out(f"  one token vector:  {cfg.n_embd} x {wte.element_size()} = {fmt_int(bytes_fp32)} bytes "
        f"({fmt_int(cfg.n_embd * 2)} bytes in 16-bit)")
    out(f"  x for this sentence: {T} x {cfg.n_embd} = {fmt_int(n_x)} numbers = {fmt_int(n_x * wte.element_size())} bytes")
    out(f"  wte table: {wte.shape[0]} x {cfg.n_embd} = {fmt_int(n_wte)} numbers = "
        f"{fmt_int(n_wte * wte.element_size())} bytes")
    rec("f.bytes_per_token_vector", "int", bytes_fp32)
    rec("f.x_numel", "int", n_x)
    rec("f.wte_numel", "int", n_wte)
    out("")
    out(f"torch {torch.__version__.split('+')[0]}, transformers {transformers.__version__}, "
        f"nanoGPT {NANOGPT_COMMIT}, gpt2 revision {GPT2_REVISION}")
    text = "\n".join(lines) + "\n"

    payload = {
        "version": 1,
        "records": records,
        "meta": {
            "torch": torch.__version__.split("+")[0],
            "transformers": transformers.__version__,
            "nanogpt_commit": NANOGPT_COMMIT,
            "gpt2_revision": GPT2_REVISION,
        },
    }

    (HERE / "output.txt").write_text(text, encoding="ascii")
    (HERE / "output.json").write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
    print(text, end="")


if __name__ == "__main__":
    main()
