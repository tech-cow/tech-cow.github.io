# Linear transformations and matrices, from the video's 2x2 example to GPT-2 small (L2 lesson code).
#
# Run from the repository root:
#
#     uv run python examples/linear-transformations/run.py
#
# What it does:
#   1. Takes the 2x2 matrix from 3Blue1Brown, Essence of linear algebra, chapter 3 (i-hat lands on
#      (1, -2), j-hat on (3, 0)) and shows its columns are where the basis vectors land, and that
#      v = (-1, 2) lands on -1 * column 0 + 2 * column 1 = (5, 2). Repeats the check for the video's
#      rotation and shear.
#   2. Checks linearity, f(a x + b y) == a f(x) + b f(y), with exact integers for the matrix, and
#      shows two non-linear maps from the video (one moves the origin, one bends lines) failing it.
#   3. Builds nanoGPT's GPT (vendored, unmodified, commit 3adf61e) with the Hugging Face "gpt2"
#      weights at a pinned revision. Block 0's c_attn without its bias is a linear map from 768 to
#      2304 numbers: its columns are where the 768 basis vectors land, and the linearity check
#      passes up to float32 rounding. With the bias added back, the origin moves.
#   4. Runs the same check on block 0's LayerNorm (ln_1) and on GELU: both fail by a wide margin.
#
# Writes output.txt and output.json next to this file and prints output.txt to stdout.
# CPU only, seeded, deterministic algorithms, one thread: two runs give identical files.

import contextlib
import importlib.util
import io
import json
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
DECIMALS = 4
# Scalars for the linearity check. a + b != 1, so an added bias cannot cancel out by accident.
A_SCALAR = 2.0
B_SCALAR = -0.5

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
    """Round a tensor (or float) to DECIMALS and return plain Python floats."""
    if isinstance(t, torch.Tensor):
        t = t.tolist()
    if isinstance(t, list):
        return [rnd(v) for v in t]
    return round(float(t), DECIMALS) + 0.0


def shape(t):
    return list(t.shape)


def fmt_shape(s):
    return "[" + ", ".join(str(n) for n in s) + "]"


def fmt_vec(v):
    return "(" + ", ".join(str(int(n)) for n in v.tolist()) + ")"


def fmt_int_matrix(m, indent):
    """Integer matrix as aligned rows, one line per row."""
    rows = m.tolist()
    w = max(len(str(n)) for row in rows for n in row)
    return [indent + "[" + " ".join(f"{n:>{w}d}" for n in row) + "]" for row in rows]


def fmt_floats(values):
    return " ".join(f"{v:.{DECIMALS}f}" for v in values)


def fmt_int(n):
    return f"{n:,}"


def linearity_gap(f, x, y, a, b):
    """Max abs difference between f(a x + b y) and a f(x) + b f(y), and the largest |output|."""
    lhs = f(a * x + b * y)
    rhs = a * f(x) + b * f(y)
    return (lhs - rhs).abs().max().item(), rhs.abs().max().item()


def main():
    lines = []
    out = lines.append
    records = []

    def int_matrix(label, name, m, indent="    "):
        out(f"  {label}")
        lines.extend(fmt_int_matrix(m, indent))
        records.append({"name": name, "type": "ints", "value": m.tolist()})

    out("Linear transformations and matrices, from a 2x2 example to GPT-2 small (block 0)")
    out("")

    # ---------- a. the columns are where the basis vectors land ----------
    i_hat = torch.tensor([1, 0], dtype=torch.long)
    j_hat = torch.tensor([0, 1], dtype=torch.long)
    M = torch.tensor([[1, 3], [-2, 0]], dtype=torch.long)  # video: i-hat to (1, -2), j-hat to (3, 0)
    Mi, Mj = M @ i_hat, M @ j_hat
    cols_ok = bool(torch.equal(Mi, M[:, 0]) and torch.equal(Mj, M[:, 1]))
    assert cols_ok
    v = torch.tensor([-1, 2], dtype=torch.long)
    combo = v[0] * Mi + v[1] * Mj
    Mv = M @ v
    v_ok = bool(torch.equal(combo, Mv))
    assert v_ok

    out("a. A matrix records where the basis vectors land: its columns")
    int_matrix("M (video example):", "a.M", M)
    out(f"  M @ i-hat = M @ {fmt_vec(i_hat)} = {fmt_vec(Mi)} = column 0 of M")
    out(f"  M @ j-hat = M @ {fmt_vec(j_hat)} = {fmt_vec(Mj)} = column 1 of M")
    out(f"  columns equal the images of i-hat and j-hat: {cols_ok}")
    out(f"  v = {fmt_vec(v)} = -1 * i-hat + 2 * j-hat")
    out(f"  -1 * {fmt_vec(Mi)} + 2 * {fmt_vec(Mj)} = {fmt_vec(combo)}")
    out(f"  M @ v = {fmt_vec(Mv)}")
    out(f"  same linear combination of the landed basis vectors: {v_ok}")
    out("  In general (x, y) lands on x * (1, -2) + y * (3, 0) = (1x + 3y, -2x + 0y).")
    records.append({"name": "a.M_i_hat", "type": "ints", "value": Mi.tolist()})
    records.append({"name": "a.M_j_hat", "type": "ints", "value": Mj.tolist()})
    records.append({"name": "a.v", "type": "ints", "value": v.tolist()})
    records.append({"name": "a.M_v", "type": "ints", "value": Mv.tolist()})

    examples = [
        ("rotation 90 degrees counterclockwise", "a.rotation", [[0, -1], [1, 0]]),
        ("shear (i-hat fixed, j-hat to (1, 1))", "a.shear", [[1, 1], [0, 1]]),
    ]
    for label, name, rows in examples:
        R = torch.tensor(rows, dtype=torch.long)
        Rv = R @ v
        ok = bool(torch.equal(Rv, v[0] * R[:, 0] + v[1] * R[:, 1]))
        assert ok
        out(f"  {label}: i-hat to {fmt_vec(R[:, 0])}, j-hat to {fmt_vec(R[:, 1])}, "
            f"v lands on {fmt_vec(Rv)}, column check {ok}")
        records.append({"name": name, "type": "ints", "value": rows})
        records.append({"name": name + "_v", "type": "ints", "value": Rv.tolist()})
    out("")

    # ---------- b. the linearity check ----------
    x2 = torch.tensor([3, 1], dtype=torch.long)
    y2 = torch.tensor([-2, 5], dtype=torch.long)
    a2, b2 = 2, -3
    lhs = M @ (a2 * x2 + b2 * y2)
    rhs = a2 * (M @ x2) + b2 * (M @ y2)
    lin_ok = bool(torch.equal(lhs, rhs))
    assert lin_ok
    origin_ok = bool(torch.equal(M @ torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long)))

    def translate(p):  # moves every point one step right: lines stay straight, the origin moves
        return p + torch.tensor([1, 0], dtype=torch.long)

    def bend(p):  # (x, y) to (x, y + x * x): straight lines through the origin get curved
        return torch.stack([p[0], p[1] + p[0] * p[0]])

    out("b. Linearity: f(a x + b y) == a f(x) + b f(y) for every x, y, a, b")
    out(f"  x = {fmt_vec(x2)}, y = {fmt_vec(y2)}, a = {a2}, b = {b2}, a x + b y = {fmt_vec(a2 * x2 + b2 * y2)}")
    out(f"  M @ (a x + b y)       = {fmt_vec(lhs)}")
    out(f"  a (M @ x) + b (M @ y) = {fmt_vec(rhs)}")
    out(f"  equal: {lin_ok}; M @ (0, 0) = (0, 0): {origin_ok}")
    records.append({"name": "b.matrix_lhs", "type": "ints", "value": lhs.tolist()})
    records.append({"name": "b.matrix_rhs", "type": "ints", "value": rhs.tolist()})
    for label, name, f in [
        ("translate by (1, 0) (moves the origin)", "b.translate", translate),
        ("bend (x, y) to (x, y + x*x) (curves lines)", "b.bend", bend),
    ]:
        fl = f(a2 * x2 + b2 * y2)
        fr = a2 * f(x2) + b2 * f(y2)
        ok = bool(torch.equal(fl, fr))
        assert not ok
        out(f"  {label}: f(a x + b y) = {fmt_vec(fl)}, a f(x) + b f(y) = {fmt_vec(fr)}, equal: {ok}")
        records.append({"name": name + "_lhs", "type": "ints", "value": fl.tolist()})
        records.append({"name": name + "_rhs", "type": "ints", "value": fr.tolist()})
    out("")

    # ---------- c. GPT-2 small, block 0 c_attn ----------
    nanogpt = load_nanogpt()
    model = build_gpt2_small(nanogpt)
    tokenizer = AutoTokenizer.from_pretrained(GPT2_MODEL, revision=GPT2_REVISION)
    ids = tokenizer.encode(SENTENCE)
    tokens = [tokenizer.decode([i]) for i in ids]
    T = len(ids)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    block0 = model.transformer.h[0]
    ln_1, c_attn = block0.ln_1, block0.attn.c_attn
    gelu = block0.mlp.gelu
    a, b = A_SCALAR, B_SCALAR
    p, q = 1, 2  # token positions used as x and y (' cat' and ' sat')

    with torch.no_grad():
        # GPT.forward (model.py lines 174 to 179) up to the residual stream entering block 0.
        pos = torch.arange(0, T, dtype=torch.long, device=device)
        h = model.transformer.wte(idx) + model.transformer.wpe(pos)  # [1, T, 768]
        u = ln_1(h)  # c_attn input, Block.forward line 104
        x, y = u[0, p], u[0, q]  # two real 768-number vectors

        W, bias = c_attn.weight, c_attn.bias  # nn.Linear stores [out, in] = [2304, 768]

        def f(t):  # c_attn without its bias: a pure matrix
            return t @ W.T

        qkv = c_attn(u)  # [1, T, 2304], model.py line 56
        q_, k_, v_ = qkv.split(768, dim=2)
        written = u @ W.T + bias
        diff_written = (written - qkv).abs().max().item()
        assert diff_written < 1e-4

        # Column k of W is where basis vector e_k lands.
        k_basis = 0
        e_k = torch.zeros(768)
        e_k[k_basis] = 1.0
        f_ek = f(e_k)
        col_k = W[:, k_basis]
        diff_col = (f_ek - col_k).abs().max().item()
        assert diff_col == 0.0

        gap_lin, scale_lin = linearity_gap(f, x, y, a, b)
        gap_lin_64, _ = linearity_gap(lambda t: t @ W.double().T, x.double(), y.double(), a, b)
        gap_bias, scale_bias = linearity_gap(c_attn, x, y, a, b)
        expected_bias_gap = abs(1 - a - b) * bias.abs().max().item()
        f0 = f(torch.zeros(768)).abs().max().item()
        c0 = c_attn(torch.zeros(768)).abs().max().item()

        # ---------- d. LayerNorm and GELU ----------
        hx, hy = h[0, p], h[0, q]  # LayerNorm input: the residual stream itself
        gap_ln, scale_ln = linearity_gap(ln_1, hx, hy, a, b)
        ln_scale_2x = ln_1(2.0 * hx)
        ln_scale_gap = (ln_scale_2x - 2.0 * ln_1(hx)).abs().max().item()
        ln_same_gap = (ln_scale_2x - ln_1(hx)).abs().max().item()
        gx, gy = qkv[0, p], qkv[0, q]  # any real vectors work; reuse the c_attn outputs
        gap_gelu, scale_gelu = linearity_gap(gelu, gx, gy, a, b)
        gelu_pts = torch.tensor([-2.0, -1.0, 1.0, 2.0])
        gelu_vals = gelu(gelu_pts)

    n_in, n_out = W.shape[1], W.shape[0]
    out(f"c. GPT-2 small, block 0 c_attn: a linear map from {n_in} to {n_out} numbers")
    out(f"  Sentence: {SENTENCE!r}, T = {T} tokens")
    out("  Tokens: " + " ".join(repr(t) for t in tokens))
    out("  h = wte(idx) + wpe(pos); u = ln_1(h); qkv = c_attn(u); q, k, v = qkv.split(768, dim=2)")
    out(f"  u.shape = {fmt_shape(shape(u))}, qkv.shape = {fmt_shape(shape(qkv))}, "
        f"q, k, v shapes = {fmt_shape(shape(q_))} each")
    out(f"  c_attn.weight.shape = {fmt_shape(shape(W))}  nn.Linear stores [out, in]: one column per input dimension")
    out(f"  c_attn.bias.shape = {fmt_shape(shape(bias))}")
    out(f"  max abs difference, u @ c_attn.weight.T + c_attn.bias vs c_attn(u): {diff_written:.3e}")
    out(f"  f(t) = t @ c_attn.weight.T (bias removed). Basis vector e_{k_basis} (a 1 in slot {k_basis}, 767 zeros):")
    out(f"    f(e_{k_basis})[:4]           = {fmt_floats(rnd(f_ek[:4]))}")
    out(f"    c_attn.weight[:4, {k_basis}] = {fmt_floats(rnd(col_k[:4]))}")
    out(f"    max abs difference over all {n_out} numbers: {diff_col:.3e}  (column {k_basis} is where e_{k_basis} lands)")
    out(f"  Linearity with x = u[0, {p}] ({tokens[p]!r}), y = u[0, {q}] ({tokens[q]!r}), a = {a}, b = {b}:")
    out(f"    max abs difference, f(a x + b y) vs a f(x) + b f(y): {gap_lin:.3e} "
        f"(largest output magnitude {scale_lin:.{DECIMALS}f})")
    out(f"    same check in float64: {gap_lin_64:.3e} (the float32 gap is rounding)")
    out(f"  With the bias back, c_attn(t) = f(t) + bias:")
    out(f"    f(0) max abs = {f0:.3e}, c_attn(0) max abs = {c0:.{DECIMALS}f} (the origin moves)")
    out(f"    max abs difference, c_attn(a x + b y) vs a c_attn(x) + b c_attn(y): {gap_bias:.{DECIMALS}f}")
    out(f"    expected |1 - a - b| * max |bias| = {expected_bias_gap:.{DECIMALS}f}")
    out("  The bias is a translation, like the video's map that moves the origin: c_attn is linear plus a shift.")
    out("")

    out("d. LayerNorm and GELU are not linear: the same check fails")
    out(f"  ln_1 on the residual stream, x = h[0, {p}], y = h[0, {q}], a = {a}, b = {b}:")
    out(f"    max abs difference, ln_1(a x + b y) vs a ln_1(x) + b ln_1(y): {gap_ln:.{DECIMALS}f} "
        f"(largest output magnitude {scale_ln:.{DECIMALS}f})")
    out(f"    ln_1(2 x) vs 2 ln_1(x): {ln_scale_gap:.{DECIMALS}f};  ln_1(2 x) vs ln_1(x): {ln_same_gap:.3e}")
    out("    LayerNorm divides by the vector's own spread, so doubling the input does not double the output.")
    out(f"  GELU on x = qkv[0, {p}], y = qkv[0, {q}] ({n_out} numbers each), a = {a}, b = {b}:")
    out(f"    max abs difference, gelu(a x + b y) vs a gelu(x) + b gelu(y): {gap_gelu:.{DECIMALS}f} "
        f"(largest output magnitude {scale_gelu:.{DECIMALS}f})")
    out(f"    gelu at -2, -1, 1, 2: {fmt_floats(rnd(gelu_vals))}  (gelu(-x) is not -gelu(x))")
    out("  Nonlinear steps like GELU keep stacked linear layers from collapsing into one matrix (next lesson).")
    out("")
    out(f"torch {torch.__version__.split('+')[0]}, transformers {transformers.__version__}, "
        f"nanoGPT {NANOGPT_COMMIT}, gpt2 revision {GPT2_REVISION}")
    text = "\n".join(lines) + "\n"

    records += [
        {"name": "c.tokens", "type": "strings", "value": tokens},
        {"name": "c.token_ids", "type": "ints", "value": ids},
        {"name": "c.u.shape", "type": "shape", "value": shape(u)},
        {"name": "c.qkv.shape", "type": "shape", "value": shape(qkv)},
        {"name": "c.q.shape", "type": "shape", "value": shape(q_)},
        {"name": "c.c_attn.weight.shape", "type": "shape", "value": shape(W)},
        {"name": "c.c_attn.bias.shape", "type": "shape", "value": shape(bias)},
        {"name": "c.max_abs_diff_written", "type": "float", "decimals": DECIMALS, "value": rnd(diff_written)},
        {"name": "c.f_e0_first4", "type": "floats", "decimals": DECIMALS, "value": rnd(f_ek[:4])},
        {"name": "c.W_col0_first4", "type": "floats", "decimals": DECIMALS, "value": rnd(col_k[:4])},
        {"name": "c.scalars", "type": "floats", "decimals": DECIMALS, "value": [a, b]},
        {"name": "c.linearity_gap", "type": "float", "decimals": DECIMALS, "value": rnd(gap_lin)},
        {"name": "c.linearity_gap_float64", "type": "float", "decimals": DECIMALS, "value": rnd(gap_lin_64)},
        {"name": "c.linearity_scale", "type": "float", "decimals": DECIMALS, "value": rnd(scale_lin)},
        {"name": "c.with_bias_gap", "type": "float", "decimals": DECIMALS, "value": rnd(gap_bias)},
        {"name": "c.with_bias_expected_gap", "type": "float", "decimals": DECIMALS, "value": rnd(expected_bias_gap)},
        {"name": "c.c_attn_at_origin", "type": "float", "decimals": DECIMALS, "value": rnd(c0)},
        {"name": "d.ln_1_gap", "type": "float", "decimals": DECIMALS, "value": rnd(gap_ln)},
        {"name": "d.ln_1_scale", "type": "float", "decimals": DECIMALS, "value": rnd(scale_ln)},
        {"name": "d.ln_1_double_gap", "type": "float", "decimals": DECIMALS, "value": rnd(ln_scale_gap)},
        {"name": "d.gelu_gap", "type": "float", "decimals": DECIMALS, "value": rnd(gap_gelu)},
        {"name": "d.gelu_scale", "type": "float", "decimals": DECIMALS, "value": rnd(scale_gelu)},
        {"name": "d.gelu_at_points", "type": "floats", "decimals": DECIMALS, "value": rnd(gelu_vals)},
    ]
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
