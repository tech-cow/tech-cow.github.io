# Linear combinations, span and basis, from 2D vectors to the real GPT-2 small block 0 (L2 lesson code).
#
# Run from the repository root:
#
#     uv run python examples/linear-combinations/run.py
#
# What it does:
#   1. Writes the video's vector (3, -2) as 3 i-hat + (-2) j-hat (3Blue1Brown, Essence of linear
#      algebra, chapter 2), then finds its coordinates in a second basis v = (1, 2), w = (3, -1),
#      with exact fractions.
#   2. Decides whether two vectors are linearly dependent (2x2 determinant, rank), and shows a
#      third 3D vector that adds nothing to the span of the first two.
#   3. Builds nanoGPT's GPT (vendored, unmodified, commit 3adf61e) with the Hugging Face "gpt2"
#      weights at a pinned revision and shows that each of the 768 hidden dimensions is the
#      coefficient on one standard basis vector.
#   4. Block 0 attention: one head's output for one token is the value vectors weighted by the
#      attention weights (weights sum to 1); the term-by-term sum equals att @ v and, after c_proj,
#      nanoGPT's own attention output.
#   5. Block 0 MLP: c_proj's output is its 3072 weight columns weighted by the GELU activations
#      (plus the bias); the column-by-column sum equals c_proj(g) and nanoGPT's MLP output.
#      The block output is the residual stream: input + attention output + MLP output.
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
from fractions import Fraction
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, GPT2LMHeadModel

GPT2_MODEL = "gpt2"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
NANOGPT_COMMIT = "3adf61e154c3fe3fca428ad6bc3818b27a3b8291"
SENTENCE = "The cat sat on the mat because it was tired"
HEAD = 0  # which of the 12 heads in block 0 to write out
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


def fmt_frac(q):
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def fpar(q):
    """Fraction as text, negative values in parentheses."""
    return f"({fmt_frac(q)})" if q < 0 else fmt_frac(q)


def fmt_vec(v):
    """Integer or Fraction vector as (a, b, ...)."""
    if isinstance(v, torch.Tensor):
        v = v.tolist()
    return "(" + ", ".join(fmt_frac(Fraction(n)) for n in v) + ")"


def fmt_floats(values):
    return " ".join(f"{v:.{DECIMALS}f}" for v in values)


def det2(a, b):
    """Determinant of the 2x2 matrix with columns a and b."""
    return a[0] * b[1] - a[1] * b[0]


def main():
    lines = []
    out = lines.append
    records = []

    out("Linear combinations, span and basis, from 2D vectors to GPT-2 small (block 0)")
    out("")

    # ---------- a. coordinates are scalars on basis vectors ----------
    i_hat = [Fraction(1), Fraction(0)]
    j_hat = [Fraction(0), Fraction(1)]
    target = [Fraction(3), Fraction(-2)]  # the video's example vector
    x, y = target
    rebuilt = [x * i_hat[k] + y * j_hat[k] for k in range(2)]
    assert rebuilt == target
    out("a. Coordinates are scalars that scale the basis vectors")
    out(f"  i-hat = {fmt_vec(i_hat)}, j-hat = {fmt_vec(j_hat)}  (the standard basis)")
    out(f"  {fmt_vec(target)} = {fmt_frac(x)} * i-hat + ({fmt_frac(y)}) * j-hat"
        f" = {fmt_vec([x * c for c in i_hat])} + {fmt_vec([y * c for c in j_hat])} = {fmt_vec(rebuilt)}")

    # Same arrow, different basis: solve a * v + b * w = target exactly (Cramer's rule).
    v = [Fraction(1), Fraction(2)]
    w = [Fraction(3), Fraction(-1)]
    d = det2(v, w)
    a = det2(target, w) / d
    b = det2(v, target) / d
    back = [a * v[k] + b * w[k] for k in range(2)]
    assert back == target
    out(f"  Another basis: v = {fmt_vec(v)}, w = {fmt_vec(w)}")
    out(f"  solve a * v + b * w = {fmt_vec(target)}:  a = {fmt_frac(a)}, b = {fmt_frac(b)}")
    out(f"  check: ({fmt_frac(a)}) * {fmt_vec(v)} + ({fmt_frac(b)}) * {fmt_vec(w)} = {fmt_vec(back)}")
    out(f"  Same arrow, two coordinate lists: {fmt_vec([x, y])} in (i-hat, j-hat),"
        f" ({fmt_frac(a)}, {fmt_frac(b)}) in (v, w).")
    records += [
        {"name": "a.target", "type": "ints", "value": [int(x), int(y)]},
        {"name": "a.v", "type": "ints", "value": [int(c) for c in v]},
        {"name": "a.w", "type": "ints", "value": [int(c) for c in w]},
        {"name": "a.coords_vw", "type": "strings", "value": [fmt_frac(a), fmt_frac(b)]},
    ]
    out("")

    # ---------- b. linear dependence ----------
    out("b. Linearly dependent or independent?")
    out("  Two 2D vectors are dependent exactly when det [p q] = p0*q1 - p1*q0 is 0 (they line up).")
    pairs = [
        ("v, w", v, w),
        ("v, u", v, [Fraction(-2), Fraction(-4)]),
    ]
    dep_records = []
    for label, p, q in pairs:
        dd = det2(p, q)
        rank = int(torch.linalg.matrix_rank(torch.tensor([[float(c) for c in p], [float(c) for c in q]],
                                                         dtype=torch.float64)))
        dependent = dd == 0
        note = "dependent, span is a line" if dependent else "independent, span is the whole plane"
        names = label.split(", ")
        out(f"  {names[0]} = {fmt_vec(p)}, {names[1]} = {fmt_vec(q)}:"
            f" det = {fpar(p[0])}*{fpar(q[1])} - {fpar(p[1])}*{fpar(q[0])}"
            f" = {fmt_frac(dd)}, rank {rank}: {note}")
        if dependent:
            out(f"    u = {fmt_frac(q[0] / p[0])} * v: one is a scaled copy of the other")
        dep_records.append({"pair": label, "det": int(dd), "rank": rank})
    assert [r["rank"] for r in dep_records] == [2, 1]

    u1 = torch.tensor([1, 0, 2], dtype=torch.float64)
    u2 = torch.tensor([0, 1, 1], dtype=torch.float64)
    u3 = 2 * u1 - u2  # sits on the span of u1 and u2
    u4 = torch.tensor([0, 0, 1], dtype=torch.float64)  # does not
    r12 = int(torch.linalg.matrix_rank(torch.stack([u1, u2])))
    r123 = int(torch.linalg.matrix_rank(torch.stack([u1, u2, u3])))
    r124 = int(torch.linalg.matrix_rank(torch.stack([u1, u2, u4])))
    assert (r12, r123, r124) == (2, 2, 3)
    fv = lambda t: fmt_vec([int(c) for c in t.tolist()])
    out(f"  In 3D: u1 = {fv(u1)}, u2 = {fv(u2)} span a plane (rank {r12}).")
    out(f"    u3 = 2*u1 - u2 = {fv(u3)}: rank of [u1, u2, u3] = {r123}, still a plane (u3 is redundant)")
    out(f"    u4 = {fv(u4)}: rank of [u1, u2, u4] = {r124}, the span is all of 3D space")
    records += [
        {"name": "b.det_rank_vw_vu", "type": "ints", "value": [[r["det"], r["rank"]] for r in dep_records]},
        {"name": "b.rank_3d", "type": "ints", "value": [r12, r123, r124]},
    ]
    out("")

    # ---------- GPT-2 small, block 0 ----------
    nanogpt = load_nanogpt()
    model = build_gpt2_small(nanogpt)
    tokenizer = AutoTokenizer.from_pretrained(GPT2_MODEL, revision=GPT2_REVISION)
    ids = tokenizer.encode(SENTENCE)
    tokens = [tokenizer.decode([i]) for i in ids]
    T = len(ids)
    t = T - 1  # the last token, which may attend to every token
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    block0 = model.transformer.h[0]
    attn = block0.attn
    C = model.config.n_embd
    nh = attn.n_head
    hs = C // nh

    with torch.no_grad():
        # GPT.forward, model.py lines 174 to 179: token plus position embeddings.
        pos = torch.arange(0, T, dtype=torch.long, device=device)
        h0 = model.transformer.wte(idx) + model.transformer.wpe(pos)

        # ---------- c. a hidden vector in the standard basis ----------
        e = torch.eye(C, dtype=h0.dtype)  # e[i] is the i-th standard basis vector of R^768
        coords = h0[0, t]
        rebuilt_h = torch.zeros(C, dtype=h0.dtype)
        for i in range(C):
            rebuilt_h = rebuilt_h + coords[i] * e[i]
        basis_equal = bool(torch.equal(rebuilt_h, coords))
        assert basis_equal

        # ---------- d. attention output = weighted sum of value vectors ----------
        xa = block0.ln_1(h0)
        q, k, vv = attn.c_attn(xa).split(C, dim=2)  # model.py line 56
        q = q.view(1, T, nh, hs).transpose(1, 2)  # (B, nh, T, hs), lines 57 to 59
        k = k.view(1, T, nh, hs).transpose(1, 2)
        vv = vv.view(1, T, nh, hs).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))  # the manual path, lines 67 to 70
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
        att = att.masked_fill(~mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        y_heads = att @ vv  # (B, nh, T, T) @ (B, nh, T, hs) -> (B, nh, T, hs), line 71

        weights = att[0, HEAD, t]  # [T]
        values = vv[0, HEAD]  # [T, hs]
        by_hand = torch.zeros(hs, dtype=values.dtype)
        for s in range(T):
            by_hand = by_hand + weights[s] * values[s]
        diff_head = (by_hand - y_heads[0, HEAD, t]).abs().max().item()
        wsum = weights.sum().item()
        masked_ok = bool(torch.all(att[0, :, :, :][:, ~mask] == 0))
        rank_v = int(torch.linalg.matrix_rank(values.double()))

        y_cat = y_heads.transpose(1, 2).contiguous().view(1, T, C)  # line 72
        attn_by_hand = attn.c_proj(y_cat)  # line 75
        attn_mod = attn(xa)  # nanoGPT's own forward (flash path)
        diff_attn = (attn_by_hand - attn_mod).abs().max().item()
        assert diff_head < 1e-4 and diff_attn < 1e-4 and abs(wsum - 1.0) < 1e-5 and masked_ok

        # ---------- e. MLP output = weighted sum of c_proj columns ----------
        h1 = h0 + attn_mod  # Block.forward line 104
        xm = block0.ln_2(h1)
        g = block0.mlp.gelu(block0.mlp.c_fc(xm))  # lines 88 to 89, [1, T, 3072]
        W = block0.mlp.c_proj.weight  # nn.Linear stores [out, in] = [768, 3072]
        bias = block0.mlp.c_proj.bias
        acts = g[0, t]  # 3072 coefficients for this token
        col_sum = torch.zeros(C, dtype=W.dtype)
        for j in range(W.shape[1]):
            col_sum = col_sum + acts[j] * W[:, j]  # column j is a vector in R^768
        z_by_cols = col_sum + bias
        z_mod = block0.mlp.c_proj(g)[0, t]  # line 90
        mlp_mod = block0.mlp(xm)[0, t]  # nanoGPT's own MLP.forward
        diff_cols = (z_by_cols - z_mod).abs().max().item()
        diff_mlp = (z_by_cols - mlp_mod).abs().max().item()
        z64 = W.double() @ acts.double() + bias.double()
        diff_cols_64 = (z64 - z_by_cols.double()).abs().max().item()
        assert diff_cols < 1e-4 and diff_mlp < 1e-4
        n_pos = int((acts > 0).sum())
        n_small = int((acts.abs() < 0.01).sum())
        top = torch.topk(acts.abs(), 3)
        top_idx = top.indices.tolist()
        col_stats = []  # per top column: norm, largest hidden dimension, its share, dims for 90%
        for j in top_idx:
            col = W[:, j]
            sq = col ** 2
            share = (sq.max() / sq.sum()).item()
            cum = torch.cumsum(torch.sort(sq, descending=True).values, 0) / sq.sum()
            dims90 = int((cum < 0.9).sum()) + 1
            col_stats.append((col.norm().item(), int(sq.argmax()), share, dims90))

        # Residual stream: block output = input + attention output + MLP output (lines 104 to 105).
        mlp_full = block0.mlp(xm)
        resid_sum = h0 + attn_mod + mlp_full
        block_out = block0(h0)
        diff_block = (resid_sum - block_out).abs().max().item()
        assert diff_block < 1e-4

    out("c. GPT-2 small: every hidden dimension is a coefficient on a standard basis vector")
    out(f"  Sentence: {SENTENCE!r}, T = {T} tokens")
    out("  Tokens: " + " ".join(repr(s) for s in tokens))
    out("  h = wte(idx) + wpe(pos)")
    out(f"  h.shape = {fmt_shape(shape(h0))}  (B, T, C), C = {C}")
    out(f"  token {t} {tokens[t]!r}: h[0, {t}, :4] = {fmt_floats(rnd(coords[:4]))}")
    out(f"  e = torch.eye({C}); e[i] has a 1 in position i and 0 elsewhere")
    out(f"  h[0, {t}] = h[0, {t}, 0] * e[0] + h[0, {t}, 1] * e[1] + ... + h[0, {t}, {C - 1}] * e[{C - 1}]")
    out(f"  sum of the {C} scaled basis vectors equals h[0, {t}] exactly: {basis_equal}")
    out("  Dimension i is \"how much of e[i]\", the 768-dimensional version of x in x * i-hat.")
    out("")

    out(f"d. Block 0 attention, head {HEAD}: the output is a linear combination of value vectors")
    out("  q, k, v = c_attn(ln_1(h)).split(768); each head gets hs = 768 / 12 = 64 dimensions")
    out(f"  v.shape = {fmt_shape(shape(vv))}  (B, nh, T, hs)")
    out(f"  att.shape = {fmt_shape(shape(att))}  (B, nh, T, T), softmax(q @ k.T / sqrt({hs})) with a causal mask")
    out(f"  token {t} {tokens[t]!r} attends to tokens 0..{t} with weights:")
    for s in range(T):
        out(f"    {s:>2} {tokens[s]!r:<12} {weights[s].item():.{DECIMALS}f}")
    out(f"  sum of weights = {wsum:.{DECIMALS}f}; every weight above the diagonal is 0: {masked_ok}")
    out(f"  y[{t}] = sum over s of att[{t}, s] * v[s], {T} terms of 64 numbers each")
    out(f"  by hand y[{t}, :4]    = {fmt_floats(rnd(by_hand[:4]))}")
    out(f"  (att @ v)[{t}, :4]    = {fmt_floats(rnd(y_heads[0, HEAD, t, :4]))}")
    out(f"  max abs difference, term-by-term sum vs att @ v: {diff_head:.3e}")
    rank_note = "independent" if rank_v == T else f"dependent, at most {hs} can be independent in R^{hs}" if T > hs else "dependent"
    out(f"  rank of the {T} value vectors of this head: {rank_v} ({rank_note}, so the span has {rank_v} dimensions)")
    out("  Weights are >= 0 and sum to 1, so y[t] is a weighted average: it stays inside the span of v[0..t].")
    out(f"  All 12 heads, concatenated to {fmt_shape(shape(y_cat))}, then c_proj:")
    out(f"  max abs difference vs nanoGPT CausalSelfAttention.forward: {diff_attn:.3e}")
    out("")

    out("e. Block 0 MLP: c_proj's output is a linear combination of its 3072 columns")
    out("  g = gelu(c_fc(ln_2(h + attn_out)))")
    out(f"  g.shape = {fmt_shape(shape(g))}; c_proj.weight.shape = {fmt_shape(shape(W))}  [out, in]")
    out(f"  column j of c_proj.weight is a vector in R^{W.shape[0]}; token {t} uses g[0, {t}, j] as its coefficient")
    out(f"  z[{t}] = g[{t}, 0] * W[:, 0] + g[{t}, 1] * W[:, 1] + ... + g[{t}, 3071] * W[:, 3071] + c_proj.bias")
    out(f"  column sum z[{t}, :4]       = {fmt_floats(rnd(z_by_cols[:4]))}")
    out(f"  c_proj(g)[0, {t}, :4]       = {fmt_floats(rnd(z_mod[:4]))}")
    out(f"  max abs difference, column-by-column sum vs c_proj(g): {diff_cols:.3e}")
    out(f"  max abs difference vs nanoGPT MLP.forward: {diff_mlp:.3e}")
    out(f"  same sum in float64 vs the float32 loop: {diff_cols_64:.3e} (the gap is rounding)")
    out(f"  coefficients for token {t}: {n_pos} of 3072 are positive, {n_small} have |g| < 0.01")
    out("  three largest |coefficient| columns (largest entry = the hidden dimension it leans on most):")
    for j, (norm, dmax, share, dims90) in zip(top_idx, col_stats):
        out(f"    column {j:>4}: g = {acts[j].item():.{DECIMALS}f}, |W[:, {j}]| = {norm:.{DECIMALS}f},"
            f" largest entry dim {dmax} ({100 * share:.1f}% of squared length),"
            f" 90% needs {dims90} of {C} dims")
    out("  None of these columns is a single e[i]: each spreads over tens to hundreds of hidden dimensions.")
    out("  e[i] is the coordinate basis used for storage, not a promise that dimension i means one thing.")
    out("  Residual stream: block 0 output = h + attn_out + mlp_out")
    out(f"  max abs difference, the three-term sum vs nanoGPT Block.forward: {diff_block:.3e}")
    out("")
    out(f"torch {torch.__version__.split('+')[0]}, transformers {transformers.__version__}, "
        f"nanoGPT {NANOGPT_COMMIT}, gpt2 revision {GPT2_REVISION}")
    text = "\n".join(lines) + "\n"

    records += [
        {"name": "c.tokens", "type": "strings", "value": tokens},
        {"name": "c.token_ids", "type": "ints", "value": ids},
        {"name": "c.h.shape", "type": "shape", "value": shape(h0)},
        {"name": "c.h_last_first4", "type": "floats", "decimals": DECIMALS, "value": rnd(coords[:4])},
        {"name": "c.basis_equal", "type": "int", "value": int(basis_equal)},
        {"name": "d.head", "type": "int", "value": HEAD},
        {"name": "d.v.shape", "type": "shape", "value": shape(vv)},
        {"name": "d.att.shape", "type": "shape", "value": shape(att)},
        {"name": "d.weights_last", "type": "floats", "decimals": DECIMALS, "value": rnd(weights)},
        {"name": "d.weights_sum", "type": "float", "decimals": DECIMALS, "value": rnd(wsum)},
        {"name": "d.y_last_first4", "type": "floats", "decimals": DECIMALS, "value": rnd(by_hand[:4])},
        {"name": "d.rank_values", "type": "int", "value": rank_v},
        {"name": "d.max_abs_diff_head", "type": "float", "decimals": DECIMALS, "value": rnd(diff_head)},
        {"name": "d.max_abs_diff_attn", "type": "float", "decimals": DECIMALS, "value": rnd(diff_attn)},
        {"name": "e.g.shape", "type": "shape", "value": shape(g)},
        {"name": "e.c_proj.weight.shape", "type": "shape", "value": shape(W)},
        {"name": "e.z_last_first4", "type": "floats", "decimals": DECIMALS, "value": rnd(z_by_cols[:4])},
        {"name": "e.max_abs_diff_cols", "type": "float", "decimals": DECIMALS, "value": rnd(diff_cols)},
        {"name": "e.max_abs_diff_mlp", "type": "float", "decimals": DECIMALS, "value": rnd(diff_mlp)},
        {"name": "e.positive_small", "type": "ints", "value": [n_pos, n_small]},
        {"name": "e.top3_columns", "type": "ints", "value": top_idx},
        {"name": "e.top3_largest_dim", "type": "ints", "value": [c[1] for c in col_stats]},
        {"name": "e.top3_largest_share", "type": "floats", "decimals": DECIMALS, "value": rnd([c[2] for c in col_stats])},
        {"name": "e.top3_dims_for_90pct", "type": "ints", "value": [c[3] for c in col_stats]},
        {"name": "e.max_abs_diff_block", "type": "float", "decimals": DECIMALS, "value": rnd(diff_block)},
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
