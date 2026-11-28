# Matrix multiplication as composition, from 2x2 matrices to the real GPT-2 small MLP (L2 lesson code).
#
# Run from the repository root:
#
#     uv run python examples/matrix-multiplication/run.py
#
# What it does:
#   1. Composes the video's rotation and shear (3Blue1Brown, Essence of linear algebra, chapter 4)
#      and checks (M2 @ M1) @ v == M2 @ (M1 @ v); rebuilds the video's M2 @ M1 column by column.
#   2. Computes one entry of a 2x3 @ 3x2 product by hand as row i of A dot column j of B.
#   3. Shows A @ B != B @ A and (A @ B) @ C == A @ (B @ C) with exact integers.
#   4. Builds nanoGPT's GPT (vendored, unmodified, commit 3adf61e) with the Hugging Face "gpt2"
#      weights at a pinned revision, takes block 0's MLP input and writes c_fc and c_proj out as
#      plain matrix multiplications, with shapes, FLOPs and parameter counts.
#   5. Merges c_fc and c_proj into one [768, 768] matrix when the GELU is removed, and shows the
#      merge fails once the GELU is back.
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
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, GPT2LMHeadModel

GPT2_MODEL = "gpt2"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
NANOGPT_COMMIT = "3adf61e154c3fe3fca428ad6bc3818b27a3b8291"
SENTENCE = "The cat sat on the mat because it was tired"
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


def main():
    lines = []
    out = lines.append
    records = []

    def int_matrix(label, name, m, indent="    "):
        out(f"  {label}")
        lines.extend(fmt_int_matrix(m, indent))
        records.append({"name": name, "type": "ints", "value": m.tolist()})

    out("Matrix multiplication as composition, from 2x2 matrices to GPT-2 small (block 0 MLP)")
    out("")

    # ---------- a. composition ----------
    rotation = torch.tensor([[0, -1], [1, 0]], dtype=torch.long)  # 90 degrees counterclockwise
    shear = torch.tensor([[1, 1], [0, 1]], dtype=torch.long)  # i-hat fixed, j-hat pushed right
    composition = shear @ rotation
    v = torch.tensor([3, 2], dtype=torch.long)
    m1v = rotation @ v
    long_way = shear @ m1v
    one_step = composition @ v
    comp_equal = bool(torch.equal(long_way, one_step))
    assert comp_equal

    out("a. Composition: first rotate 90 degrees counterclockwise (M1), then shear (M2)")
    out("  Columns of each matrix are where i-hat and j-hat land.")
    int_matrix("M1 = rotation:", "a.M1_rotation", rotation)
    int_matrix("M2 = shear:", "a.M2_shear", shear)
    int_matrix("M2 @ M1 (applied right to left: M1 first, then M2):", "a.M2_M1", composition)
    out(f"  i-hat lands at {fmt_vec(composition[:, 0])}, j-hat lands at {fmt_vec(composition[:, 1])}")
    out(f"  v = {fmt_vec(v)}")
    out(f"  M2 @ (M1 @ v) = M2 @ {fmt_vec(m1v)} = {fmt_vec(long_way)}")
    out(f"  (M2 @ M1) @ v = {fmt_vec(one_step)}")
    out(f"  equal: {comp_equal}")
    records.append({"name": "a.v", "type": "ints", "value": v.tolist()})
    records.append({"name": "a.two_steps", "type": "ints", "value": long_way.tolist()})
    records.append({"name": "a.one_step", "type": "ints", "value": one_step.tolist()})

    # The video's second example, computed one column at a time.
    vm1 = torch.tensor([[1, -2], [1, 0]], dtype=torch.long)  # columns (1, 1) and (-2, 0)
    vm2 = torch.tensor([[0, 2], [1, 0]], dtype=torch.long)  # columns (0, 1) and (2, 0)
    col0 = vm2 @ vm1[:, 0]
    col1 = vm2 @ vm1[:, 1]
    stacked = torch.stack([col0, col1], dim=1)
    cols_equal = bool(torch.equal(stacked, vm2 @ vm1))
    assert cols_equal
    out("  Column by column, second example: M1 has columns (1, 1), (-2, 0); M2 has columns (0, 1), (2, 0)")
    out(f"    column 0 of M2 @ M1 = M2 @ {fmt_vec(vm1[:, 0])} = {fmt_vec(col0)}")
    out(f"    column 1 of M2 @ M1 = M2 @ {fmt_vec(vm1[:, 1])} = {fmt_vec(col1)}")
    int_matrix("  M2 @ M1:", "a.example2_M2_M1", vm2 @ vm1, indent="      ")
    out(f"    stacked columns equal torch's M2 @ M1: {cols_equal}")
    out("")

    # ---------- b. one element by hand ----------
    A = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)  # 2x3
    B = torch.tensor([[7, 8], [9, 10], [11, 12]], dtype=torch.long)  # 3x2
    C = A @ B
    out("b. One element by hand: C[i, j] = row i of A dot column j of B")
    int_matrix("A (2x3):", "b.A", A)
    int_matrix("B (3x2):", "b.B", B)
    by_hand = torch.zeros(2, 2, dtype=torch.long)
    for i in range(A.shape[0]):
        for j in range(B.shape[1]):
            terms = [(int(A[i, k]), int(B[k, j])) for k in range(A.shape[1])]
            total = sum(a * b for a, b in terms)
            by_hand[i, j] = total
            expr = " + ".join(f"{a}*{b}" for a, b in terms)
            out(f"  C[{i}, {j}] = {expr} = {total}")
    hand_equal = bool(torch.equal(by_hand, C))
    assert hand_equal
    int_matrix("torch A @ B (2x2):", "b.C", C)
    out(f"  by hand equals torch: {hand_equal}")
    out("")

    # ---------- c. order matters, parentheses do not ----------
    AB = shear @ rotation
    BA = rotation @ shear
    commute = bool(torch.equal(AB, BA))
    assert not commute
    out("c. Order matters, parentheses do not (A = shear, B = rotation)")
    int_matrix("A @ B (rotate first, then shear):", "c.AB", AB)
    int_matrix("B @ A (shear first, then rotate):", "c.BA", BA)
    out(f"  A @ B equals B @ A: {commute}")
    Cm = torch.tensor([[2, 0], [1, 3]], dtype=torch.long)
    left = (shear @ rotation) @ Cm
    right = shear @ (rotation @ Cm)
    assoc_equal = bool(torch.equal(left, right))
    assert assoc_equal
    int_matrix("C:", "c.C", Cm)
    int_matrix("(A @ B) @ C:", "c.AB_C", left)
    int_matrix("A @ (B @ C):", "c.A_BC", right)
    out(f"  (A @ B) @ C equals A @ (B @ C): {assoc_equal}")
    P = torch.randint(-5, 6, (4, 5), dtype=torch.long)
    Q = torch.randint(-5, 6, (5, 3), dtype=torch.long)
    R = torch.randint(-5, 6, (3, 2), dtype=torch.long)
    assoc_rand = bool(torch.equal((P @ Q) @ R, P @ (Q @ R)))
    assert assoc_rand
    out("  Same check on seeded random integer matrices P [4, 5], Q [5, 3], R [3, 2]:")
    out(f"    (P @ Q) @ R equals P @ (Q @ R): {assoc_rand}, result shape {fmt_shape(shape(P @ Q @ R))}")
    records.append({"name": "c.AB_equals_BA", "type": "int", "value": int(commute)})
    records.append({"name": "c.assoc_equal", "type": "int", "value": int(assoc_equal)})
    records.append({"name": "c.random_PQR", "type": "ints", "value": ((P @ Q) @ R).tolist()})
    out("")

    # ---------- d. GPT-2 small, block 0 MLP ----------
    nanogpt = load_nanogpt()
    model = build_gpt2_small(nanogpt)
    tokenizer = AutoTokenizer.from_pretrained(GPT2_MODEL, revision=GPT2_REVISION)
    ids = tokenizer.encode(SENTENCE)
    tokens = [tokenizer.decode([i]) for i in ids]
    T = len(ids)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    block0 = model.transformer.h[0]
    c_fc, c_proj = block0.mlp.c_fc, block0.mlp.c_proj

    with torch.no_grad():
        # GPT.forward (model.py lines 174 to 179), then Block.forward (lines 103 to 106) up to ln_2.
        pos = torch.arange(0, T, dtype=torch.long, device=device)
        h = model.transformer.wte(idx) + model.transformer.wpe(pos)
        h = h + block0.attn(block0.ln_1(h))
        x = block0.ln_2(h)  # the MLP input

        W_fc, b_fc = c_fc.weight, c_fc.bias  # nn.Linear stores [out, in] = [3072, 768]
        W_proj, b_proj = c_proj.weight, c_proj.bias  # [768, 3072]
        y = x @ W_fc.T + b_fc  # c_fc written out, model.py line 88
        y_mod = c_fc(x)
        g = block0.mlp.gelu(y)  # model.py line 89
        z = g @ W_proj.T + b_proj  # c_proj written out, model.py line 90
        z_mod = c_proj(g)
        mlp_mod = block0.mlp(x)  # nanoGPT's own MLP.forward
        diff_fc = (y - y_mod).abs().max().item()
        diff_proj = (z - z_mod).abs().max().item()
        diff_mlp = (z - mlp_mod).abs().max().item()
        assert diff_fc < 1e-4 and diff_proj < 1e-4 and diff_mlp < 1e-4

        # ---------- e. c_fc then c_proj without GELU = one matrix ----------
        W_comb = W_proj @ W_fc  # [768, 3072] @ [3072, 768] = [768, 768], c_fc on the right (applied first)
        b_comb = W_proj @ b_fc + b_proj
        two_linear = c_proj(c_fc(x))
        one_linear = x @ W_comb.T + b_comb
        diff_merge = (two_linear - one_linear).abs().max().item()
        scale_merge = two_linear.abs().max().item()
        diff_gelu = (mlp_mod - one_linear).abs().max().item()
        # Same merge in float64: the float32 gap above is rounding, not a different function.
        x64, Wf64, bf64 = x.double(), W_fc.double(), b_fc.double()
        Wp64, bp64 = W_proj.double(), b_proj.double()
        two_64 = (x64 @ Wf64.T + bf64) @ Wp64.T + bp64
        one_64 = x64 @ (Wp64 @ Wf64).T + (Wp64 @ bf64 + bp64)
        diff_merge_64 = (two_64 - one_64).abs().max().item()
        scale_mlp = mlp_mod.abs().max().item()

    n_in, n_hidden = W_fc.shape[1], W_fc.shape[0]
    flops_fc = 2 * T * n_in * n_hidden
    flops_proj = 2 * T * n_hidden * n_in
    flops_comb = 2 * T * n_in * n_in
    p_wfc, p_bfc = W_fc.numel(), b_fc.numel()
    p_wproj, p_bproj = W_proj.numel(), b_proj.numel()
    p_comb = W_comb.numel()

    out("d. GPT-2 small, block 0 MLP: c_fc and c_proj are matrix multiplications")
    out(f"  Sentence: {SENTENCE!r}, T = {T} tokens")
    out("  Tokens: " + " ".join(repr(t) for t in tokens))
    out("  h = wte(idx) + wpe(pos); h = h + attn(ln_1(h)); x = ln_2(h)")
    out(f"  x.shape = {fmt_shape(shape(x))}  (B, T, C)")
    out(f"  c_fc.weight.shape = {fmt_shape(shape(W_fc))}  nn.Linear stores [out, in]")
    out(f"  W = c_fc.weight.T, W.shape = {fmt_shape(shape(W_fc.T))}  [in, out]")
    out("  y = x @ W + b = x @ c_fc.weight.T + c_fc.bias")
    out(f"  y.shape = {fmt_shape(shape(y))}")
    out(f"  y[0, 0, :4]       = {fmt_floats(rnd(y[0, 0, :4]))}")
    out(f"  c_fc(x)[0, 0, :4] = {fmt_floats(rnd(y_mod[0, 0, :4]))}")
    out(f"  max abs difference, x @ c_fc.weight.T + c_fc.bias vs c_fc(x): {diff_fc:.3e}")
    out("  g = gelu(y); z = g @ c_proj.weight.T + c_proj.bias")
    out(f"  c_proj.weight.shape = {fmt_shape(shape(W_proj))}, so W.shape = {fmt_shape(shape(W_proj.T))}")
    out(f"  z.shape = {fmt_shape(shape(z))}  back to the residual width")
    out(f"  max abs difference, g @ c_proj.weight.T + c_proj.bias vs c_proj(g): {diff_proj:.3e}")
    out(f"  max abs difference, written-out MLP vs nanoGPT MLP.forward: {diff_mlp:.3e}")
    out("  FLOPs (2 x T x in x out, one multiply and one add per weight per token):")
    out(f"    c_fc:   2 x {T} x {n_in} x {n_hidden} = {fmt_int(flops_fc)}")
    out(f"    c_proj: 2 x {T} x {n_hidden} x {n_in} = {fmt_int(flops_proj)}")
    out(f"    total:  {fmt_int(flops_fc + flops_proj)}")
    out("  Parameters:")
    out(f"    c_fc.weight   {fmt_int(p_wfc):>9}   c_fc.bias   {fmt_int(p_bfc):>5}")
    out(f"    c_proj.weight {fmt_int(p_wproj):>9}   c_proj.bias {fmt_int(p_bproj):>5}")
    out(f"    both weights  {fmt_int(p_wfc + p_wproj):>9}")
    out("  Row form x @ c_fc.weight.T is the video's column form c_fc.weight @ v, applied to every token at once.")
    out("")

    out("e. The same two layers as a composition (GELU removed)")
    out("  c_proj(c_fc(x)) = x @ (c_proj.weight @ c_fc.weight).T + (c_proj.weight @ c_fc.bias + c_proj.bias)")
    out(f"  combined matrix c_proj.weight @ c_fc.weight: shape {fmt_shape(shape(W_comb))}, "
        f"{fmt_int(p_comb)} parameters")
    out(f"  combined bias shape {fmt_shape(shape(b_comb))}")
    out(f"  max abs difference, two matmuls vs one combined matmul: {diff_merge:.3e} "
        f"(largest output magnitude {scale_merge:.{DECIMALS}f})")
    out(f"  same comparison in float64: {diff_merge_64:.3e} (the float32 gap is rounding)")
    out(f"  FLOPs for the combined matmul: 2 x {T} x {n_in} x {n_in} = {fmt_int(flops_comb)}")
    out(f"  with the GELU back: max abs difference, MLP(x) vs combined matmul: {diff_gelu:.{DECIMALS}f} "
        f"(largest output magnitude {scale_mlp:.{DECIMALS}f})")
    out("  With the GELU nonlinearity between them, c_fc and c_proj can no longer be merged into one matrix;")
    out("  without it the 3072-wide layer would collapse into a single 768 x 768 linear map.")
    out("")
    out(f"torch {torch.__version__.split('+')[0]}, transformers {transformers.__version__}, "
        f"nanoGPT {NANOGPT_COMMIT}, gpt2 revision {GPT2_REVISION}")
    text = "\n".join(lines) + "\n"

    records += [
        {"name": "d.tokens", "type": "strings", "value": tokens},
        {"name": "d.token_ids", "type": "ints", "value": ids},
        {"name": "d.x.shape", "type": "shape", "value": shape(x)},
        {"name": "d.c_fc.weight.shape", "type": "shape", "value": shape(W_fc)},
        {"name": "d.c_fc.W.shape", "type": "shape", "value": shape(W_fc.T)},
        {"name": "d.y.shape", "type": "shape", "value": shape(y)},
        {"name": "d.y_first4", "type": "floats", "decimals": DECIMALS, "value": rnd(y[0, 0, :4])},
        {"name": "d.c_proj.weight.shape", "type": "shape", "value": shape(W_proj)},
        {"name": "d.z.shape", "type": "shape", "value": shape(z)},
        {"name": "d.max_abs_diff_c_fc", "type": "float", "decimals": DECIMALS, "value": rnd(diff_fc)},
        {"name": "d.max_abs_diff_c_proj", "type": "float", "decimals": DECIMALS, "value": rnd(diff_proj)},
        {"name": "d.max_abs_diff_mlp", "type": "float", "decimals": DECIMALS, "value": rnd(diff_mlp)},
        {"name": "d.flops_c_fc", "type": "int", "value": flops_fc},
        {"name": "d.flops_c_proj", "type": "int", "value": flops_proj},
        {"name": "d.params", "type": "ints", "value": [p_wfc, p_bfc, p_wproj, p_bproj]},
        {"name": "e.W_comb.shape", "type": "shape", "value": shape(W_comb)},
        {"name": "e.b_comb.shape", "type": "shape", "value": shape(b_comb)},
        {"name": "e.params_comb", "type": "int", "value": p_comb},
        {"name": "e.flops_comb", "type": "int", "value": flops_comb},
        {"name": "e.max_abs_diff_merge", "type": "float", "decimals": DECIMALS, "value": rnd(diff_merge)},
        {"name": "e.max_abs_diff_merge_float64", "type": "float", "decimals": DECIMALS, "value": rnd(diff_merge_64)},
        {"name": "e.max_abs_diff_with_gelu", "type": "float", "decimals": DECIMALS, "value": rnd(diff_gelu)},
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
