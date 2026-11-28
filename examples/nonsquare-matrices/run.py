# Nonsquare matrices as transformations between dimensions, from the video's 3 x 2 matrix to the
# nonsquare weight matrices of GPT-2 small (L2 lesson code).
#
# Run from the repository root:
#
#     uv run python examples/nonsquare-matrices/run.py
#
# What it does:
#   1. Builds the video's 3 x 2 matrix (3Blue1Brown, Essence of linear algebra, chapter 8), maps a
#      2D vector into 3D, and checks that every output lies on one plane through the origin.
#   2. Repeats the shape reading for the video's 2 x 3 and 1 x 2 matrices, shows a shape mismatch,
#      and composes 2D -> 3D -> 2D and 3D -> 2D -> 3D.
#   3. Shows that nn.Linear stores its weight as [out, in], the same rows-are-outputs layout as the
#      video, while Hugging Face's GPT-2 stores the same matrices transposed as [in, out].
#   4. Builds nanoGPT's GPT (vendored, unmodified, commit 3adf61e) with the Hugging Face "gpt2"
#      weights at a pinned revision and lists the weight of every linear layer with its shape and
#      parameter count: c_attn 768 -> 2304, c_fc 768 -> 3072, c_proj 3072 -> 768, lm_head 768 -> 50257.
#   5. Runs one sentence through the model, prints the shape after each nonsquare matrix, and maps
#      the last 768-dim hidden state to 50257 logits by hand.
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
TOP_K = 5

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
    Also returns the Hugging Face storage shapes of block 0's four transposed weights.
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
    hf_shapes = {}
    for k in sd_keys_hf:
        if any(k.endswith(w) for w in transposed):
            # Hugging Face stores these as Conv1D (in, out); nanoGPT uses nn.Linear (out, in).
            assert sd_hf[k].shape[::-1] == sd[k].shape
            if k.startswith("transformer.h.0."):
                hf_shapes[k[len("transformer.h.0."):]] = list(sd_hf[k].shape)
            with torch.no_grad():
                sd[k].copy_(sd_hf[k].t())
        else:
            assert sd_hf[k].shape == sd[k].shape
            with torch.no_grad():
                sd[k].copy_(sd_hf[k])
    hf_c_fc = sd_hf["transformer.h.0.mlp.c_fc.weight"].clone()
    del model_hf, sd_hf
    model.to(device)
    model.eval()
    return model, hf_shapes, hf_c_fc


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


def fmt_int(n):
    return f"{n:,}"


def rank(m):
    return int(torch.linalg.matrix_rank(m.to(torch.float64)))


def main():
    lines = []
    out = lines.append
    records = []

    def int_matrix(label, name, m, indent="    "):
        out(f"  {label}")
        lines.extend(fmt_int_matrix(m, indent))
        records.append({"name": name, "type": "ints", "value": m.tolist()})

    def rec(name, kind, value, **extra):
        records.append({"name": name, "type": kind, "value": value, **extra})

    out("Nonsquare matrices: transformations between dimensions, from a 3 x 2 matrix to GPT-2 small")
    out("")

    # ---------- a. the video's 3 x 2 matrix: 2D -> 3D ----------
    M = torch.tensor([[2, 0], [-1, 1], [-2, 1]], dtype=torch.long)
    v = torch.tensor([3, 2], dtype=torch.long)
    Mv = M @ v
    by_columns = v[0] * M[:, 0] + v[1] * M[:, 1]
    assert torch.equal(Mv, by_columns)
    rank_M = rank(M)
    normal = torch.linalg.cross(M[:, 0], M[:, 1])  # perpendicular to both columns
    V = torch.randint(-9, 10, (2, 1000), dtype=torch.long)  # 1000 seeded random 2D inputs
    on_plane = bool(torch.all(normal @ (M @ V) == 0))
    assert on_plane and int(normal @ Mv) == 0

    out("a. The video's 3 x 2 matrix: two columns in, three rows out")
    int_matrix("M:", "a.M", M)
    out(f"  M.shape = {fmt_shape(shape(M))}  (rows = output dims, columns = input dims)")
    out(f"  column 0: i-hat lands at {fmt_vec(M[:, 0])}; column 1: j-hat lands at {fmt_vec(M[:, 1])}")
    out(f"  v = {fmt_vec(v)}, v.shape = {fmt_shape(shape(v))}")
    out(f"  M @ v = {int(v[0])} * {fmt_vec(M[:, 0])} + {int(v[1])} * {fmt_vec(M[:, 1])} = {fmt_vec(Mv)}, "
        f"shape {fmt_shape(shape(Mv))}")
    out(f"  rank(M) = {rank_M} = number of input dims, so M is full rank")
    out(f"  normal to the column space: column 0 x column 1 = {fmt_vec(normal)}")
    out(f"  normal . (M @ v) = {int(normal @ Mv)}")
    out(f"  normal . (M @ u) == 0 for 1000 seeded random 2D inputs u: {on_plane}")
    out("  Every output lands on one 2D plane through the origin of 3D space (the column space).")
    out("")
    rec("a.M.shape", "shape", shape(M))
    rec("a.v", "ints", v.tolist())
    rec("a.Mv", "ints", Mv.tolist())
    rec("a.rank_M", "int", rank_M)
    rec("a.normal", "ints", normal.tolist())
    rec("a.on_plane", "int", int(on_plane))

    # ---------- b. the other shapes in the video ----------
    A = torch.tensor([[3, 1, 4], [1, 5, 9]], dtype=torch.long)  # 2 x 3: 3D -> 2D
    u = torch.tensor([1, 1, 1], dtype=torch.long)
    Au = A @ u
    L = torch.tensor([[1, 2]], dtype=torch.long)  # 1 x 2: 2D -> number line
    Lv = L @ v
    dot = int(torch.dot(L[0], v))
    assert int(Lv[0]) == dot
    mismatch = False
    try:
        M @ u  # [3, 2] @ [3]: inner sizes 2 and 3 differ
    except RuntimeError:
        mismatch = True
    assert mismatch
    AM = A @ M  # 2D -> 3D -> 2D
    MA = M @ A  # 3D -> 2D -> 3D
    rank_AM, rank_MA = rank(AM), rank(MA)
    assert rank_MA == 2

    out("b. Other shapes from the video: the shape alone says which spaces are connected")
    int_matrix("A (2 x 3, three basis vectors land in 2D):", "b.A", A)
    out(f"  A.shape = {fmt_shape(shape(A))}: 3D -> 2D; A @ {fmt_vec(u)} = {fmt_vec(Au)}, "
        f"shape {fmt_shape(shape(u))} -> {fmt_shape(shape(Au))}")
    int_matrix("L (1 x 2, two basis vectors land on the number line):", "b.L", L)
    out(f"  L.shape = {fmt_shape(shape(L))}: 2D -> 1D; L @ {fmt_vec(v)} = {fmt_vec(Lv)}, "
        f"shape {fmt_shape(shape(v))} -> {fmt_shape(shape(Lv))}")
    out(f"  the same number as the dot product (1, 2) . {fmt_vec(v)} = {dot}")
    out(f"  M @ {fmt_vec(u)}: [3, 2] needs a 2D input, got [3]; RuntimeError raised: {mismatch}")
    out("  Composition reads right to left; the inner sizes must agree:")
    int_matrix("A @ M: [2, 3] @ [3, 2] = [2, 2], 2D -> 3D -> 2D:", "b.AM", AM, indent="      ")
    out(f"    rank(A @ M) = {rank_AM}")
    int_matrix("M @ A: [3, 2] @ [2, 3] = [3, 3], 3D -> 2D -> 3D:", "b.MA", MA, indent="      ")
    out(f"    rank(M @ A) = {rank_MA}: a square 3 x 3 matrix that cannot be full rank,")
    out("    because every vector passed through 2D on the way.")
    out("")
    rec("b.A.shape", "shape", shape(A))
    rec("b.Au", "ints", Au.tolist())
    rec("b.L.shape", "shape", shape(L))
    rec("b.Lv", "ints", Lv.tolist())
    rec("b.mismatch_raised", "int", int(mismatch))
    rec("b.AM.shape", "shape", shape(AM))
    rec("b.MA.shape", "shape", shape(MA))
    rec("b.rank_AM", "int", rank_AM)
    rec("b.rank_MA", "int", rank_MA)

    # ---------- c. the same layout in PyTorch ----------
    lin = torch.nn.Linear(2, 3)  # in_features = 2, out_features = 3
    with torch.no_grad():
        lin.weight.copy_(M.to(torch.float32))
        lin.bias.zero_()
    X = torch.tensor([[3, 2], [1, 0], [0, 1], [1, 1]], dtype=torch.float32)  # 4 row vectors
    with torch.no_grad():
        Y = lin(X)
    Y_rows = torch.stack([M.to(torch.float32) @ x for x in X])
    rows_equal = bool(torch.equal(Y, Y_rows))
    assert rows_equal
    Yi = Y.to(torch.long)

    out("c. The same layout in PyTorch: nn.Linear(in_features=2, out_features=3)")
    out(f"  weight.shape = {fmt_shape(shape(lin.weight))}  [out, in], the video's rows-out, columns-in layout")
    out("  weight set to M, bias set to 0; y = x @ weight.T + bias, one row per input vector")
    out(f"  x.shape = {fmt_shape(shape(X))} (4 vectors of 2 dims) -> y.shape = {fmt_shape(shape(Y))}")
    for i in range(X.shape[0]):
        out(f"    {fmt_vec(X[i].to(torch.long))} -> {fmt_vec(Yi[i])}")
    out(f"  Row i of y equals M @ (row i of x): {rows_equal}")
    out("")
    rec("c.weight.shape", "shape", shape(lin.weight))
    rec("c.y.shape", "shape", shape(Y))
    rec("c.y", "ints", Yi.tolist())

    # ---------- d. GPT-2 small: the linear-layer weights ----------
    nanogpt = load_nanogpt()
    model, hf_shapes, hf_c_fc = build_gpt2_small(nanogpt)
    block0 = model.transformer.h[0]
    n_layer = len(model.transformer.h)
    layers = [
        ("attn.c_attn", block0.attn.c_attn),
        ("attn.c_proj", block0.attn.c_proj),
        ("mlp.c_fc", block0.mlp.c_fc),
        ("mlp.c_proj", block0.mlp.c_proj),
        ("lm_head", model.lm_head),
    ]
    c_fc_same = bool(torch.equal(hf_c_fc.t(), block0.mlp.c_fc.weight))
    assert c_fc_same

    out("d. GPT-2 small (nanoGPT, Hugging Face weights): the weight matrices and their shapes")
    out("  name          nn.Linear weight [out, in]   maps            weight params   bias params  square")
    per_block_nonsquare = 0
    for name, layer in layers:
        w = layer.weight
        n_out, n_in = w.shape
        bias = 0 if layer.bias is None else layer.bias.numel()
        square = n_out == n_in
        if not square and name != "lm_head":
            per_block_nonsquare += w.numel()
        out(f"  {name:<13} {fmt_shape(shape(w)):<28} {n_in:>4} -> {n_out:<6} {fmt_int(w.numel()):>13} "
            f"{fmt_int(bias):>13}  {'yes' if square else 'no'}")
        rec(f"d.{name}.weight.shape", "shape", shape(w))
        rec(f"d.{name}.params", "ints", [w.numel(), bias])
    out("  c_attn holds the query, key and value projections side by side: 2304 = 3 x 768.")
    out("  attn.c_proj is the only square weight in a block; it is listed for contrast.")
    out("  Hugging Face stores the block weights as Conv1D [in, out], transposed:")
    for name in ["attn.c_attn", "mlp.c_fc", "mlp.c_proj"]:
        out(f"    {name + '.weight':<20} Hugging Face {fmt_shape(hf_shapes[name + '.weight']):<13} "
            f"nanoGPT {fmt_shape(shape(dict(layers)[name].weight))}")
        rec(f"d.hf.{name}.weight.shape", "shape", hf_shapes[name + ".weight"])
    out(f"  Hugging Face c_fc.weight.T equals nanoGPT c_fc.weight: {c_fc_same}")
    out("  So a \"[768, 3072] matrix\" is the [in, out] form used in x @ W; nn.Linear keeps it as [3072, 768].")

    tied = model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr()
    assert tied
    n_lm = model.lm_head.weight.numel()
    n_total = sum(p.numel() for p in model.parameters())
    n_nonsquare = n_layer * per_block_nonsquare + n_lm
    share = round(100.0 * n_nonsquare / n_total, 1)
    c_fc_params = block0.mlp.c_fc.weight.numel()
    out(f"  lm_head.weight is the token embedding wte.weight (weight tying, model.py line 138): {tied}")
    out(f"  nonsquare weights per block (c_attn + c_fc + mlp.c_proj): {fmt_int(per_block_nonsquare)}")
    out(f"  x {n_layer} blocks + lm_head: {fmt_int(n_layer * per_block_nonsquare)} + {fmt_int(n_lm)} = "
        f"{fmt_int(n_nonsquare)}")
    out(f"  all parameters (tied matrix counted once): {fmt_int(n_total)}, nonsquare share {share}%")
    out(f"  memory of one c_fc.weight: {fmt_int(c_fc_params)} params x 4 bytes (FP32) = "
        f"{fmt_int(c_fc_params * 4)} bytes; x 2 bytes (FP16) = {fmt_int(c_fc_params * 2)} bytes")
    out("")
    rec("d.hf_c_fc_T_equals_nanogpt", "int", int(c_fc_same))
    rec("d.lm_head_tied_to_wte", "int", int(tied))
    rec("d.per_block_nonsquare_params", "int", per_block_nonsquare)
    rec("d.nonsquare_params", "int", n_nonsquare)
    rec("d.total_params", "int", n_total)
    rec("d.c_fc_bytes", "ints", [c_fc_params * 4, c_fc_params * 2])

    # ---------- e. one sentence through the model ----------
    tokenizer = AutoTokenizer.from_pretrained(GPT2_MODEL, revision=GPT2_REVISION)
    ids = tokenizer.encode(SENTENCE)
    tokens = [tokenizer.decode([i]) for i in ids]
    T = len(ids)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    n_embd = model.config.n_embd
    n_head = model.config.n_head

    with torch.no_grad():
        # GPT.forward (model.py lines 174 to 179), then Block.forward (lines 103 to 106) for block 0.
        pos = torch.arange(0, T, dtype=torch.long, device=device)
        h = model.transformer.wte(idx) + model.transformer.wpe(pos)
        h_in = h
        qkv = block0.attn.c_attn(block0.ln_1(h))  # model.py line 56
        q, k, val = qkv.split(n_embd, dim=2)
        h = h + block0.attn(block0.ln_1(h))
        up = block0.mlp.c_fc(block0.ln_2(h))  # model.py line 88
        down = block0.mlp.c_proj(block0.mlp.gelu(up))  # model.py lines 89 to 90
        h = h + block0.mlp(block0.ln_2(h))
        h_block0 = h
        for block in model.transformer.h[1:]:
            h = block(h)
        h = model.transformer.ln_f(h)  # model.py line 182
        h_last = h[0, -1]  # the last token's hidden state
        W_vocab = model.lm_head.weight  # [50257, 768]
        logits = h_last @ W_vocab.T  # written out: 768 dims -> 50257 logits
        logits_model, _ = model(idx)  # nanoGPT forward: lm_head on the last position only, line 190
        diff = (logits - logits_model[0, -1]).abs().max().item()
        assert diff < 1e-4
        top_vals, top_ids = torch.topk(logits, TOP_K)
        top_tokens = [tokenizer.decode([int(i)]) for i in top_ids]
        top1 = int(top_ids[0])
        dot_top1 = torch.dot(h_last, model.transformer.wte.weight[top1])
        diff_dot = abs(float(dot_top1) - float(logits[top1]))
        assert diff_dot < 1e-4

    out("e. One sentence through GPT-2 small: the shape after each nonsquare matrix")
    out(f"  Sentence: {SENTENCE!r}, T = {T} tokens")
    out("  Tokens: " + " ".join(repr(t) for t in tokens))
    def row(label, t, note=""):
        out(f"  {label:<50} {fmt_shape(shape(t))}{note}")

    row("h = wte(idx) + wpe(pos)", h_in)
    row("block 0 c_attn(ln_1(h)): 768 -> 2304", qkv)
    row("  split into q, k, v", q, f" each ({n_head} heads x {n_embd // n_head} dims)")
    row("block 0 c_fc(ln_2(h)): 768 -> 3072", up)
    row("block 0 c_proj(gelu(.)): 3072 -> 768", down)
    row("after block 0 (residual stream)", h_block0)
    row(f"after all {n_layer} blocks and ln_f", h)
    row("last token hidden state h_last", h_last)
    row("lm_head.weight", W_vocab)
    row("logits = h_last @ lm_head.weight.T: 768 -> 50257", logits)
    row("nanoGPT model(idx) logits", logits_model)
    out(f"  max abs difference, written out vs model(idx): {diff:.3e}")
    out(f"  top {TOP_K} next tokens after {tokens[-1]!r}:")
    for i in range(TOP_K):
        out(f"    {top_tokens[i]!r:<12} id {int(top_ids[i]):>5}  logit {float(top_vals[i]):.{DECIMALS}f}")
    out(f"  logit of {top_tokens[0]!r} = h_last . wte[{top1}] = {float(dot_top1):.{DECIMALS}f} "
        f"(difference {diff_dot:.3e})")
    out("  Each of the 50257 logits is one row of lm_head.weight dotted with h_last.")
    out("")
    out(f"torch {torch.__version__.split('+')[0]}, transformers {transformers.__version__}, "
        f"nanoGPT {NANOGPT_COMMIT}, gpt2 revision {GPT2_REVISION}")
    text = "\n".join(lines) + "\n"

    records += [
        {"name": "e.tokens", "type": "strings", "value": tokens},
        {"name": "e.token_ids", "type": "ints", "value": ids},
        {"name": "e.h_embed.shape", "type": "shape", "value": shape(h_in)},
        {"name": "e.c_attn_out.shape", "type": "shape", "value": shape(qkv)},
        {"name": "e.q.shape", "type": "shape", "value": shape(q)},
        {"name": "e.c_fc_out.shape", "type": "shape", "value": shape(up)},
        {"name": "e.c_proj_out.shape", "type": "shape", "value": shape(down)},
        {"name": "e.h_final.shape", "type": "shape", "value": shape(h)},
        {"name": "e.h_last.shape", "type": "shape", "value": shape(h_last)},
        {"name": "e.logits.shape", "type": "shape", "value": shape(logits)},
        {"name": "e.logits_model.shape", "type": "shape", "value": shape(logits_model)},
        {"name": "e.max_abs_diff_logits", "type": "float", "decimals": DECIMALS, "value": rnd(diff)},
        {"name": "e.top_ids", "type": "ints", "value": [int(i) for i in top_ids]},
        {"name": "e.top_tokens", "type": "strings", "value": top_tokens},
        {"name": "e.top_logits", "type": "floats", "decimals": DECIMALS, "value": rnd(top_vals)},
        {"name": "e.dot_top1", "type": "float", "decimals": DECIMALS, "value": rnd(dot_top1)},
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

    (HERE / "output.txt").write_text(text, encoding="utf-8")  # SENTENCE may be non-ASCII
    (HERE / "output.json").write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
    print(text, end="")


if __name__ == "__main__":
    main()
