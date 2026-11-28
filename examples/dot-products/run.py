# Dot products, from two arrows on a grid to attention scores and logits in GPT-2 small
# (L2 lesson code).
#
# Run from the repository root:
#
#     uv run python examples/dot-products/run.py
#
# What it does:
#   1. Two 2D vectors v = (4, 1) and w = (2, -1): the dot product as "multiply pairs and add",
#      as |v| |w| cos(theta) with the angle measured independently, and as a projection length
#      times a length (in both orders). Also the sign of the dot product for three directions.
#   2. Builds nanoGPT's GPT (vendored, unmodified, commit 3adf61e) with the GPT-2 small config
#      and the Hugging Face "gpt2" weights at a pinned revision (Conv1D weights transposed, as
#      in nanoGPT's GPT.from_pretrained). In layer 0, head 0 it computes the raw attention
#      scores q . k with an explicit multiply-and-sum loop and checks them against q @ k.T and
#      against the attention matrix the module itself produces.
#   3. Cosine similarity between a few token embeddings (rows of wte), and the nearest
#      neighbours of " cat" among all 50257 embeddings.
#   4. Logits are dot products: the final hidden state times every row of wte gives the same
#      numbers as lm_head (GPT-2 ties the two weights). Prints the top 5 next tokens.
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
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, GPT2LMHeadModel

GPT2_MODEL = "gpt2"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
NANOGPT_COMMIT = "3adf61e154c3fe3fca428ad6bc3818b27a3b8291"
SENTENCE = "The cat sat on the mat because it was tired"
QUERY_TOKEN = " it"
KEY_TOKEN = " cat"
PREDICT_AFTER = " the"  # first occurrence: the prefix "The cat sat on the"
EMBED_WORDS = [" cat", " dog", " kitten", " car", " truck", " banana"]
TOP_K = 5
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


def use_explicit_attention(attn, block_size):
    """Turn off the flash path and register the causal mask like model.py lines 46 to 50."""
    attn.flash = False
    if not hasattr(attn, "bias"):
        attn.register_buffer(
            "bias",
            torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size),
        )


def dot_by_hand(a, b):
    """Pair up the coordinates, multiply each pair, add the products. No matmul, no torch.dot."""
    assert a.shape == b.shape and a.dim() == 1
    total = 0.0
    for i in range(a.shape[0]):
        total += float(a[i]) * float(b[i])
    return total


def rnd(t, decimals=DECIMALS):
    """Round a tensor (or float) and return plain Python floats (no negative zero)."""
    if isinstance(t, torch.Tensor):
        t = t.tolist()
    if isinstance(t, list):
        return [rnd(v, decimals) for v in t]
    return round(float(t), decimals) + 0.0


def shape(t):
    return list(t.shape)


def fmt_shape(s):
    return "[" + ", ".join(str(n) for n in s) + "]"


def f4(x):
    return f"{rnd(x):.{DECIMALS}f}"


def main():
    records = []

    def rec(name, kind, value, decimals=None):
        r = {"name": name, "type": kind, "value": value}
        if decimals is not None:
            r["decimals"] = decimals
        records.append(r)

    lines = []
    out = lines.append

    # ---------------------------------------------------------------- 1. two 2D vectors
    v = torch.tensor([4.0, 1.0], dtype=torch.float64)
    w = torch.tensor([2.0, -1.0], dtype=torch.float64)
    dot_vw = dot_by_hand(v, w)
    len_v = math.sqrt(dot_by_hand(v, v))
    len_w = math.sqrt(dot_by_hand(w, w))
    # Angle measured from the directions alone (atan2), so the cosine is not derived from the dot.
    theta = math.atan2(float(v[1]), float(v[0])) - math.atan2(float(w[1]), float(w[0]))
    theta_deg = math.degrees(abs(theta))
    cos_theta = math.cos(theta)
    geometric = len_v * len_w * cos_theta
    # Projections measured geometrically from the angle, not from the dot product.
    proj_w_on_v = len_w * cos_theta  # signed length of w's shadow on the line through v
    proj_vec = proj_w_on_v * (v / len_v)  # the shadow itself, a vector along v
    proj_v_on_w = len_v * cos_theta  # signed length of v's shadow on the line through w
    perp = torch.tensor([-1.0, 4.0], dtype=torch.float64)
    opp = torch.tensor([-3.0, -2.0], dtype=torch.float64)
    sign_cases = [
        ("w  = (2, -1)", dot_vw, "positive: roughly the same direction"),
        ("p  = (-1, 4)", dot_by_hand(v, perp), "zero: perpendicular"),
        ("o  = (-3, -2)", dot_by_hand(v, opp), "negative: roughly opposite directions"),
    ]

    out("Dot products: two arrows, then GPT-2 small (nanoGPT, explicit attention path)")
    out("")
    out("1. Two vectors in 2D: v = (4, 1), w = (2, -1)")
    out(f"  multiply pairs and add:           4*2 + 1*(-1) = {dot_vw:.{DECIMALS}f}")
    out(f"  lengths:                          |v| = sqrt(17) = {f4(len_v)}, |w| = sqrt(5) = {f4(len_w)}")
    out(f"  angle between them (from atan2):  theta = {theta_deg:.2f} degrees, cos(theta) = {f4(cos_theta)}")
    out(f"  |v| * |w| * cos(theta)          = {f4(geometric)}")
    out(f"  projection of w onto v:           signed length |w| cos(theta) = {f4(proj_w_on_v)}, "
        f"vector = ({f4(proj_vec[0])}, {f4(proj_vec[1])})")
    out(f"  (length of w's projection) * |v| = {f4(proj_w_on_v * len_v)}")
    out(f"  (length of v's projection) * |w| = {f4(proj_v_on_w * len_w)}   (same number, either order)")
    out("  sign of v . x for three choices of x:")
    for label, value, meaning in sign_cases:
        out(f"    v . {label:<14} = {value:5.1f}   {meaning}")
    out("")

    rec("vec2d.dot", "float", rnd(dot_vw), DECIMALS)
    rec("vec2d.len_v", "float", rnd(len_v), DECIMALS)
    rec("vec2d.len_w", "float", rnd(len_w), DECIMALS)
    rec("vec2d.theta_deg", "float", rnd(theta_deg, 2), 2)
    rec("vec2d.cos_theta", "float", rnd(cos_theta), DECIMALS)
    rec("vec2d.geometric", "float", rnd(geometric), DECIMALS)
    rec("vec2d.proj_w_on_v", "float", rnd(proj_w_on_v), DECIMALS)
    rec("vec2d.proj_vec", "floats", rnd(proj_vec), DECIMALS)
    rec("vec2d.sign_cases", "floats", rnd([c[1] for c in sign_cases]), DECIMALS)

    # ---------------------------------------------------------------- GPT-2 small
    nanogpt = load_nanogpt()
    model = build_gpt2_small(nanogpt)
    block_size = model.config.block_size
    for block in model.transformer.h:
        use_explicit_attention(block.attn, block_size)

    tokenizer = AutoTokenizer.from_pretrained(GPT2_MODEL, revision=GPT2_REVISION)
    ids = tokenizer.encode(SENTENCE)
    tokens = [tokenizer.decode([i]) for i in ids]
    T = len(ids)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    q_pos = tokens.index(QUERY_TOKEN)
    k_pos = tokens.index(KEY_TOKEN)
    pred_pos = tokens.index(PREDICT_AFTER)

    captured = {}

    def keep(name):
        def hook(_module, _inputs, output):
            captured[name] = output.detach().clone()
        return hook

    block0 = model.transformer.h[0]
    handles = [
        # attn_dropout (model.py line 70) receives the post-softmax attention matrix.
        block0.attn.attn_dropout.register_forward_hook(keep("att_l0")),
        # ln_f (model.py line 182) outputs the final hidden state of every position.
        model.transformer.ln_f.register_forward_hook(keep("h_final")),
    ]

    with torch.no_grad():
        # Block 0 input, as in GPT.forward (model.py lines 174 to 179) and Block.forward.
        pos = torch.arange(0, T, dtype=torch.long, device=device)
        x = block0.ln_1(model.transformer.wte(idx) + model.transformer.wpe(pos))
        B, _, C = x.size()
        nh = block0.attn.n_head
        hs = C // nh
        q, k, _v = block0.attn.c_attn(x).split(C, dim=2)  # model.py line 56
        q = q.view(B, T, nh, hs).transpose(1, 2)  # line 58, (B, nh, T, hs)
        k = k.view(B, T, nh, hs).transpose(1, 2)  # line 57, (B, nh, T, hs)
        q0 = q[0, 0]  # head 0, (T, hs)
        k0 = k[0, 0]  # head 0, (T, hs)

        # Raw scores two ways: an explicit loop over every (query, key) pair, and one matmul.
        scores_loop = torch.tensor([[dot_by_hand(q0[i], k0[j]) for j in range(T)] for i in range(T)])
        scores_mm = q0 @ k0.T  # (T, hs) @ (hs, T) -> (T, T)
        diff_loop_mm = (scores_loop - scores_mm.double()).abs().max().item()
        assert diff_loop_mm < 1e-4, diff_loop_mm

        # From raw scores to the attention matrix, then compare with the module's own forward.
        scaled = scores_mm / math.sqrt(hs)
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
        att_ours = F.softmax(scaled.masked_fill(~mask, float("-inf")), dim=-1)
        logits_last = model(idx)[0]  # nanoGPT returns logits for the last position only, (1, 1, V)
        att_module = captured["att_l0"][0, 0]
        diff_att = (att_ours - att_module).abs().max().item()
        assert diff_att < 1e-6, diff_att

        qi, kj = q0[q_pos], k0[k_pos]
        s_pair = dot_by_hand(qi, kj)
        len_q, len_k = qi.norm().item(), kj.norm().item()
        cos_qk = F.cosine_similarity(qi, kj, dim=0).item()  # computed on its own, not from s_pair

        # ---------------------------------------------------------------- 3. cosine of embeddings
        wte = model.transformer.wte.weight  # (V, C)
        word_ids = []
        for word in EMBED_WORDS:
            enc = tokenizer.encode(word)
            assert len(enc) == 1, (word, enc)
            word_ids.append(enc[0])
        E = wte[word_ids]  # (6, C)
        norms = E.norm(dim=-1)
        cos_mat = (E @ E.T) / (norms[:, None] * norms[None, :])
        cos_lib = F.cosine_similarity(E[:, None, :], E[None, :, :], dim=-1)
        diff_cos = (cos_mat - cos_lib).abs().max().item()
        assert diff_cos < 1e-5, diff_cos
        cat_vec = wte[word_ids[0]]
        cos_all = (wte @ cat_vec) / (wte.norm(dim=-1) * cat_vec.norm())
        top_cos = torch.topk(cos_all, TOP_K + 1)
        nn_ids = [i for i in top_cos.indices.tolist() if i != word_ids[0]][:TOP_K]
        nn_cos = [cos_all[i].item() for i in nn_ids]
        nn_tokens = [tokenizer.decode([i]) for i in nn_ids]

        # ---------------------------------------------------------------- 4. logits
        h_final = captured["h_final"][0]  # (T, C)
        tied = model.lm_head.weight.data_ptr() == wte.data_ptr()
        logits_dot = h_final @ wte.T  # (T, C) @ (C, V) -> (T, V)
        diff_logits = (logits_dot[-1] - logits_last[0]).abs().max().item()
        assert diff_logits < 1e-3, diff_logits

        # The prefix "The cat sat on the" alone gives the same row (the causal mask at work).
        prefix_logits = model(idx[:, : pred_pos + 1])[0][0, 0]
        diff_prefix = (logits_dot[pred_pos] - prefix_logits).abs().max().item()
        assert diff_prefix < 1e-3, diff_prefix

        row = logits_dot[pred_pos]
        probs = F.softmax(row, dim=-1)
        top = torch.topk(row, TOP_K)
        top_ids = top.indices.tolist()
        top_tokens = [tokenizer.decode([i]) for i in top_ids]
        top_logits = top.values.tolist()
        top_probs = [probs[i].item() for i in top_ids]
        top1_by_hand = dot_by_hand(h_final[pred_pos], wte[top_ids[0]])
    for h in handles:
        h.remove()

    # ---------------------------------------------------------------- 2. output: attention scores
    label_w = max(len(repr(t)) for t in tokens) + 4
    out(f"Sentence: {SENTENCE!r}")
    out(f"Tokens (GPT-2 tokenizer), T = {T}:")
    for i, (tid, tok) in enumerate(zip(ids, tokens)):
        out(f"  {i:2d}  id {tid:5d}  {tok!r}")
    out("")
    out("2. Attention scores are dot products (layer 0, head 0)")
    out(f"  x = ln_1(wte(idx) + wpe(pos))   x.shape = {fmt_shape(shape(x))}   (B, T, C)")
    out(f"  q, k for head 0                 q0.shape = {fmt_shape(shape(q0))}, k0.shape = {fmt_shape(shape(k0))}   (T, hs)")
    out(f"  scores = q0 @ k0.T              scores.shape = {fmt_shape(shape(scores_mm))}   (T, T)")
    out(f"  one pair by hand: q[{q_pos} {QUERY_TOKEN!r}] . k[{k_pos} {KEY_TOKEN!r}] = sum of {hs} products = {f4(s_pair)}")
    out(f"    same entry of q0 @ k0.T                          = {f4(scores_mm[q_pos, k_pos])}")
    out(f"    |q| = {f4(len_q)}, |k| = {f4(len_k)}, cos = {f4(cos_qk)}, |q| |k| cos = {f4(len_q * len_k * cos_qk)}")
    out(f"  all {T * T} pairs by hand vs q0 @ k0.T: max abs difference = {diff_loop_mm:.1e}")
    out("  Raw scores q0 @ k0.T (rows = query token, columns = key token, before scaling and mask):")
    out(" " * label_w + " ".join(f"{j:>7d}" for j in range(T)))
    for i in range(T):
        label = f"{i:2d} {tokens[i]!r}"
        out(f"{label:<{label_w}}" + " ".join(f"{rnd(scores_mm[i, j], 2):7.2f}" for j in range(T)))
    out(f"  softmax(mask(scores / sqrt({hs}))) vs the module's own attention matrix: "
        f"max abs difference = {diff_att:.1e}")
    out(f"  Row {q_pos} {QUERY_TOKEN!r} after scaling, mask and softmax (the attention weights):")
    out("    " + " ".join(f"{rnd(att_ours[q_pos, j]):.{DECIMALS}f}" for j in range(T)))
    out("")

    # ---------------------------------------------------------------- 3. output: cosine
    word_w = max(len(repr(t)) for t in EMBED_WORDS) + 2
    out("3. Cosine similarity of token embeddings (rows of wte, 768 numbers each)")
    out("  cos(a, b) = (a . b) / (|a| |b|): the dot product with both lengths divided out")
    out(" " * (word_w + 2) + " ".join(f"{w_!r:>9}" for w_ in EMBED_WORDS) + "    |e|")
    for i, wd in enumerate(EMBED_WORDS):
        out(f"  {wd!r:<{word_w}}" + " ".join(f"{rnd(cos_mat[i, j]):9.4f}" for j in range(len(EMBED_WORDS)))
            + f"  {rnd(norms[i]):.{DECIMALS}f}")
    out(f"  formula vs torch.nn.functional.cosine_similarity: max abs difference = {diff_cos:.1e}")
    out(f"  Nearest to {EMBED_WORDS[0]!r} among all {wte.shape[0]} embeddings by cosine (itself excluded):")
    for t_, c_ in zip(nn_tokens, nn_cos):
        out(f"    {t_!r:<14} {c_:.{DECIMALS}f}")
    out("")

    # ---------------------------------------------------------------- 4. output: logits
    out("4. Logits are dot products with every token embedding")
    out(f"  lm_head.weight is wte.weight (same tensor): {tied}")
    out(f"  h = ln_f(last block output)     h.shape = {fmt_shape(shape(h_final))}   (T, C)")
    out(f"  logits = h @ wte.T              logits.shape = {fmt_shape(shape(logits_dot))}   (T, V)")
    out(f"  last position vs the model's own lm_head output: max abs difference = {diff_logits:.1e}")
    out(f"  position {pred_pos} {PREDICT_AFTER!r} vs running the prefix {tokenizer.decode(ids[: pred_pos + 1])!r} alone: "
        f"max abs difference = {diff_prefix:.1e}")
    out("  Only differences between logits matter: softmax gives the same probabilities if a constant is added.")
    out(f"  Top {TOP_K} next tokens after {tokenizer.decode(ids[: pred_pos + 1])!r}:")
    for r_, (t_, l_, p_) in enumerate(zip(top_tokens, top_logits, top_probs), start=1):
        out(f"    {r_}  {t_!r:<10} logit {l_:8.4f}   prob {p_:.{DECIMALS}f}")
    out(f"  top 1 by hand: h[{pred_pos}] . wte[{top_ids[0]}] = sum of {C} products = {f4(top1_by_hand)}")
    out("")
    out(f"torch {torch.__version__.split('+')[0]}, transformers {transformers.__version__}, "
        f"nanoGPT {NANOGPT_COMMIT}, gpt2 revision {GPT2_REVISION}")
    text = "\n".join(lines) + "\n"

    rec("tokens", "strings", tokens)
    rec("token_ids", "ints", ids)
    rec("x.shape", "shape", shape(x))
    rec("q0.shape", "shape", shape(q0))
    rec("k0.shape", "shape", shape(k0))
    rec("scores.shape", "shape", shape(scores_mm))
    rec("scores.pair_index", "ints", [q_pos, k_pos])
    rec("scores.pair_by_hand", "float", rnd(s_pair), DECIMALS)
    rec("scores.pair_cos", "float", rnd(cos_qk), DECIMALS)
    rec("scores.l0_h0", "floats", rnd(scores_mm, 2), 2)
    rec("att.row_it", "floats", rnd(att_ours[q_pos]), DECIMALS)
    rec("embed.words", "strings", EMBED_WORDS)
    rec("embed.ids", "ints", word_ids)
    rec("embed.cos", "floats", rnd(cos_mat), DECIMALS)
    rec("embed.norms", "floats", rnd(norms), DECIMALS)
    rec("embed.nn_tokens", "strings", nn_tokens)
    rec("embed.nn_cos", "floats", rnd(nn_cos), DECIMALS)
    rec("logits.tied", "int", int(tied))
    rec("h.shape", "shape", shape(h_final))
    rec("logits.shape", "shape", shape(logits_dot))
    rec("logits.position", "int", pred_pos)
    rec("logits.top_ids", "ints", top_ids)
    rec("logits.top_tokens", "strings", top_tokens)
    rec("logits.top_values", "floats", rnd(top_logits), DECIMALS)
    rec("logits.top_probs", "floats", rnd(top_probs), DECIMALS)
    rec("logits.top1_by_hand", "float", rnd(top1_by_hand), DECIMALS)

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
