# Self-attention, step by step, inside the real GPT-2 small (L2 lesson code).
#
# Run from the repository root:
#
#     uv run python examples/self-attention/run.py
#
# What it does:
#   1. Builds nanoGPT's GPT (vendored, unmodified, commit 3adf61e) with the GPT-2 small config.
#   2. Copies the Hugging Face "gpt2" weights at a pinned revision into it, the same way
#      nanoGPT's GPT.from_pretrained does (Conv1D weights transposed).
#   3. Switches every CausalSelfAttention module to nanoGPT's explicit (non-flash) path so
#      the T x T attention matrix really exists, then recomputes block 0's attention line by
#      line and checks it against the module's own forward.
#   4. Searches all 12 layers x 12 heads for the head where " it" attends most to " cat".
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


def attention_step_by_step(attn, x):
    """Block 0 attention recomputed with the module's own weights, one model.py line at a time."""
    B, T, C = x.size()  # line 53
    qkv = attn.c_attn(x)  # line 56, (B, T, 3C)
    q, k, v = qkv.split(attn.n_embd, dim=2)  # line 56
    k = k.view(B, T, attn.n_head, C // attn.n_head).transpose(1, 2)  # line 57, (B, nh, T, hs)
    q = q.view(B, T, attn.n_head, C // attn.n_head).transpose(1, 2)  # line 58, (B, nh, T, hs)
    v = v.view(B, T, attn.n_head, C // attn.n_head).transpose(1, 2)  # line 59, (B, nh, T, hs)
    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))  # line 67
    att = att.masked_fill(attn.bias[:, :, :T, :T] == 0, float("-inf"))  # line 68
    att = F.softmax(att, dim=-1)  # line 69
    att = attn.attn_dropout(att)  # line 70 (identity in eval mode)
    y_heads = att @ v  # line 71, (B, nh, T, hs)
    y_merged = y_heads.transpose(1, 2).contiguous().view(B, T, C)  # line 72
    out = attn.resid_dropout(attn.c_proj(y_merged))  # line 75
    return dict(qkv=list(qkv.shape), q=q, k=k, v=v, att=att, y_heads=y_heads, y_merged=y_merged, out=out)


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


def fmt_row(values):
    return " ".join(f"{v:.{DECIMALS}f}" for v in values)


def main():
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

    # Capture the post-softmax attention matrix of every block from nanoGPT's own forward:
    # attn_dropout (model.py line 70) receives exactly that tensor.
    captured = {}

    def make_hook(layer):
        def hook(_module, _inputs, output):
            captured[layer] = output.detach().clone()
        return hook

    handles = [
        block.attn.attn_dropout.register_forward_hook(make_hook(layer))
        for layer, block in enumerate(model.transformer.h)
    ]

    with torch.no_grad():
        # Block 0 input, as in GPT.forward (model.py lines 174 to 179) and Block.forward.
        pos = torch.arange(0, T, dtype=torch.long, device=device)
        x_embed = model.transformer.wte(idx) + model.transformer.wpe(pos)
        block0 = model.transformer.h[0]
        x = block0.ln_1(x_embed)

        steps = attention_step_by_step(block0.attn, x)
        module_out = block0.attn(x)  # nanoGPT's own CausalSelfAttention.forward
        att_from_module = captured[0]
        max_diff_out = (steps["out"] - module_out).abs().max().item()
        max_diff_att = (steps["att"] - att_from_module).abs().max().item()
        assert max_diff_out < 1e-5, max_diff_out
        assert max_diff_att < 1e-6, max_diff_att

        # Full model forward with every block on the explicit attention path.
        captured.clear()
        model(idx)
    for h in handles:
        h.remove()

    best = None
    for layer in range(model.config.n_layer):
        att = captured[layer]
        for head in range(model.config.n_head):
            w = att[0, head, q_pos, k_pos].item()
            if best is None or w > best[0]:
                best = (w, layer, head)
    best_w, best_layer, best_head = best
    best_row = captured[best_layer][0, best_head, q_pos, :]

    att00 = steps["att"][0, 0]
    att00_r = rnd(att00)
    row_sums = att00.sum(dim=-1)
    max_row_sum_err = (row_sums - 1.0).abs().max().item()
    above_diag_max = torch.triu(att00, diagonal=1).abs().max().item()

    # ---------- output.txt ----------
    label_w = max(len(repr(t)) for t in tokens) + 4
    lines = []
    out = lines.append
    out("Self-attention in GPT-2 small, layer 0 (nanoGPT CausalSelfAttention, explicit path)")
    out("")
    out(f"Sentence: {SENTENCE!r}")
    out(f"Tokens (GPT-2 tokenizer), T = {T}:")
    for i, (tid, tok) in enumerate(zip(ids, tokens)):
        out(f"  {i:2d}  id {tid:5d}  {tok!r}")
    out("")
    out("Shapes (B = batch, nh = n_head, T = tokens, hs = head_size):")
    shape_rows = [
        ("x = ln_1(wte(idx) + wpe(pos))", "x", shape(x), "(B, T, C)"),
        ("c_attn(x)", "qkv", steps["qkv"], "(B, T, 3C)"),
        ("q after view + transpose", "q", shape(steps["q"]), "(B, nh, T, hs)"),
        ("k after view + transpose", "k", shape(steps["k"]), "(B, nh, T, hs)"),
        ("v after view + transpose", "v", shape(steps["v"]), "(B, nh, T, hs)"),
        ("softmax(mask(q @ k^T / sqrt(hs)))", "att", shape(steps["att"]), "(B, nh, T, T)"),
        ("att @ v, heads separate", "y", shape(steps["y_heads"]), "(B, nh, T, hs)"),
        ("y after merging heads", "y", shape(steps["y_merged"]), "(B, T, C)"),
        ("c_proj(y)", "out", shape(steps["out"]), "(B, T, C)"),
    ]
    for desc, name, s_, axes in shape_rows:
        out(f"  {desc:<35} {name + '.shape':<10} = {fmt_shape(s_):<16} {axes}")
    out("")
    out("Attention matrix, layer 0, head 0 (rows = query token, columns = key token):")
    out(" " * label_w + " ".join(f"{j:>{DECIMALS + 2}d}" for j in range(T)))
    for i, row in enumerate(att00_r):
        label = f"{i:2d} {tokens[i]!r}"
        out(f"{label:<{label_w}}" + fmt_row(row))
    out("Zeros above the diagonal are the causal mask: a token cannot look at later tokens.")
    out(f"Each row sums to 1 (softmax); largest deviation from 1 before rounding: {max_row_sum_err:.1e}.")
    out(f"Largest value above the diagonal: {above_diag_max:.1f}.")
    out("")
    out("Check: step-by-step recomputation vs the module's own forward")
    out(f"  max abs difference, output after c_proj: {max_diff_out:.3e}")
    out(f"  max abs difference, attention matrix:    {max_diff_att:.3e}")
    out("")
    out("Head found by search (not chosen in advance):")
    out(f"  Searched all {model.config.n_layer} layers x {model.config.n_head} heads for the largest weight")
    out(f"  from query {QUERY_TOKEN!r} (position {q_pos}) to key {KEY_TOKEN!r} (position {k_pos}).")
    out(f"  layer {best_layer}, head {best_head}: weight on {KEY_TOKEN!r} = {best_w:.{DECIMALS}f}")
    out(f"  Full attention row of {QUERY_TOKEN!r} in that head:")
    for j in range(T):
        out(f"    {j:2d} {tokens[j]!r:<{label_w}} {best_row[j].item():.{DECIMALS}f}")
    out("  One head out of 144 picked by this criterion; it is a probe, not proof of coreference.")
    out("")
    out(f"torch {torch.__version__.split('+')[0]}, transformers {transformers.__version__}, "
        f"nanoGPT {NANOGPT_COMMIT}, gpt2 revision {GPT2_REVISION}")
    text = "\n".join(lines) + "\n"

    # ---------- output.json ----------
    records = [
        {"name": "tokens", "type": "strings", "value": tokens},
        {"name": "token_ids", "type": "ints", "value": ids},
        {"name": "x.shape", "type": "shape", "value": shape(x)},
        {"name": "c_attn.shape", "type": "shape", "value": steps["qkv"]},
        {"name": "q.shape", "type": "shape", "value": shape(steps["q"])},
        {"name": "k.shape", "type": "shape", "value": shape(steps["k"])},
        {"name": "v.shape", "type": "shape", "value": shape(steps["v"])},
        {"name": "att.shape", "type": "shape", "value": shape(steps["att"])},
        {"name": "att_l0_h0", "type": "floats", "decimals": DECIMALS, "value": att00_r},
        {"name": "y_heads.shape", "type": "shape", "value": shape(steps["y_heads"])},
        {"name": "y_merged.shape", "type": "shape", "value": shape(steps["y_merged"])},
        {"name": "out.shape", "type": "shape", "value": shape(steps["out"])},
        {"name": "check.max_abs_diff_out", "type": "float", "decimals": DECIMALS, "value": rnd(max_diff_out)},
        {"name": "search.query_index", "type": "int", "value": q_pos},
        {"name": "search.key_index", "type": "int", "value": k_pos},
        {"name": "search.layer", "type": "int", "value": best_layer},
        {"name": "search.head", "type": "int", "value": best_head},
        {"name": "search.weight", "type": "float", "decimals": DECIMALS, "value": rnd(best_w)},
        {"name": "search.row", "type": "floats", "decimals": DECIMALS, "value": rnd(best_row)},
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
