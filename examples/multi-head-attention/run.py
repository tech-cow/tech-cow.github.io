# Multi-head attention inside the real GPT-2 small (L2 lesson code).
#
# Run from the repository root:
#
#     uv run python examples/multi-head-attention/run.py
#
# What it does:
#   1. Builds nanoGPT's GPT (vendored, unmodified, commit 3adf61e) with the GPT-2 small config
#      and copies the Hugging Face "gpt2" weights at a pinned revision into it, the same way
#      nanoGPT's GPT.from_pretrained does (Conv1D weights transposed).
#   2. Layer 0: follows c_attn's output through split, view and transpose to (B, nh, T, hs),
#      printing every shape and stride, and checks that head h is just columns
#      h*64 to h*64+63 of q, k and v (view and transpose move no data).
#   3. Layer 0: for each of the 12 heads, the key that the last token attends to most.
#   4. Layer 0: runs the 12 heads as 12 separate single heads (sliced weights, the video's
#      Head class), concatenates their outputs, applies c_proj and compares with the
#      module's own forward (explicit path and the scaled_dot_product_attention path).
#   5. KV cache bytes per token for GPT-2 small in fp16, from the formula and from the
#      K and V tensors the model really produces for the sentence.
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
KV_DTYPE = torch.float16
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

    Mirrors GPT.from_pretrained in examples/_vendor/nanogpt/model.py, lines 207 to 259.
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


def causal_mask(block_size):
    """The buffer model.py lines 49 to 50 register when the flash path is off."""
    return torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)


def single_head(x, w_q, b_q, w_k, b_k, w_v, b_v, mask):
    """One head of causal self-attention, written like the video's Head class (v2.py).

    Each projection is a (hs, C) slice of c_attn, so this head only ever sees its own
    64 columns of q, k and v. Scale is 1 / sqrt(hs), as in model.py line 67.
    """
    T = x.size(1)
    q = x @ w_q.t() + b_q  # (B, T, hs)
    k = x @ w_k.t() + b_k  # (B, T, hs)
    v = x @ w_v.t() + b_v  # (B, T, hs)
    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))  # (B, T, T)
    att = att.masked_fill(mask[0, 0, :T, :T] == 0, float("-inf"))
    att = F.softmax(att, dim=-1)
    return att @ v, att  # (B, T, hs), (B, T, T)


def token_label(tid, tok):
    """Printable ASCII label for a token, so output.txt stays ASCII for any SENTENCE.

    GPT-2's byte-level BPE can split one character (CJK, emoji) across several tokens;
    such a token decodes to U+FFFD on its own, so it is labelled by its id instead.
    """
    return f"<id {tid}>" if "\ufffd" in tok else ascii(tok)


def rnd(t):
    """Round a tensor (or float) to DECIMALS and return plain Python floats."""
    if isinstance(t, torch.Tensor):
        t = t.tolist()
    if isinstance(t, list):
        return [rnd(v) for v in t]
    return round(float(t), DECIMALS) + 0.0


def fmt_list(s):
    return "[" + ", ".join(str(n) for n in s) + "]"


def main():
    # Tokenize and check the length before loading the model weights.
    tokenizer = AutoTokenizer.from_pretrained(GPT2_MODEL, revision=GPT2_REVISION)
    ids = tokenizer.encode(SENTENCE)
    T = len(ids)
    block_size = 1024  # GPT-2 context length (model.py line 224)
    if not 1 <= T <= block_size:
        raise SystemExit(f"SENTENCE has {T} tokens; GPT-2 small accepts 1 to {block_size}.")
    tokens = [tokenizer.decode([i]) for i in ids]

    nanogpt = load_nanogpt()
    model = build_gpt2_small(nanogpt)
    cfg = model.config
    assert cfg.block_size == block_size
    n_head, C = cfg.n_head, cfg.n_embd
    hs = C // n_head
    mask = causal_mask(cfg.block_size)

    labels = [token_label(i, t) for i, t in zip(ids, tokens)]
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    # K and V of every layer, captured from c_attn's output during a normal forward.
    kv_captured = {}

    def make_hook(layer):
        def hook(_module, _inputs, output):
            _, k_, v_ = output.detach().split(C, dim=2)
            kv_captured[layer] = (k_.clone(), v_.clone())
        return hook

    handles = [
        block.attn.c_attn.register_forward_hook(make_hook(layer))
        for layer, block in enumerate(model.transformer.h)
    ]

    with torch.no_grad():
        # Block 0 input, as in GPT.forward (model.py lines 174 to 179) and Block.forward.
        pos = torch.arange(0, T, dtype=torch.long, device=device)
        x_embed = model.transformer.wte(idx) + model.transformer.wpe(pos)
        attn = model.transformer.h[0].attn
        x = model.transformer.h[0].ln_1(x_embed)
        B = x.size(0)

        # ---- 2. split, view, transpose (model.py lines 56 to 59) ----
        qkv = attn.c_attn(x)  # (B, T, 3C)
        q_flat, k_flat, v_flat = qkv.split(C, dim=2)  # each (B, T, C)
        q_view = q_flat.view(B, T, n_head, hs)  # (B, T, nh, hs)
        q = q_view.transpose(1, 2)  # (B, nh, T, hs)
        k = k_flat.view(B, T, n_head, hs).transpose(1, 2)
        v = v_flat.view(B, T, n_head, hs).transpose(1, 2)
        same_storage = (
            q.untyped_storage().data_ptr() == qkv.untyped_storage().data_ptr()
            and k.untyped_storage().data_ptr() == qkv.untyped_storage().data_ptr()
            and v.untyped_storage().data_ptr() == qkv.untyped_storage().data_ptr()
        )
        slice_ok = all(
            torch.equal(t4[:, h], t3[:, :, h * hs:(h + 1) * hs])
            for t4, t3 in ((q, q_flat), (k, k_flat), (v, v_flat))
            for h in range(n_head)
        )
        assert same_storage and slice_ok  # view and transpose must not copy or reorder data

        # ---- 3 and 4. twelve separate heads, concatenated, then c_proj ----
        W, b = attn.c_attn.weight, attn.c_attn.bias  # (3C, C), (3C,)
        head_outs, head_atts = [], []
        for h in range(n_head):
            rq = slice(h * hs, (h + 1) * hs)
            rk = slice(C + h * hs, C + (h + 1) * hs)
            rv = slice(2 * C + h * hs, 2 * C + (h + 1) * hs)
            y_h, att_h = single_head(x, W[rq], b[rq], W[rk], b[rk], W[rv], b[rv], mask)
            head_outs.append(y_h)
            head_atts.append(att_h)
        y_cat = torch.cat(head_outs, dim=-1)  # (B, T, C), like the video's MultiHeadAttention
        out_cat = attn.c_proj(y_cat)

        # c_proj of the concatenation equals the sum of per-head projections plus the bias.
        Wo = attn.c_proj.weight  # (C, C)
        out_sum = sum(head_outs[h] @ Wo[:, h * hs:(h + 1) * hs].t() for h in range(n_head)) + attn.c_proj.bias

        # The module's own forward: the scaled_dot_product_attention path (default),
        # then the explicit path with the T x T matrix (model.py lines 66 to 71).
        assert attn.flash
        out_module_sdpa = attn(x)
        attn.flash = False
        attn.register_buffer("bias", mask)
        out_module_explicit = attn(x)

        diff_explicit = (out_cat - out_module_explicit).abs().max().item()
        diff_sdpa = (out_cat - out_module_sdpa).abs().max().item()
        diff_sum = (out_sum - out_cat).abs().max().item()
        assert diff_explicit < 1e-4 and diff_sdpa < 1e-4 and diff_sum < 1e-4

        # ---- 5. full forward, capturing K and V of all 12 layers ----
        model(idx)
    for hd in handles:
        hd.remove()

    last = T - 1
    per_head = []
    for h in range(n_head):
        row = head_atts[h][0, last]
        j = int(torch.argmax(row).item())
        per_head.append({"head": h, "key_index": j, "weight": row[j].item(),
                         "self_weight": row[last].item()})

    elem_bytes = torch.tensor([], dtype=KV_DTYPE).element_size()
    kv_formula = 2 * cfg.n_layer * n_head * hs * elem_bytes
    kv_total_bytes = sum(
        kk.to(KV_DTYPE).nbytes + vv.to(KV_DTYPE).nbytes for kk, vv in kv_captured.values()
    )
    kv_measured = kv_total_bytes // T
    assert kv_total_bytes % T == 0 and kv_measured == kv_formula
    kv_full_context = kv_formula * cfg.block_size
    hypo = [(n_kv, 2 * cfg.n_layer * n_kv * hs * elem_bytes) for n_kv in (4, 1)]

    # ---------- output.txt ----------
    lines = []
    out = lines.append
    out("Multi-head attention in GPT-2 small, layer 0 (nanoGPT CausalSelfAttention)")
    out("")
    out(f"Sentence: {ascii(SENTENCE)}")
    out(f"T = {T} tokens: " + " ".join(labels))
    out(f"n_embd C = {C}, n_head nh = {n_head}, head_size hs = C / nh = {hs}")
    out("")
    out("1. From c_attn to (B, nh, T, hs), model.py lines 56 to 59")
    out(f"  {'step':<34} {'shape':<18} {'stride':<22} contiguous")
    shape_rows = [
        ("x = ln_1(wte(idx) + wpe(pos))", x),
        ("qkv = c_attn(x)", qkv),
        ("q = qkv.split(C, dim=2)[0]", q_flat),
        ("q.view(B, T, nh, hs)", q_view),
        ("q.view(...).transpose(1, 2)", q),
        ("k after view + transpose", k),
        ("v after view + transpose", v),
    ]
    for desc, t in shape_rows:
        out(f"  {desc:<34} {fmt_list(t.shape):<18} {fmt_list(t.stride()):<22} {t.is_contiguous()}")
    out(f"  q, k and v still share qkv's storage (no copy so far): {same_storage}")
    out(f"  q[:, h] equals q_flat[:, :, h*{hs}:(h+1)*{hs}] for every head h (same for k, v): {slice_ok}")
    out("  view splits the last axis 768 into 12 x 64; transpose only swaps two strides.")
    out("")
    out(f"2. Twelve heads, each attending on its own (query = last token {labels[last]}, position {last})")
    out(f"  {'head':>4}  {'top key':<16} {'weight':>7}  {'weight on itself':>16}")
    for r in per_head:
        key = f"{r['key_index']} {labels[r['key_index']]}"
        out(f"  {r['head']:>4}  {key:<16} {r['weight']:>7.{DECIMALS}f}  {r['self_weight']:>16.{DECIMALS}f}")
    distinct = sorted({r["key_index"] for r in per_head})
    out(f"  Distinct top keys across the 12 heads: {len(distinct)} ({', '.join(str(d) for d in distinct)})")
    out("  Layer 0, one sentence: a look at how heads differ, not a claim about what each head means.")
    out("")
    out("3. Concatenate the 12 heads, then c_proj")
    out(f"  each head output                    {fmt_list(head_outs[0].shape)}  x {n_head}")
    out(f"  torch.cat(heads, dim=-1)            {fmt_list(y_cat.shape)}")
    out(f"  c_proj(cat)                         {fmt_list(out_cat.shape)}")
    out(f"  max abs diff vs module, explicit path:       {diff_explicit:.3e}")
    out(f"  max abs diff vs module, sdpa path:           {diff_sdpa:.3e}")
    out(f"  max abs diff, sum of per-head c_proj slices: {diff_sum:.3e}")
    out("")
    out(f"4. KV cache per token, GPT-2 small, {str(KV_DTYPE).replace('torch.', '')}")
    out(f"  formula: 2 (K and V) x {cfg.n_layer} layers x {n_head} heads x {hs} x {elem_bytes} bytes = {kv_formula} bytes")
    out(f"  measured: K and V of all {cfg.n_layer} layers for this sentence = {kv_total_bytes} bytes / {T} tokens"
        f" = {kv_measured} bytes")
    out(f"  full context of {cfg.block_size} tokens: {kv_full_context} bytes = {kv_full_context // (1024 * 1024)} MiB")
    for n_kv, by in hypo:
        out(f"  hypothetical {n_kv} KV head{'s' if n_kv > 1 else ''} (GPT-2 uses {n_head}): {by} bytes per token")
    out("")
    out(f"torch {torch.__version__.split('+')[0]}, transformers {transformers.__version__}, "
        f"nanoGPT {NANOGPT_COMMIT}, gpt2 revision {GPT2_REVISION}")
    text = "\n".join(lines) + "\n"

    # ---------- output.json ----------
    def shp(t):
        return list(t.shape)

    # Booleans are written as int records (1 = true, 0 = false); compare_printout.py has no bool type.
    records = [
        {"name": "tokens", "type": "strings", "value": tokens},
        {"name": "token_ids", "type": "ints", "value": ids},
        {"name": "head_size", "type": "int", "value": hs},
        {"name": "x.shape", "type": "shape", "value": shp(x)},
        {"name": "qkv.shape", "type": "shape", "value": shp(qkv)},
        {"name": "q_split.shape", "type": "shape", "value": shp(q_flat)},
        {"name": "q_view.shape", "type": "shape", "value": shp(q_view)},
        {"name": "q.shape", "type": "shape", "value": shp(q)},
        {"name": "q_split.stride", "type": "ints", "value": list(q_flat.stride())},
        {"name": "q_view.stride", "type": "ints", "value": list(q_view.stride())},
        {"name": "q.stride", "type": "ints", "value": list(q.stride())},
        {"name": "q.is_contiguous", "type": "int", "value": int(q.is_contiguous())},
        {"name": "check.same_storage", "type": "int", "value": int(same_storage)},
        {"name": "check.head_is_column_slice", "type": "int", "value": int(slice_ok)},
        {"name": "heads.query_index", "type": "int", "value": last},
        {"name": "heads.top_key_index", "type": "ints", "value": [r["key_index"] for r in per_head]},
        {"name": "heads.top_key_weight", "type": "floats", "decimals": DECIMALS,
         "value": [rnd(r["weight"]) for r in per_head]},
        {"name": "heads.self_weight", "type": "floats", "decimals": DECIMALS,
         "value": [rnd(r["self_weight"]) for r in per_head]},
        {"name": "head_out.shape", "type": "shape", "value": shp(head_outs[0])},
        {"name": "cat.shape", "type": "shape", "value": shp(y_cat)},
        {"name": "out.shape", "type": "shape", "value": shp(out_cat)},
        {"name": "check.max_abs_diff_explicit", "type": "float", "decimals": DECIMALS, "value": rnd(diff_explicit)},
        {"name": "check.max_abs_diff_sdpa", "type": "float", "decimals": DECIMALS, "value": rnd(diff_sdpa)},
        {"name": "check.max_abs_diff_head_sum", "type": "float", "decimals": DECIMALS, "value": rnd(diff_sum)},
        {"name": "kv.bytes_per_element", "type": "int", "value": elem_bytes},
        {"name": "kv.bytes_per_token", "type": "int", "value": kv_formula},
        {"name": "kv.bytes_per_token_measured", "type": "int", "value": kv_measured},
        {"name": "kv.bytes_full_context", "type": "int", "value": kv_full_context},
    ] + [
        {"name": f"kv.hypothetical_{n_kv}_kv_head{'s' if n_kv > 1 else ''}", "type": "int", "value": by}
        for n_kv, by in hypo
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

    # Encode both files before opening either, so an encoding error cannot leave a truncated output.txt.
    txt_bytes = text.encode("ascii")
    json_bytes = (json.dumps(payload, indent=2, ensure_ascii=True) + "\n").encode("ascii")
    (HERE / "output.txt").write_bytes(txt_bytes)
    (HERE / "output.json").write_bytes(json_bytes)
    print(text, end="")


if __name__ == "__main__":
    main()
