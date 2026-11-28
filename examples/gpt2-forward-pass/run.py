# GPT-2 small forward pass, from token IDs to logits (L2 lesson code).
#
# Run from the repository root:
#
#     uv run python examples/gpt2-forward-pass/run.py
#
# What it does:
#   1. Builds nanoGPT's GPT (vendored, unmodified, commit 3adf61e) with the GPT-2 small config
#      and copies the Hugging Face "gpt2" weights at a pinned revision into it, the same way
#      nanoGPT's GPT.from_pretrained does (Conv1D weights transposed).
#   2. Walks one forward pass by hand, the same lines as GPT.forward, and records the shape of
#      every step: wte, wpe, their sum, the input and output of each of the 12 blocks (plus the
#      inside of block 0), ln_f and lm_head. Forward hooks read the block and module shapes from
#      the real modules; the q, k, v shape repeats the split, view and transpose of model.py
#      lines 56 to 59 on the c_attn output shape.
#      Labels use ascii() (!a), so a non-ASCII SENTENCE still prints and writes as ASCII text.
#   3. Counts the parameters per module (weight tying: wte and lm_head are one tensor, counted
#      once) and checks the total against 124,439,808.
#   4. Compares the logits with Hugging Face GPT2LMHeadModel at the same revision.
#   5. Estimates forward FLOPs per token (about 2 x parameters) and checks the estimate with
#      torch.utils.flop_counter on the real forward.
#   6. Runs a prefill (T tokens at once) and one decode step (1 new token with the KV cache)
#      in Hugging Face and prints the input and output shapes of both.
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
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoTokenizer, GPT2LMHeadModel

GPT2_MODEL = "gpt2"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
NANOGPT_COMMIT = "3adf61e154c3fe3fca428ad6bc3818b27a3b8291"
SENTENCE = "The cat sat on the mat because it was tired"
EXPECTED_PARAMS = 124_439_808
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


def build_models(nanogpt):
    """GPT-2 small in nanoGPT plus the Hugging Face model it was copied from.

    Mirrors GPT.from_pretrained in examples/_vendor/nanogpt/model.py, lines 215 to 259.
    nanoGPT's own from_pretrained cannot take a revision, so the copy is repeated here.
    The Hugging Face model is kept for the logits comparison and the KV cache demo.
    """
    config = nanogpt.GPTConfig(
        n_layer=12, n_head=12, n_embd=768,  # model.py line 217 ('gpt2')
        vocab_size=50257, block_size=1024, bias=True,  # model.py lines 223 to 225
    )
    with contextlib.redirect_stdout(io.StringIO()):  # GPT.__init__ prints a parameter count
        model = nanogpt.GPT(config)
    sd = model.state_dict()
    sd_keys = [k for k in sd.keys() if not k.endswith(".attn.bias")]

    # eager attention: the T x T attention weights exist and can be returned
    model_hf = GPT2LMHeadModel.from_pretrained(
        GPT2_MODEL, revision=GPT2_REVISION, attn_implementation="eager"
    )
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
    del sd_hf
    for m in (model, model_hf):
        m.to(device)
        m.eval()
    return model, model_hf


def use_explicit_attention(attn, block_size):
    """Turn off the flash path and register the causal mask like model.py lines 46 to 50.

    The explicit path does q @ k^T and att @ v as ordinary matmuls, so the T x T attention
    matrix exists (its shape is printed) and the FLOP counter sees every multiply.
    """
    attn.flash = False
    if not hasattr(attn, "bias"):
        attn.register_buffer(
            "bias",
            torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size),
        )


def cache_kv_shapes(cache, layer):
    """Key and value tensor shapes of one layer of a Hugging Face cache object."""
    if hasattr(cache, "layers"):
        entry = cache.layers[layer]
        return list(entry.keys.shape), list(entry.values.shape)
    if hasattr(cache, "key_cache"):
        return list(cache.key_cache[layer].shape), list(cache.value_cache[layer].shape)
    k, v = cache[layer][:2]
    return list(k.shape), list(v.shape)


def count_flops(fn):
    with FlopCounterMode(display=False) as counter:
        result = fn()
    return result, int(counter.get_total_flops())


def shape(t):
    return list(t.shape)


def fmt_shape(s):
    return "[" + ", ".join(str(n) for n in s) + "]"


def rnd(x):
    return round(float(x), DECIMALS) + 0.0


def main():
    nanogpt = load_nanogpt()
    model, model_hf = build_models(nanogpt)
    cfg = model.config
    C, nh, L, V = cfg.n_embd, cfg.n_head, cfg.n_layer, cfg.vocab_size
    hs = C // nh
    for block in model.transformer.h:
        use_explicit_attention(block.attn, cfg.block_size)

    tokenizer = AutoTokenizer.from_pretrained(GPT2_MODEL, revision=GPT2_REVISION)
    ids = tokenizer.encode(SENTENCE)
    tokens = [tokenizer.decode([i]) for i in ids]
    T = len(ids)
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    def nanogpt_full_forward():
        """GPT.forward without the last-position shortcut: logits for all T positions."""
        with torch.no_grad():
            p = torch.arange(0, T, dtype=torch.long, device=device)
            h = model.transformer.drop(model.transformer.wte(idx) + model.transformer.wpe(p))
            for blk in model.transformer.h:
                h = blk(h)
            return model.lm_head(model.transformer.ln_f(h))

    # ---------- 1. forward pass by hand, shapes read by hooks ----------
    block_io = []
    inner = {}

    def block_hook(_m, inputs, output):
        block_io.append((shape(inputs[0]), shape(output)))

    def inner_hook(name):
        def hook(_m, inputs, output):
            inner[name] = (shape(inputs[0]), shape(output))
        return hook

    b0 = model.transformer.h[0]
    handles = [blk.register_forward_hook(block_hook) for blk in model.transformer.h]
    for name, mod in [
        ("ln_1", b0.ln_1), ("c_attn", b0.attn.c_attn), ("att", b0.attn.attn_dropout),
        ("attn.c_proj", b0.attn.c_proj), ("attn", b0.attn), ("ln_2", b0.ln_2),
        ("c_fc", b0.mlp.c_fc), ("gelu", b0.mlp.gelu), ("mlp.c_proj", b0.mlp.c_proj),
        ("mlp", b0.mlp),
    ]:
        handles.append(mod.register_forward_hook(inner_hook(name)))

    with torch.no_grad():
        # Same lines as GPT.forward, model.py lines 170 to 182, then lm_head on every position.
        pos = torch.arange(0, T, dtype=torch.long, device=device)  # line 174
        tok_emb = model.transformer.wte(idx)  # line 177, (B, T, C)
        pos_emb = model.transformer.wpe(pos)  # line 178, (T, C)
        x = model.transformer.drop(tok_emb + pos_emb)  # line 179, broadcast over B
        x_embed_shape = shape(x)
        for block in model.transformer.h:  # lines 180 to 181
            x = block(x)
        x_lnf = model.transformer.ln_f(x)  # line 182
        logits_all = model.lm_head(x_lnf)  # (B, T, V): logits for the next token at every position

        for h in handles:
            h.remove()

        # nanoGPT's own GPT.forward at inference keeps only the last position (lines 188 to 190).
        logits_last, _ = model(idx)
        diff_self = (logits_all[:, [-1], :] - logits_last).abs().max().item()
        assert diff_self < 1e-3, diff_self  # lm_head on 1 row vs T rows: float rounding only

        # q, k, v shapes: the same split and view as model.py lines 56 to 59.
        qkv = torch.zeros(inner["c_attn"][1])
        q = qkv.split(C, dim=2)[0].view(1, T, nh, hs).transpose(1, 2)

        # ---------- 3. Hugging Face comparison ----------
        hf_out = model_hf(input_ids=idx, use_cache=False)
        hf_logits = hf_out.logits
        diff_hf = (logits_all - hf_logits).abs().max().item()
        assert diff_hf < 0.5, diff_hf
        same_argmax = bool((logits_all.argmax(-1) == hf_logits.argmax(-1)).all().item())
        hf_logit_range = (hf_logits.min().item(), hf_logits.max().item())

    # The vendored MLP uses nn.GELU() (exact, erf). The released GPT-2 and Hugging Face use the
    # tanh approximation. Swap the module (the vendored file stays untouched) and compare again.
    exact_gelus = [blk.mlp.gelu for blk in model.transformer.h]
    for blk in model.transformer.h:
        blk.mlp.gelu = torch.nn.GELU(approximate="tanh")
    logits_tanh = nanogpt_full_forward()
    for blk, g in zip(model.transformer.h, exact_gelus):
        blk.mlp.gelu = g
    diff_hf_tanh = (logits_tanh - hf_logits).abs().max().item()
    assert diff_hf_tanh < 1e-3, diff_hf_tanh
    same_argmax_tanh = bool((logits_tanh.argmax(-1) == hf_logits.argmax(-1)).all().item())

    next_id = int(logits_all[0, -1].argmax().item())
    next_tok = tokenizer.decode([next_id])

    # ---------- 2. parameter count ----------
    wte_n = model.transformer.wte.weight.numel()
    wpe_n = model.transformer.wpe.weight.numel()
    block_n = sum(p.numel() for p in b0.parameters())
    block_parts = [
        ("ln_1", sum(p.numel() for p in b0.ln_1.parameters())),
        ("attn.c_attn", sum(p.numel() for p in b0.attn.c_attn.parameters())),
        ("attn.c_proj", sum(p.numel() for p in b0.attn.c_proj.parameters())),
        ("ln_2", sum(p.numel() for p in b0.ln_2.parameters())),
        ("mlp.c_fc", sum(p.numel() for p in b0.mlp.c_fc.parameters())),
        ("mlp.c_proj", sum(p.numel() for p in b0.mlp.c_proj.parameters())),
    ]
    assert sum(n for _, n in block_parts) == block_n
    lnf_n = sum(p.numel() for p in model.transformer.ln_f.parameters())
    lm_head_n = model.lm_head.weight.numel()
    tied = model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr()
    tied_hf = model_hf.lm_head.weight.data_ptr() == model_hf.transformer.wte.weight.data_ptr()
    total = sum(p.numel() for p in model.parameters())  # parameters() yields a shared tensor once
    total_formula = wte_n + wpe_n + L * block_n + lnf_n
    total_hf = sum(p.numel() for p in model_hf.parameters())
    total_untied = total + lm_head_n
    assert tied and tied_hf
    assert total == total_formula == total_hf == EXPECTED_PARAMS, (total, total_formula, total_hf)

    # ---------- 4. FLOPs ----------
    # Weight matmuls per token: every Linear weight once (lm_head included, embeddings are lookups).
    matmul_w_block = sum(m.weight.numel() for m in (b0.attn.c_attn, b0.attn.c_proj, b0.mlp.c_fc, b0.mlp.c_proj))
    matmul_w = L * matmul_w_block + lm_head_n
    flops_2n = 2 * total
    flops_weights = 2 * matmul_w
    # Attention scores and weighted sum: one query against n keys and n values costs
    # 2 * 2 * n * C FLOPs per layer (all heads together). A forward over T tokens computes the
    # whole T x T score matrix and then masks the upper half, so it pays 4 * T * T * C per layer.
    flops_attn_prompt = 4 * T * T * C * L
    flops_formula_prompt = T * flops_weights + flops_attn_prompt

    _, flops_measured_prompt = count_flops(nanogpt_full_forward)
    assert flops_measured_prompt == flops_formula_prompt, (flops_measured_prompt, flops_formula_prompt)
    pos_last = cfg.block_size - 1
    flops_last_1024 = flops_weights + 4 * (pos_last + 1) * C * L

    # ---------- 5. prefill vs one decode step (Hugging Face, KV cache) ----------
    with torch.no_grad():
        prefill, flops_prefill = count_flops(
            lambda: model_hf(input_ids=idx, use_cache=True, output_attentions=True)
        )
        cache = prefill.cache
        k_prefill, v_prefill = cache_kv_shapes(cache, 0)
        n_cache_layers = len(cache.layers) if hasattr(cache, "layers") else L
        prefill_att = shape(prefill.attentions[0])
        prefill_logits = shape(prefill.logits)
        assert int(prefill.logits[0, -1].argmax().item()) == next_id

        step_ids = torch.tensor([[next_id]], dtype=torch.long, device=device)
        step_pos = torch.tensor([[T]], dtype=torch.long, device=device)
        decode, flops_decode = count_flops(
            lambda: model_hf(
                input_ids=step_ids, position_ids=step_pos, cache=cache,
                use_cache=True, output_attentions=True,
            )
        )
        k_decode, v_decode = cache_kv_shapes(decode.cache, 0)
        decode_att = shape(decode.attentions[0])
        decode_logits = shape(decode.logits)

        full = model_hf(input_ids=torch.cat([idx, step_ids], dim=1), use_cache=False)
        diff_decode = (decode.logits[0, -1] - full.logits[0, -1]).abs().max().item()
        assert diff_decode < 1e-3, diff_decode
        flops_full_recompute = count_flops(
            lambda: model_hf(input_ids=torch.cat([idx, step_ids], dim=1), use_cache=False)
        )[1]

    kv_bytes_per_token = 2 * L * C * 4  # K and V, every layer, fp32
    weight_bytes_fp32 = total * 4
    weight_bytes_bf16 = total * 2

    # ---------- output.txt ----------
    lines = []
    out = lines.append
    out("GPT-2 small forward pass, token IDs to logits (nanoGPT GPT, Hugging Face weights)")
    out("")
    out(f"Config: n_layer = {L}, n_head = {nh}, n_embd = C = {C}, head_size = {hs}, "
        f"vocab_size = V = {V}, block_size = {cfg.block_size}")
    out(f"Sentence: {SENTENCE!a}")
    out(f"Tokens (GPT-2 tokenizer), T = {T}:")
    for i, (tid, tok) in enumerate(zip(ids, tokens)):
        out(f"  {i:2d}  id {tid:5d}  {tok!a}")
    out("")
    out("1. Shapes, step by step (B = batch, T = tokens, C = 768, V = 50257):")
    rows = [
        ("idx (token IDs)", shape(idx), "(B, T)"),
        ("wte.weight (token table)", shape(model.transformer.wte.weight), "(V, C)"),
        ("tok_emb = wte(idx)", shape(tok_emb), "(B, T, C)"),
        ("wpe.weight (position table)", shape(model.transformer.wpe.weight), "(block_size, C)"),
        ("pos = arange(T)", shape(pos), "(T,)"),
        ("pos_emb = wpe(pos)", shape(pos_emb), "(T, C)"),
        ("x = tok_emb + pos_emb", x_embed_shape, "(B, T, C), pos_emb broadcast over B"),
    ]
    for desc, s_, axes in rows:
        out(f"  {desc:<30} {fmt_shape(s_):<16} {axes}")
    out("  Inside block 0 (every block has the same shapes):")
    q_shape = shape(q)
    inner_rows = [
        ("ln_1(x)", inner["ln_1"][1], "(B, T, C)"),
        ("c_attn: Linear 768 to 2304", inner["c_attn"][1], "(B, T, 3C), q k v side by side"),
        ("q, k, v after view + transpose", q_shape, "(B, nh, T, hs)"),
        ("att = softmax(mask(q k^T / 8))", inner["att"][1], "(B, nh, T, T)"),
        ("att @ v, heads merged, c_proj", inner["attn.c_proj"][1], "(B, T, C)"),
        # The two residual rows print the sublayer output shape (attn / mlp hooks); the add
        # x + sublayer(...) has no module and keeps exactly that shape.
        ("x = x + attn(ln_1(x))", inner["attn"][1], "(B, T, C)"),
        ("ln_2(x)", inner["ln_2"][1], "(B, T, C)"),
        ("c_fc: Linear 768 to 3072", inner["c_fc"][1], "(B, T, 4C)"),
        ("gelu", inner["gelu"][1], "(B, T, 4C)"),
        ("mlp c_proj: Linear 3072 to 768", inner["mlp.c_proj"][1], "(B, T, C)"),
        ("x = x + mlp(ln_2(x))", inner["mlp"][1], "(B, T, C)"),
    ]
    for desc, s_, axes in inner_rows:
        out(f"    {desc:<32} {fmt_shape(s_):<16} {axes}")
    out("  The 12 blocks (input and output read by forward hooks):")
    for i, (si, so) in enumerate(block_io):
        out(f"    h[{i:2d}]  in {fmt_shape(si)}  out {fmt_shape(so)}")
    out("  Every block keeps the shape; only the numbers in the residual stream change.")
    tail_rows = [
        ("ln_f(x)", shape(x_lnf), "(B, T, C)"),
        ("lm_head.weight", shape(model.lm_head.weight), "(V, C), the same tensor as wte.weight"),
        ("logits = lm_head(ln_f(x))", shape(logits_all), "(B, T, V)"),
        ("GPT.forward(idx) at inference", shape(logits_last), "(B, 1, V), last position only"),
    ]
    for desc, s_, axes in tail_rows:
        out(f"  {desc:<30} {fmt_shape(s_):<16} {axes}")
    out(f"  Row t of logits scores the token after position t. Highest score after {tokens[-1]!a}: "
        f"id {next_id} {next_tok!a}")
    out(f"  Check, last row of the full logits vs GPT.forward, max abs difference: {diff_self:.3e}")
    out("")
    out("2. Parameters:")
    out(f"  {'wte (token embedding)':<34} {wte_n:>12,}  {V} x {C}")
    out(f"  {'wpe (position embedding)':<34} {wpe_n:>12,}  {cfg.block_size} x {C}")
    out(f"  {'one block':<34} {block_n:>12,}")
    for name, n in block_parts:
        out(f"    {name:<32} {n:>12,}")
    out(f"  {'12 blocks':<34} {L * block_n:>12,}  12 x {block_n:,}")
    out(f"  {'ln_f':<34} {lnf_n:>12,}")
    out(f"  {'lm_head':<34} {0:>12,}  tied: lm_head.weight is wte.weight ({tied})")
    out(f"  {'total':<34} {total:>12,}")
    out(f"  Hugging Face GPT2LMHeadModel counts the same: {total_hf:,} (tied: {tied_hf})")
    out(f"  Counting lm_head as its own matrix would give {total_untied:,} "
        f"(+{lm_head_n:,}, {lm_head_n / total:.1%} of the real total)")
    out(f"  Without wpe (nanoGPT get_num_params default): {model.get_num_params():,}")
    out(f"  Weight memory: fp32 {weight_bytes_fp32:,} bytes ({weight_bytes_fp32 / 2**20:.1f} MiB), "
        f"bf16 {weight_bytes_bf16:,} bytes ({weight_bytes_bf16 / 2**20:.1f} MiB)")
    out("")
    out("3. Check against Hugging Face GPT2LMHeadModel (same revision, eager attention):")
    out(f"  logits shape: nanoGPT {fmt_shape(shape(logits_all))}, Hugging Face {fmt_shape(shape(hf_logits))}")
    out(f"  Hugging Face logits range from {hf_logit_range[0]:.2f} to {hf_logit_range[1]:.2f}")
    out(f"  {'nanoGPT as vendored (exact GELU)':<38} max abs difference {diff_hf:.3e}, "
        f"same top token at every position: {same_argmax}")
    out(f"  {'nanoGPT with tanh GELU (as GPT-2)':<38} max abs difference {diff_hf_tanh:.3e}, "
        f"same top token at every position: {same_argmax_tanh}")
    out("  The first gap comes from the GELU formula, the second is float32 rounding only.")
    out("")
    out("4. Forward FLOPs per token (1 multiply + 1 add = 2 FLOPs):")
    out(f"  {'Rule of thumb, 2 x parameters:':<40} {flops_2n:>13,}")
    out(f"  {'Weight matmuls only, 2 x ' + format(matmul_w, ',') + ':':<40} {flops_weights:>13,}")
    out("    (12 x 4 Linear weights per block, plus lm_head; wte and wpe are lookups, not matmuls)")
    out(f"  Attention adds 4 x n x C x 12 for a query that sees n tokens: {4 * C * L:,} per token seen")
    out("    (a T-token forward computes the full T x T scores, masked half included: 4 x T x T x C x 12)")
    out(f"  {'This sentence, T = ' + str(T) + ', formula:':<40} {flops_formula_prompt:>13,}")
    out(f"  {'Measured by torch FlopCounterMode:':<40} {flops_measured_prompt:>13,}  (equal: "
        f"{flops_measured_prompt == flops_formula_prompt})")
    out(f"  {'Per token on average:':<40} {flops_measured_prompt // T:>13,}")
    out(f"  {'Last token of a full 1024 context:':<40} {flops_last_1024:>13,}  "
        f"(attention share {(flops_last_1024 - flops_weights) / flops_last_1024:.1%})")
    out("")
    out("5. Prefill vs one decode step (Hugging Face, KV cache, layer 0 shown):")
    out(f"  {'':<26} {'prefill':<18} decode step")
    pd_rows = [
        ("input_ids", fmt_shape(shape(idx)), fmt_shape(shape(step_ids))),
        ("positions", f"0 to {T - 1}", f"{T}"),
        ("attention weights", fmt_shape(prefill_att), fmt_shape(decode_att)),
        ("K cache after the step", fmt_shape(k_prefill), fmt_shape(k_decode)),
        ("V cache after the step", fmt_shape(v_prefill), fmt_shape(v_decode)),
        ("logits", fmt_shape(prefill_logits), fmt_shape(decode_logits)),
        ("FLOPs (FlopCounterMode)", f"{flops_prefill:,}", f"{flops_decode:,}"),
    ]
    for name, a, b in pd_rows:
        out(f"  {name:<26} {a:<18} {b}")
    out(f"  Decode token fed in: id {next_id} {next_tok!a} (the highest-scoring token after the prefill)")
    out(f"  Cache: {n_cache_layers} layers x (K, V), each (B, nh, tokens so far, hs); "
        f"{kv_bytes_per_token:,} bytes per token in fp32")
    out(f"  Check, decode step vs full forward on {T + 1} tokens, last row, max abs difference: "
        f"{diff_decode:.3e}")
    out(f"  Without the cache, the same next-token logits cost {flops_full_recompute:,} FLOPs "
        f"({flops_full_recompute / flops_decode:.1f} x the decode step)")
    out(f"  FLOPs per parameter: prefill {flops_prefill / total:.2f} (spread over {T} tokens), "
        f"decode step {flops_decode / total:.2f} (one token)")
    out("")
    out(f"torch {torch.__version__.split('+')[0]}, transformers {transformers.__version__}, "
        f"nanoGPT {NANOGPT_COMMIT}, gpt2 revision {GPT2_REVISION}")
    text = "\n".join(lines) + "\n"

    # ---------- output.json ----------
    records = [
        {"name": "tokens", "type": "strings", "value": tokens},
        {"name": "token_ids", "type": "ints", "value": ids},
        {"name": "idx.shape", "type": "shape", "value": shape(idx)},
        {"name": "wte.weight.shape", "type": "shape", "value": shape(model.transformer.wte.weight)},
        {"name": "tok_emb.shape", "type": "shape", "value": shape(tok_emb)},
        {"name": "wpe.weight.shape", "type": "shape", "value": shape(model.transformer.wpe.weight)},
        {"name": "pos_emb.shape", "type": "shape", "value": shape(pos_emb)},
        {"name": "x_embed.shape", "type": "shape", "value": x_embed_shape},
        {"name": "block0.c_attn.shape", "type": "shape", "value": inner["c_attn"][1]},
        {"name": "block0.q.shape", "type": "shape", "value": q_shape},
        {"name": "block0.att.shape", "type": "shape", "value": inner["att"][1]},
        {"name": "block0.c_fc.shape", "type": "shape", "value": inner["c_fc"][1]},
        {"name": "blocks.in_shapes", "type": "ints", "value": [a for a, _ in block_io]},
        {"name": "blocks.out_shapes", "type": "ints", "value": [b for _, b in block_io]},
        {"name": "ln_f.shape", "type": "shape", "value": shape(x_lnf)},
        {"name": "lm_head.weight.shape", "type": "shape", "value": shape(model.lm_head.weight)},
        {"name": "logits.shape", "type": "shape", "value": shape(logits_all)},
        {"name": "logits_inference.shape", "type": "shape", "value": shape(logits_last)},
        {"name": "next_token_id", "type": "int", "value": next_id},
        {"name": "next_token", "type": "strings", "value": [next_tok]},
        {"name": "params.wte", "type": "int", "value": wte_n},
        {"name": "params.wpe", "type": "int", "value": wpe_n},
        {"name": "params.block", "type": "int", "value": block_n},
        {"name": "params.blocks", "type": "int", "value": L * block_n},
        {"name": "params.ln_f", "type": "int", "value": lnf_n},
        {"name": "params.total", "type": "int", "value": total},
        {"name": "params.total_if_untied", "type": "int", "value": total_untied},
        {"name": "params.tied", "type": "int", "value": int(tied)},
        {"name": "weight_bytes.fp32", "type": "int", "value": weight_bytes_fp32},
        {"name": "weight_bytes.bf16", "type": "int", "value": weight_bytes_bf16},
        {"name": "check.max_abs_diff_hf", "type": "float", "decimals": DECIMALS, "value": rnd(diff_hf)},
        {"name": "check.same_argmax_hf", "type": "int", "value": int(same_argmax)},
        {"name": "check.max_abs_diff_hf_tanh_gelu", "type": "float", "decimals": 6, "value": round(diff_hf_tanh, 6) + 0.0},
        {"name": "check.same_argmax_hf_tanh_gelu", "type": "int", "value": int(same_argmax_tanh)},
        {"name": "flops.two_n", "type": "int", "value": flops_2n},
        {"name": "flops.weights_per_token", "type": "int", "value": flops_weights},
        {"name": "flops.prompt_formula", "type": "int", "value": flops_formula_prompt},
        {"name": "flops.prompt_measured", "type": "int", "value": flops_measured_prompt},
        {"name": "flops.last_token_1024", "type": "int", "value": flops_last_1024},
        {"name": "prefill.input_ids.shape", "type": "shape", "value": shape(idx)},
        {"name": "prefill.att.shape", "type": "shape", "value": prefill_att},
        {"name": "prefill.k_cache.shape", "type": "shape", "value": k_prefill},
        {"name": "prefill.logits.shape", "type": "shape", "value": prefill_logits},
        {"name": "prefill.flops", "type": "int", "value": flops_prefill},
        {"name": "decode.input_ids.shape", "type": "shape", "value": shape(step_ids)},
        {"name": "decode.att.shape", "type": "shape", "value": decode_att},
        {"name": "decode.k_cache.shape", "type": "shape", "value": k_decode},
        {"name": "decode.logits.shape", "type": "shape", "value": decode_logits},
        {"name": "decode.flops", "type": "int", "value": flops_decode},
        {"name": "decode.flops_without_cache", "type": "int", "value": flops_full_recompute},
        {"name": "check.max_abs_diff_decode", "type": "float", "decimals": DECIMALS, "value": rnd(diff_decode)},
        {"name": "kv_bytes_per_token.fp32", "type": "int", "value": kv_bytes_per_token},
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
