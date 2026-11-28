# MLP, residual stream and LayerNorm, inside the real GPT-2 small (L2 lesson code).
#
# Run from the repository root:
#
#     uv run python examples/mlp-residual/run.py
#
# What it does:
#   1. Builds nanoGPT's GPT (vendored, unmodified, commit 3adf61e) with the GPT-2 small config
#      and copies the Hugging Face "gpt2" weights at a pinned revision into it, the same way
#      nanoGPT's GPT.from_pretrained does (Conv1D weights transposed).
#   2. Recomputes block 0's MLP (c_fc, GELU, c_proj) one line at a time, prints every shape and
#      checks the result against the module's own forward.
#   3. Compares GELU (exact and tanh approximation) with ReLU on a few inputs.
#   4. Runs the 12 blocks by hand, x = x + attn(ln_1(x)) and x = x + mlp(ln_2(x)), records the
#      size of the residual stream and of each update, and checks the logits against GPT.forward.
#   5. Shows what ln_1 does to each token: mean and variance before, after normalizing, and
#      after the learned gain and bias.
#   6. Counts the parameters and weight matmul FLOPs of one block: MLP versus attention.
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
PROBE_TOKEN = " cat"
ACT_INPUTS = [-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0]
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


def mlp_step_by_step(mlp, x):
    """Block 0 MLP recomputed with the module's own weights, one model.py line at a time."""
    h = mlp.c_fc(x)  # line 88, Linear 768 -> 3072
    a = mlp.gelu(h)  # line 89, nn.GELU() (exact, erf based)
    y = mlp.c_proj(a)  # line 90, Linear 3072 -> 768
    y = mlp.dropout(y)  # line 91 (identity in eval mode)
    return h, a, y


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


def numel(*tensors):
    return sum(t.numel() for t in tensors if t is not None)


def main():
    nanogpt = load_nanogpt()
    model = build_gpt2_small(nanogpt)
    cfg = model.config
    for block in model.transformer.h:
        use_explicit_attention(block.attn, cfg.block_size)

    tokenizer = AutoTokenizer.from_pretrained(GPT2_MODEL, revision=GPT2_REVISION)
    ids = tokenizer.encode(SENTENCE)
    tokens = [tokenizer.decode([i]) for i in ids]
    T = len(ids)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    probe = tokens.index(PROBE_TOKEN)

    with torch.no_grad():
        # ---------- 1. block 0 MLP, step by step ----------
        pos = torch.arange(0, T, dtype=torch.long, device=device)
        x_embed = model.transformer.wte(idx) + model.transformer.wpe(pos)  # model.py lines 177 to 179
        block0 = model.transformer.h[0]
        x_mid0 = x_embed + block0.attn(block0.ln_1(x_embed))  # Block.forward line 104
        mlp_in = block0.ln_2(x_mid0)  # line 105, input of the MLP
        h, a, y = mlp_step_by_step(block0.mlp, mlp_in)
        module_y = block0.mlp(mlp_in)
        max_diff_mlp = (y - module_y).abs().max().item()
        assert max_diff_mlp < 1e-5, max_diff_mlp
        # The original GPT-2 used the tanh approximation of GELU; nanoGPT uses exact GELU.
        y_tanh = block0.mlp.c_proj(F.gelu(h, approximate="tanh"))
        max_diff_gelu_tanh = (y - y_tanh).abs().max().item()
        pos_share = (a[0] > 0).float().mean(dim=-1)  # per token, share of 3072 units with output > 0
        neg_floor = a.min().item()

        # ---------- 2. GELU versus ReLU ----------
        xs = torch.tensor(ACT_INPUTS)
        act_rows = [
            ("GELU (exact)", F.gelu(xs)),
            ("GELU (tanh)", F.gelu(xs, approximate="tanh")),
            ("ReLU", F.relu(xs)),
        ]

        # ---------- 3. residual stream through 12 blocks ----------
        rows = []
        x = x_embed
        for layer, block in enumerate(model.transformer.h):
            x_in = x
            attn_out = block.attn(block.ln_1(x))
            x = x + attn_out  # model.py line 104
            mlp_out = block.mlp(block.ln_2(x))
            x = x + mlp_out  # model.py line 105
            n_in = x_in[0].norm(dim=-1)
            rows.append(dict(
                layer=layer,
                tok0=n_in[0].item(),
                rest=n_in[1:].mean().item(),
                attn=attn_out[0, 1:].norm(dim=-1).mean().item(),
                mlp=mlp_out[0, 1:].norm(dim=-1).mean().item(),
            ))
        n_final = x[0].norm(dim=-1)
        final_tok0 = n_final[0].item()
        final_rest = n_final[1:].mean().item()
        # GPT.forward applies lm_head to the last position only (model.py line 190); do the same,
        # so both sides run the same matmul shapes.
        logits_manual = model.lm_head(model.transformer.ln_f(x)[:, [-1], :])
        logits_model, _ = model(idx)
        max_diff_logits = (logits_manual - logits_model).abs().max().item()
        assert max_diff_logits < 1e-3, max_diff_logits

        # ---------- 4. what ln_1 does to each token ----------
        ln1 = block0.ln_1
        x0 = x_embed[0]
        before_mean = x0.mean(dim=-1)
        before_var = x0.var(dim=-1, unbiased=False)
        xhat = (x0 - before_mean[:, None]) / torch.sqrt(before_var[:, None] + 1e-5)
        xhat_mean = xhat.mean(dim=-1)
        xhat_var = xhat.var(dim=-1, unbiased=False)
        after = ln1(x_embed)[0]
        affine_check = (xhat * ln1.weight + ln1.bias - after).abs().max().item()
        assert affine_check < 1e-4, affine_check
        after_mean = after.mean(dim=-1)
        after_var = after.var(dim=-1, unbiased=False)

    # ---------- 5. parameters and FLOPs of one block ----------
    blk = model.transformer.h[0]
    p_attn = numel(blk.attn.c_attn.weight, blk.attn.c_attn.bias, blk.attn.c_proj.weight, blk.attn.c_proj.bias)
    p_mlp = numel(blk.mlp.c_fc.weight, blk.mlp.c_fc.bias, blk.mlp.c_proj.weight, blk.mlp.c_proj.bias)
    p_ln = numel(blk.ln_1.weight, blk.ln_1.bias, blk.ln_2.weight, blk.ln_2.bias)
    p_block = sum(p.numel() for p in blk.parameters())
    assert p_block == p_attn + p_mlp + p_ln
    C = cfg.n_embd
    f_attn_w = 2 * (blk.attn.c_attn.weight.numel() + blk.attn.c_proj.weight.numel())  # per token
    f_attn_qk_av = 2 * 2 * T * C  # q @ k^T and att @ v, per token, at most T keys
    f_mlp = 2 * (blk.mlp.c_fc.weight.numel() + blk.mlp.c_proj.weight.numel())  # per token
    share_params = p_mlp / p_block
    share_params_am = p_mlp / (p_mlp + p_attn)
    share_flops = f_mlp / (f_mlp + f_attn_w + f_attn_qk_av)

    # ---------- output.txt ----------
    lines = []
    out = lines.append
    out("MLP, residual stream and LayerNorm in GPT-2 small (nanoGPT Block)")
    out("")
    out(f"Sentence: {SENTENCE!r}")
    out(f"Tokens (GPT-2 tokenizer), T = {T}:")
    for i, (tid, tok) in enumerate(zip(ids, tokens)):
        out(f"  {i:2d}  id {tid:5d}  {tok!r}")
    out("")
    out("1. Layer 0 MLP, step by step (B = batch, T = tokens, C = 768):")
    shape_rows = [
        ("x = x + attn(ln_1(x)), block 0", "x", shape(x_mid0), "(B, T, C)"),
        ("ln_2(x), input of the MLP", "x", shape(mlp_in), "(B, T, C)"),
        ("c_fc(x): Linear 768 to 3072", "h", shape(h), "(B, T, 4C)"),
        ("gelu(h)", "a", shape(a), "(B, T, 4C)"),
        ("c_proj(a): Linear 3072 to 768", "y", shape(y), "(B, T, C)"),
    ]
    for desc, name, s_, axes in shape_rows:
        out(f"  {desc:<33} {name + '.shape':<9} = {fmt_shape(s_):<14} {axes}")
    out(f"  c_fc.weight.shape   = {fmt_shape(shape(block0.mlp.c_fc.weight))}  (out, in) as stored by nn.Linear")
    out(f"  c_proj.weight.shape = {fmt_shape(shape(block0.mlp.c_proj.weight))}")
    out("  Every token goes through the same weights on its own; T only rides along as a batch axis.")
    out(f"  Share of the 3072 hidden units with gelu output > 0, token {tokens[probe]!r}: "
        f"{pos_share[probe].item():.{DECIMALS}f}")
    out(f"  Same share averaged over all {T} tokens: {pos_share.mean().item():.{DECIMALS}f}")
    out(f"  Smallest gelu output anywhere in layer 0: {neg_floor:.{DECIMALS}f} (GELU dips just below 0)")
    out(f"  Check, step by step vs MLP.forward, max abs difference: {max_diff_mlp:.3e}")
    out(f"  Exact GELU vs tanh GELU (original GPT-2), max abs difference in y: {max_diff_gelu_tanh:.3e}")
    out("")
    out("2. GELU vs ReLU on a few inputs:")
    out(f"  {'x':<14}" + " ".join(f"{v:>8.1f}" for v in ACT_INPUTS))
    for name, vals in act_rows:
        out(f"  {name:<14}" + " ".join(f"{v:>8.{DECIMALS}f}" for v in vals.tolist()))
    out("  ReLU cuts every negative input to 0; GELU lets small negatives through, smallest about -0.17.")
    out("")
    out("3. Residual stream through the 12 blocks (L2 norm of a token's 768-dim vector):")
    out(f"  'rest' = mean ||x|| over tokens 1 to {T - 1}; 'attn update' and 'mlp update' = mean norm")
    out(f"  of what each sublayer adds, over the same tokens 1 to {T - 1} (token 0 excluded)")
    out(f"  {'layer':>5} {'||x|| token 0':>14} {'||x|| rest':>11} {'attn update':>12} {'mlp update':>11}")
    for r in rows:
        out(f"  {r['layer']:>5d} {r['tok0']:>14.2f} {r['rest']:>11.2f} {r['attn']:>12.2f} {r['mlp']:>11.2f}")
    out(f"  {'out':>5} {final_tok0:>14.2f} {final_rest:>11.2f}   (after block 11, before ln_f)")
    out("  Each block only adds to x; nothing overwrites it. Token 0 grows far larger than the rest")
    out("  through block 11, and the update added by block 11 brings it back down.")
    out(f"  Check, hand-written loop + ln_f + lm_head vs GPT.forward logits, max abs difference: "
        f"{max_diff_logits:.3e}")
    out("")
    out("4. ln_1 of block 0, per token (mean and variance over the 768 features, biased variance):")
    out(f"  {'token':<12} {'mean in':>9} {'var in':>9} {'mean norm':>10} {'var norm':>9} "
        f"{'mean out':>9} {'var out':>9}")
    for i in range(T):
        out(f"  {tokens[i]!r:<12} {before_mean[i].item():>9.4f} {before_var[i].item():>9.4f} "
            f"{xhat_mean[i].item():>10.4f} {xhat_var[i].item():>9.4f} "
            f"{after_mean[i].item():>9.4f} {after_var[i].item():>9.4f}")
    out("  in   = wte + wpe, the input of block 0")
    out("  norm = (x - mean) / sqrt(var + 1e-5): mean 0 and variance about 1 for every token")
    out("  out  = norm * ln_1.weight + ln_1.bias, the learned gain and bias move it away from 0 and 1")
    out("")
    out("5. One block: parameters and weight matmul FLOPs")
    out(f"  attention (c_attn + c_proj, with biases): {p_attn:>10,d} parameters")
    out(f"  MLP       (c_fc + c_proj, with biases):   {p_mlp:>10,d} parameters")
    out(f"  LayerNorm (ln_1 + ln_2):                  {p_ln:>10,d} parameters")
    out(f"  block total:                              {p_block:>10,d} parameters")
    out(f"  MLP share of the block: {share_params:.{DECIMALS}f}; of attention + MLP: {share_params_am:.{DECIMALS}f}")
    out(f"  FLOPs per token, T = {T}: MLP {f_mlp:,d}; attention weights {f_attn_w:,d}; "
        f"q @ k^T and att @ v over all {T} keys {f_attn_qk_av:,d}")
    out(f"  MLP share of these FLOPs at T = {T}: {share_flops:.{DECIMALS}f} "
        "(the attention score part grows with T)")
    out("")
    out(f"torch {torch.__version__.split('+')[0]}, transformers {transformers.__version__}, "
        f"nanoGPT {NANOGPT_COMMIT}, gpt2 revision {GPT2_REVISION}")
    text = "\n".join(lines) + "\n"

    # ---------- output.json ----------
    records = [
        {"name": "tokens", "type": "strings", "value": tokens},
        {"name": "token_ids", "type": "ints", "value": ids},
        {"name": "mlp.x.shape", "type": "shape", "value": shape(x_mid0)},
        {"name": "mlp.ln_2.shape", "type": "shape", "value": shape(mlp_in)},
        {"name": "mlp.c_fc.shape", "type": "shape", "value": shape(h)},
        {"name": "mlp.gelu.shape", "type": "shape", "value": shape(a)},
        {"name": "mlp.c_proj.shape", "type": "shape", "value": shape(y)},
        {"name": "mlp.c_fc.weight.shape", "type": "shape", "value": shape(block0.mlp.c_fc.weight)},
        {"name": "mlp.c_proj.weight.shape", "type": "shape", "value": shape(block0.mlp.c_proj.weight)},
        {"name": "mlp.positive_share", "type": "floats", "decimals": DECIMALS, "value": rnd(pos_share)},
        {"name": "mlp.gelu_min", "type": "float", "decimals": DECIMALS, "value": rnd(neg_floor)},
        {"name": "mlp.check.max_abs_diff", "type": "float", "decimals": DECIMALS, "value": rnd(max_diff_mlp)},
        {"name": "mlp.gelu_tanh.max_abs_diff", "type": "float", "decimals": DECIMALS,
         "value": rnd(max_diff_gelu_tanh)},
        {"name": "act.inputs", "type": "floats", "decimals": DECIMALS, "value": rnd(xs)},
        {"name": "act.gelu", "type": "floats", "decimals": DECIMALS, "value": rnd(act_rows[0][1])},
        {"name": "act.gelu_tanh", "type": "floats", "decimals": DECIMALS, "value": rnd(act_rows[1][1])},
        {"name": "act.relu", "type": "floats", "decimals": DECIMALS, "value": rnd(act_rows[2][1])},
        {"name": "resid.norm_token0", "type": "floats", "decimals": 2,
         "value": [round(r["tok0"], 2) + 0.0 for r in rows] + [round(final_tok0, 2) + 0.0]},
        {"name": "resid.norm_rest", "type": "floats", "decimals": 2,
         "value": [round(r["rest"], 2) + 0.0 for r in rows] + [round(final_rest, 2) + 0.0]},
        {"name": "resid.attn_update", "type": "floats", "decimals": 2,
         "value": [round(r["attn"], 2) + 0.0 for r in rows]},
        {"name": "resid.mlp_update", "type": "floats", "decimals": 2,
         "value": [round(r["mlp"], 2) + 0.0 for r in rows]},
        {"name": "resid.check.max_abs_diff_logits", "type": "float", "decimals": DECIMALS,
         "value": rnd(max_diff_logits)},
        {"name": "ln_1.mean_in", "type": "floats", "decimals": DECIMALS, "value": rnd(before_mean)},
        {"name": "ln_1.var_in", "type": "floats", "decimals": DECIMALS, "value": rnd(before_var)},
        {"name": "ln_1.mean_norm", "type": "floats", "decimals": DECIMALS, "value": rnd(xhat_mean)},
        {"name": "ln_1.var_norm", "type": "floats", "decimals": DECIMALS, "value": rnd(xhat_var)},
        {"name": "ln_1.mean_out", "type": "floats", "decimals": DECIMALS, "value": rnd(after_mean)},
        {"name": "ln_1.var_out", "type": "floats", "decimals": DECIMALS, "value": rnd(after_var)},
        {"name": "params.attn", "type": "int", "value": p_attn},
        {"name": "params.mlp", "type": "int", "value": p_mlp},
        {"name": "params.ln", "type": "int", "value": p_ln},
        {"name": "params.block", "type": "int", "value": p_block},
        {"name": "params.mlp_share_block", "type": "float", "decimals": DECIMALS, "value": rnd(share_params)},
        {"name": "params.mlp_share_attn_mlp", "type": "float", "decimals": DECIMALS,
         "value": rnd(share_params_am)},
        {"name": "flops.mlp_per_token", "type": "int", "value": f_mlp},
        {"name": "flops.attn_weights_per_token", "type": "int", "value": f_attn_w},
        {"name": "flops.attn_scores_per_token", "type": "int", "value": f_attn_qk_av},
        {"name": "flops.mlp_share", "type": "float", "decimals": DECIMALS, "value": rnd(share_flops)},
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
