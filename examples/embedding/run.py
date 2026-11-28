# Token embedding in the real GPT-2 small: lookup table, shapes, parameter count, weight tying (L2 lesson code).
#
# Run from the repository root:
#
#     uv run python examples/embedding/run.py
#
# What it does:
#   1. Builds nanoGPT's GPT (vendored, unmodified, commit 3adf61e) with the GPT-2 small config and
#      copies the Hugging Face "gpt2" weights at a pinned revision into it, the same way nanoGPT's
#      GPT.from_pretrained does (Conv1D weights transposed).
#   2. Turns a sentence into token IDs and looks them up in wte (model.py line 177): each ID picks
#      one row of a 50257 x 768 table.
#   3. Shows that the lookup is a matrix multiplication: one-hot(idx) @ wte.weight gives the same
#      numbers, bit for bit.
#   4. Prints the shapes and parameter counts of wte and wpe and their share of the whole model.
#   5. Checks weight tying (model.py line 138): lm_head.weight and wte.weight are one tensor, and the
#      model's logits equal ln_f(h) @ wte.weight^T.
#   6. Prints the first 8 of the 768 numbers for each token.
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
SENTENCE = "The cat sat on the mat"
SHOW_DIMS = 8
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
    Returns the nanoGPT model and whether the Hugging Face model also ties lm_head to wte.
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
    hf_tied = model_hf.lm_head.weight is model_hf.transformer.wte.weight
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
    return model, hf_tied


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


def main():
    nanogpt = load_nanogpt()
    model, hf_tied = build_gpt2_small(nanogpt)
    wte = model.transformer.wte
    wpe = model.transformer.wpe
    lm_head = model.lm_head
    vocab_size, n_embd = wte.weight.shape
    block_size = wpe.weight.shape[0]

    tokenizer = AutoTokenizer.from_pretrained(GPT2_MODEL, revision=GPT2_REVISION)
    ids = tokenizer.encode(SENTENCE)
    tokens = [tokenizer.decode([i]) for i in ids]
    T = len(ids)
    idx = torch.tensor([ids], dtype=torch.long, device=device)  # (B, T)

    with torch.no_grad():
        # 1. Lookup: model.py line 177, tok_emb = self.transformer.wte(idx)
        tok_emb = wte(idx)  # (B, T, C)
        by_index = wte.weight[idx]  # plain row indexing of the same table
        lookup_equals_index = torch.equal(tok_emb, by_index)

        # 2. The same lookup as a matrix multiplication with one-hot rows.
        one_hot = F.one_hot(idx, num_classes=vocab_size).to(wte.weight.dtype)  # (B, T, vocab)
        via_matmul = one_hot @ wte.weight  # (B, T, vocab) @ (vocab, C) -> (B, T, C)
        onehot_diff = (via_matmul - tok_emb).abs().max().item()
        onehot_equal = torch.equal(via_matmul, tok_emb)
        assert onehot_equal, onehot_diff
        ones_per_row = one_hot.sum(dim=-1)  # every row has exactly one 1
        assert torch.equal(ones_per_row, torch.ones_like(ones_per_row))

        # 3. Token embedding plus position embedding: model.py lines 176 to 179.
        pos = torch.arange(0, T, dtype=torch.long, device=device)
        pos_emb = wpe(pos)  # (T, C)
        x = tok_emb + pos_emb  # (B, T, C), broadcast over B (dropout is identity in eval mode)

        # 4. Weight tying: model.py line 138, self.transformer.wte.weight = self.lm_head.weight
        tied = lm_head.weight is wte.weight
        same_storage = lm_head.weight.data_ptr() == wte.weight.data_ptr()
        h = x
        for block in model.transformer.h:
            h = block(h)
        h = model.transformer.ln_f(h)  # (B, T, C)
        logits_manual = h[:, [-1], :] @ wte.weight.t()  # (B, 1, C) @ (C, vocab) -> (B, 1, vocab)
        logits_model, _ = model(idx)  # inference path: lm_head on the last position only (line 190)
        logits_diff = (logits_manual - logits_model).abs().max().item()
        assert logits_diff < 1e-4, logits_diff
        top_id = int(logits_model[0, -1].argmax())

    # Parameter counts. model.parameters() yields a shared tensor once, so the tied table counts once.
    n_wte = wte.weight.numel()
    n_wpe = wpe.weight.numel()
    n_total = sum(p.numel() for p in model.parameters())
    n_untied = n_total + lm_head.weight.numel()
    share_wte = n_wte / n_total
    bytes_fp32 = n_wte * 4
    bytes_bf16 = n_wte * 2

    first = rnd(tok_emb[0, :, :SHOW_DIMS])

    # ---------- output.txt ----------
    tok_w = max(len(repr(t)) for t in tokens)
    lines = []
    out = lines.append
    out("Token embedding in GPT-2 small (nanoGPT GPT, Hugging Face gpt2 weights)")
    out("")
    out(f"Sentence: {SENTENCE!r}")
    out(f"Tokens (GPT-2 tokenizer), T = {T}:")
    for i, (tid, tok) in enumerate(zip(ids, tokens)):
        out(f"  {i:2d}  id {tid:5d}  {tok!r}")
    out("'The' and ' the' are different tokens, so they read different rows of the table.")
    out("")
    out("Lookup: wte(idx) picks row idx[b, t] of wte.weight")
    out(f"  idx.shape        = {fmt_shape(shape(idx)):<16} (B, T)")
    out(f"  wte.weight.shape = {fmt_shape(shape(wte.weight)):<16} (vocab_size, n_embd)")
    out(f"  tok_emb.shape    = {fmt_shape(shape(tok_emb)):<16} (B, T, n_embd)")
    out(f"  wte(idx) equals wte.weight[idx] exactly: {lookup_equals_index}")
    out("")
    out("Lookup as matrix multiplication: one_hot(idx) @ wte.weight")
    out(f"  one_hot.shape    = {fmt_shape(shape(one_hot)):<16} (B, T, vocab_size), one 1.0 per row")
    out(f"  {fmt_shape(shape(one_hot))} @ {fmt_shape(shape(wte.weight))} -> {fmt_shape(shape(via_matmul))}")
    out(f"  max abs difference vs wte(idx): {onehot_diff:.1f}")
    out(f"  bit-for-bit equal: {onehot_equal}")
    out("")
    out("Shapes and parameter counts")
    out(f"  wte (token embedding)    {fmt_shape(shape(wte.weight)):<12} = {n_wte:>11,} parameters")
    out(f"  wpe (position embedding) {fmt_shape(shape(wpe.weight)):<12} = {n_wpe:>11,} parameters")
    out(f"  pos_emb.shape = {fmt_shape(shape(pos_emb))} (T, n_embd); x = tok_emb + pos_emb, x.shape = {fmt_shape(shape(x))}")
    out(f"  whole model (tied weights counted once): {n_total:,} parameters")
    out(f"  wte share of the whole model: {share_wte * 100:.2f}%")
    out(f"  wte size: {bytes_fp32:,} bytes in fp32, {bytes_bf16:,} bytes in bf16")
    out("")
    out("Weight tying: lm_head reuses the embedding table")
    out(f"  lm_head.weight.shape = {fmt_shape(shape(lm_head.weight))}, Linear({n_embd} -> {vocab_size}), no bias")
    out(f"  lm_head.weight is wte.weight: {tied}")
    out(f"  same storage (data_ptr equal): {same_storage}")
    out(f"  Hugging Face GPT2LMHeadModel ties them too: {hf_tied}")
    out(f"  logits from model(idx).shape = {fmt_shape(shape(logits_model))} (B, 1, vocab_size), last position only")
    out(f"  max abs difference vs ln_f(h)[:, -1] @ wte.weight.T: {logits_diff:.3e}")
    out(f"  most likely next token after {SENTENCE!r}: id {top_id} {tokenizer.decode([top_id])!r}")
    out(f"  without tying the model would have {n_untied:,} parameters ({n_untied - n_total:,} more)")
    out("")
    out(f"First {SHOW_DIMS} of {n_embd} numbers of each token's embedding (rows of wte.weight):")
    for i, (tid, tok) in enumerate(zip(ids, tokens)):
        vals = " ".join(f"{v:+.{DECIMALS}f}" for v in first[i])
        out(f"  {tok!r:<{tok_w}}  row {tid:5d}  {vals}")
    out("")
    out(f"torch {torch.__version__.split('+')[0]}, transformers {transformers.__version__}, "
        f"nanoGPT {NANOGPT_COMMIT}, gpt2 revision {GPT2_REVISION}")
    text = "\n".join(lines) + "\n"

    # ---------- output.json ----------
    records = [
        {"name": "tokens", "type": "strings", "value": tokens},
        {"name": "token_ids", "type": "ints", "value": ids},
        {"name": "idx.shape", "type": "shape", "value": shape(idx)},
        {"name": "wte.weight.shape", "type": "shape", "value": shape(wte.weight)},
        {"name": "tok_emb.shape", "type": "shape", "value": shape(tok_emb)},
        {"name": "check.lookup_equals_index", "type": "int", "value": int(lookup_equals_index)},
        {"name": "one_hot.shape", "type": "shape", "value": shape(one_hot)},
        {"name": "check.onehot_max_abs_diff", "type": "float", "decimals": DECIMALS, "value": rnd(onehot_diff)},
        {"name": "check.onehot_bit_equal", "type": "int", "value": int(onehot_equal)},
        {"name": "wpe.weight.shape", "type": "shape", "value": shape(wpe.weight)},
        {"name": "pos_emb.shape", "type": "shape", "value": shape(pos_emb)},
        {"name": "x.shape", "type": "shape", "value": shape(x)},
        {"name": "params.wte", "type": "int", "value": n_wte},
        {"name": "params.wpe", "type": "int", "value": n_wpe},
        {"name": "params.total", "type": "int", "value": n_total},
        {"name": "params.wte_share", "type": "float", "decimals": DECIMALS, "value": rnd(share_wte)},
        {"name": "bytes.wte_fp32", "type": "int", "value": bytes_fp32},
        {"name": "bytes.wte_bf16", "type": "int", "value": bytes_bf16},
        {"name": "lm_head.weight.shape", "type": "shape", "value": shape(lm_head.weight)},
        {"name": "tying.is_same_tensor", "type": "int", "value": int(tied)},
        {"name": "tying.same_storage", "type": "int", "value": int(same_storage)},
        {"name": "tying.hf_tied", "type": "int", "value": int(hf_tied)},
        {"name": "logits.shape", "type": "shape", "value": shape(logits_model)},
        {"name": "check.logits_max_abs_diff", "type": "float", "decimals": DECIMALS, "value": rnd(logits_diff)},
        {"name": "logits.top_id", "type": "int", "value": top_id},
        {"name": "params.untied", "type": "int", "value": n_untied},
        {"name": "tok_emb_first8", "type": "floats", "decimals": DECIMALS, "value": first},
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
