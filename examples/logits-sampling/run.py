# Logits and sampling in the real GPT-2 small (L2 lesson code).
#
# Run from the repository root:
#
#     uv run python examples/logits-sampling/run.py
#
# What it does:
#   1. Builds nanoGPT's GPT (vendored, unmodified, commit 3adf61e) with the GPT-2 small config and
#      copies the Hugging Face "gpt2" weights at a pinned revision into it, the same way nanoGPT's
#      GPT.from_pretrained does (Conv1D weights transposed).
#   2. Computes logits for every position of a prompt (shape [1, T, 50257]) and checks that the
#      last row equals what nanoGPT's own forward returns, which only runs lm_head on the last
#      position (model.py lines 189 and 190).
#   3. Shows that a logit is a dot product with a row of the (tied) token embedding matrix.
#   4. Softmax over the last position: top 10 tokens; temperature 0.5, 1.0, 1.5; top-k cut.
#   5. Generates 8 tokens greedily and 8 tokens by sampling (temperature 1.0, top-k 50) with a
#      seeded torch.Generator on the CPU, following the loop in GPT.generate (model.py lines
#      305 to 330).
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
PROMPT = "Hello, I'm a language model,"
SEED = 1337
TOP_N = 10
TEMPERATURES = [0.5, 1.0, 1.5]
TEMP_TOP = 5
TOP_K_SMALL = 5
TOP_K = 50
NEW_TOKENS = 8
SAMPLE_TEMPERATURE = 1.0
DECIMALS = 4

HERE = Path(__file__).resolve().parent
VENDORED_MODEL = HERE.parent / "_vendor" / "nanogpt" / "model.py"

torch.manual_seed(SEED)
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


def hidden_states(model, idx):
    """GPT.forward (model.py lines 170 to 182) up to and including ln_f: shape (B, T, C)."""
    _, t = idx.size()
    pos = torch.arange(0, t, dtype=torch.long, device=device)
    x = model.transformer.drop(model.transformer.wte(idx) + model.transformer.wpe(pos))
    for block in model.transformer.h:
        x = block(x)
    return model.transformer.ln_f(x)


def last_logits(model, idx):
    """nanoGPT's own forward without targets: lm_head on the last position only, (B, 1, V)."""
    logits, _ = model(idx)
    return logits


def generate(model, idx, steps, temperature=None, top_k=None, generator=None):
    """The loop of GPT.generate (model.py lines 312 to 328).

    temperature=None or 0 means greedy (argmax): dividing by 0 would turn every logit into -inf.
    Otherwise the sampling step is the same as nanoGPT's, except that torch.multinomial gets an
    explicit, seeded torch.Generator.
    Returns, per step, the input length, the logits shape, the chosen id and its probability.
    """
    trace = []
    for _ in range(steps):
        logits = last_logits(model, idx)  # (1, 1, V): only the last position
        step_shape = list(logits.shape)
        logits = logits[:, -1, :]  # (1, V)
        if not temperature:  # None or 0: greedy
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature  # model.py line 318
            if top_k is not None:  # model.py lines 320 to 322
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            probs = F.softmax(logits, dim=-1)  # model.py line 324
            idx_next = torch.multinomial(probs, num_samples=1, generator=generator)  # line 326
        chosen = idx_next.item()
        trace.append(dict(input_len=idx.size(1), shape=step_shape, id=chosen, prob=probs[0, chosen].item()))
        idx = torch.cat((idx, idx_next), dim=1)  # model.py line 328
    return trace


def rnd(t):
    """Round a tensor (or float) to DECIMALS and return plain Python floats."""
    if isinstance(t, torch.Tensor):
        t = t.tolist()
    if isinstance(t, list):
        return [rnd(v) for v in t]
    return round(float(t), DECIMALS) + 0.0


def fmt_shape(s):
    return "[" + ", ".join(str(n) for n in s) + "]"


def main():
    nanogpt = load_nanogpt()
    model = build_gpt2_small(nanogpt)
    tokenizer = AutoTokenizer.from_pretrained(GPT2_MODEL, revision=GPT2_REVISION)

    def tok(i):
        return tokenizer.decode([i])

    ids = tokenizer.encode(PROMPT)
    tokens = [tok(i) for i in ids]
    T = len(ids)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    V = model.config.vocab_size

    with torch.no_grad():
        # ---------- logits for every position vs nanoGPT's last-position forward ----------
        h = hidden_states(model, idx)  # (1, T, 768)
        W = model.lm_head.weight  # (V, 768), the same Parameter as transformer.wte.weight
        tied = W is model.transformer.wte.weight
        logits_all = model.lm_head(h)  # (1, T, V)
        logits_model = last_logits(model, idx)  # (1, 1, V)
        diff_last = (logits_all[:, -1, :] - logits_model[:, -1, :]).abs().max().item()
        assert diff_last < 1e-3, diff_last  # float32 rounding: different matmul shapes, logits near -100

        z = logits_all[0, -1, :]  # (V,) the only row the next token needs
        h_last = h[0, -1, :]  # (768,)

        # Row t of logits_all scores the token at position t + 1.
        position_rows = []
        for t in range(T):
            guess = int(torch.argmax(logits_all[0, t]).item())
            actual = ids[t + 1] if t + 1 < T else None
            position_rows.append((t, guess, actual))

        # ---------- softmax and top 10 ----------
        probs = F.softmax(z, dim=-1)
        top_p, top_i = torch.topk(probs, TOP_N)
        top_ids = top_i.tolist()
        top1 = top_ids[0]
        dot = torch.dot(h_last, model.transformer.wte.weight[top1]).item()
        dot_diff = abs(dot - z[top1].item())
        assert dot_diff < 1e-3, dot_diff
        prob_sum = probs.sum().item()
        entropy = -(probs * torch.log(probs.clamp_min(1e-30))).sum().item()

        # ---------- temperature ----------
        temp_ids = top_ids[:TEMP_TOP]
        temp_table = {}
        temp_stats = {}
        for temp in TEMPERATURES:
            p = F.softmax(z / temp, dim=-1)
            temp_table[temp] = [p[i].item() for i in temp_ids]
            order_same = torch.topk(p, TEMP_TOP).indices.tolist() == temp_ids
            ent = -(p * torch.log(p.clamp_min(1e-30))).sum().item()
            temp_stats[temp] = dict(mass=sum(temp_table[temp]), entropy=ent, order_same=order_same)

        # ---------- top-k (same masking as model.py lines 320 to 322) ----------
        def top_k_probs(k):
            logits = z.clone().unsqueeze(0)
            v, _ = torch.topk(logits, k)
            logits[logits < v[:, [-1]]] = -float("Inf")
            return F.softmax(logits, dim=-1)[0]

        pk_small = top_k_probs(TOP_K_SMALL)
        pk_small_ids = top_ids[:TOP_K_SMALL]
        kept_small = int((pk_small > 0).sum().item())
        mass_small = probs[pk_small_ids].sum().item()
        pk = top_k_probs(TOP_K)
        kept = int((pk > 0).sum().item())
        mass_k = torch.topk(probs, TOP_K).values.sum().item()

        # ---------- generation: greedy vs seeded sampling ----------
        greedy = generate(model, idx.clone(), NEW_TOKENS)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(SEED)
        sampled = generate(model, idx.clone(), NEW_TOKENS, temperature=SAMPLE_TEMPERATURE,
                           top_k=TOP_K, generator=gen)

    greedy_ids = [s["id"] for s in greedy]
    sampled_ids = [s["id"] for s in sampled]
    greedy_text = tokenizer.decode(greedy_ids)
    sampled_text = tokenizer.decode(sampled_ids)

    # ---------- output.txt ----------
    lines = []
    out = lines.append
    out("Logits and sampling in GPT-2 small (nanoGPT GPT, pinned Hugging Face weights)")
    out("")
    out(f"Prompt: {PROMPT!a}")
    out(f"Tokens (GPT-2 tokenizer), T = {T}:")
    for i, (tid, t_) in enumerate(zip(ids, tokens)):
        out(f"  {i:2d}  id {tid:5d}  {t_!a}")
    out("")
    out("Shapes (B = batch, T = tokens, C = n_embd, V = vocab_size):")
    shape_rows = [
        ("token ids", "idx", list(idx.shape), "(B, T)"),
        ("ln_f output, last layer", "h", list(h.shape), "(B, T, C)"),
        ("lm_head.weight (tied to wte)", "W", list(W.shape), "(V, C)"),
        ("lm_head(h), every position", "logits", list(logits_all.shape), "(B, T, V)"),
        ("nanoGPT forward, no targets", "logits", list(logits_model.shape), "(B, 1, V)"),
        ("last position only", "z", list(z.shape), "(V,)"),
    ]
    for desc, name, s_, axes in shape_rows:
        out(f"  {desc:<30} {name + '.shape':<14} = {fmt_shape(s_):<15} {axes}")
    out(f"  lm_head.weight is transformer.wte.weight: {tied}")
    out(f"  max abs difference, lm_head(h)[:, -1] vs nanoGPT forward: {diff_last:.1e}")
    out(f"  (float32 rounding: one matmul over T rows vs one over 1 row; |logits| reach {z.abs().max().item():.0f})")
    out("")
    out("Why only the last position: row t of the logits scores the token at position t + 1.")
    out("  pos  token            top-1 guess for next     actual next")
    for t, guess, actual in position_rows:
        actual_s = ascii(tok(actual)) if actual is not None else "(unknown: this is the one we sample)"
        out(f"  {t:3d}  {tokens[t]!a:<16} {tok(guess)!a:<24} {actual_s}")
    out(f"  Rows 0 to {T - 2} predict tokens the prompt already contains; only row {T - 1} is new.")
    out("")
    out(f"A logit is a dot product: z[{top1}] = h[-1] . wte[{top1}]")
    out(f"  h[-1] . wte[{top1}] = {dot:.{DECIMALS}f}, z[{top1}] = {z[top1].item():.{DECIMALS}f}, "
        f"abs difference {dot_diff:.1e}")
    out("")
    out(f"softmax(z), top {TOP_N} of {V} tokens:")
    out("  rank     id  token          logit    prob")
    for r, (i, p) in enumerate(zip(top_ids, top_p.tolist()), start=1):
        out(f"  {r:4d}  {i:5d}  {tok(i)!a:<12} {z[i].item():8.{DECIMALS}f}  {p:.{DECIMALS}f}")
    out(f"  top {TOP_N} mass = {top_p.sum().item():.{DECIMALS}f}, sum over all {V} = {prob_sum:.{DECIMALS}f}, "
        f"entropy = {entropy:.{DECIMALS}f} nats")
    out("")
    out(f"Temperature: softmax(z / temperature), the same {TEMP_TOP} tokens:")
    header = "  token        " + "".join(f"  T={temp:<5}" for temp in TEMPERATURES)
    out(header.rstrip())
    for j, i in enumerate(temp_ids):
        row = "".join(f"  {temp_table[temp][j]:.{DECIMALS}f} " for temp in TEMPERATURES)
        out(f"  {tok(i)!a:<12}" + row.rstrip())
    out(f"  top {TEMP_TOP} mass " + "".join(f"  {temp_stats[temp]['mass']:.{DECIMALS}f} " for temp in TEMPERATURES).rstrip())
    out("  entropy    " + "".join(f"  {temp_stats[temp]['entropy']:.{DECIMALS}f} " for temp in TEMPERATURES).rstrip())
    out(f"  order of the top {TEMP_TOP} unchanged: "
        + ", ".join(f"T={temp} {temp_stats[temp]['order_same']}" for temp in TEMPERATURES))
    out("  Lower temperature sharpens the distribution, higher flattens it; the ranking never changes.")
    out("")
    out(f"Top-k: keep the k largest logits, set the rest to -inf, softmax again (k = {TOP_K_SMALL}):")
    out("  token        before   after")
    for i in pk_small_ids:
        out(f"  {tok(i)!a:<12} {probs[i].item():.{DECIMALS}f}   {pk_small[i].item():.{DECIMALS}f}")
    out(f"  tokens with nonzero probability: {V} before, {kept_small} after")
    out(f"  after = before / {mass_small:.{DECIMALS}f} (the mass the {TOP_K_SMALL} kept tokens had)")
    out(f"  With k = {TOP_K}: {kept} tokens kept, they held {mass_k:.{DECIMALS}f} of the original mass.")
    out("")
    out(f"Generation, {NEW_TOKENS} new tokens, one forward per token on the whole sequence (no KV cache):")
    out("  greedy: argmax at every step")
    out(f"  sampled: temperature {SAMPLE_TEMPERATURE}, top-k {TOP_K}, torch.Generator(cpu) seeded with {SEED}")
    out("  prob = probability of the chosen token in the distribution it was drawn from")
    out(f"  (greedy: full softmax; sampled: after temperature and top-k {TOP_K}, renormalized)")
    out("  step  input T  logits.shape     greedy (prob)            sampled (prob)")
    for n, (g, s) in enumerate(zip(greedy, sampled), start=1):
        g_s = f"{tok(g['id'])!a} ({g['prob']:.{DECIMALS}f})"
        s_s = f"{tok(s['id'])!a} ({s['prob']:.{DECIMALS}f})"
        out(f"  {n:4d}  {g['input_len']:7d}  {fmt_shape(g['shape']):<15}  {g_s:<24} {s_s}")
    out(f"  greedy:  {PROMPT + greedy_text!a}")
    out(f"  sampled: {PROMPT + sampled_text!a}")
    out("  Greedy is the same on every run by construction; the sampled text depends on the seed.")
    out("  The input grows by one token per step, but each forward still keeps only the last row.")
    out("")
    out(f"torch {torch.__version__.split('+')[0]}, transformers {transformers.__version__}, "
        f"nanoGPT {NANOGPT_COMMIT}, gpt2 revision {GPT2_REVISION}")
    text = "\n".join(lines) + "\n"

    # ---------- output.json ----------
    records = [
        {"name": "prompt", "type": "strings", "value": [PROMPT]},
        {"name": "tokens", "type": "strings", "value": tokens},
        {"name": "token_ids", "type": "ints", "value": ids},
        {"name": "idx.shape", "type": "shape", "value": list(idx.shape)},
        {"name": "h.shape", "type": "shape", "value": list(h.shape)},
        {"name": "lm_head.weight.shape", "type": "shape", "value": list(W.shape)},
        {"name": "logits_all.shape", "type": "shape", "value": list(logits_all.shape)},
        {"name": "logits_model.shape", "type": "shape", "value": list(logits_model.shape)},
        {"name": "z.shape", "type": "shape", "value": list(z.shape)},
        {"name": "weights_tied", "type": "int", "value": int(tied)},
        {"name": "check.last_row_matches", "type": "int", "value": int(diff_last < 1e-3)},
        {"name": "position.top1_ids", "type": "ints", "value": [g for _, g, _ in position_rows]},
        {"name": "dot.token_id", "type": "int", "value": top1},
        {"name": "dot.value", "type": "float", "decimals": DECIMALS, "value": rnd(dot)},
        {"name": f"top{TOP_N}.ids", "type": "ints", "value": top_ids},
        {"name": f"top{TOP_N}.tokens", "type": "strings", "value": [tok(i) for i in top_ids]},
        {"name": f"top{TOP_N}.logits", "type": "floats", "decimals": DECIMALS, "value": rnd([z[i].item() for i in top_ids])},
        {"name": f"top{TOP_N}.probs", "type": "floats", "decimals": DECIMALS, "value": rnd(top_p)},
        {"name": "entropy", "type": "float", "decimals": DECIMALS, "value": rnd(entropy)},
    ]
    for temp in TEMPERATURES:
        records.append({"name": f"temperature.{temp}.top{TEMP_TOP}_probs", "type": "floats", "decimals": DECIMALS,
                        "value": rnd(temp_table[temp])})
        records.append({"name": f"temperature.{temp}.entropy", "type": "float", "decimals": DECIMALS,
                        "value": rnd(temp_stats[temp]["entropy"])})
    records += [
        {"name": f"top_k.{TOP_K_SMALL}.probs", "type": "floats", "decimals": DECIMALS,
         "value": rnd([pk_small[i].item() for i in pk_small_ids])},
        {"name": f"top_k.{TOP_K_SMALL}.kept", "type": "int", "value": kept_small},
        {"name": f"top_k.{TOP_K}.kept", "type": "int", "value": kept},
        {"name": f"top_k.{TOP_K}.mass", "type": "float", "decimals": DECIMALS, "value": rnd(mass_k)},
        {"name": "greedy.ids", "type": "ints", "value": greedy_ids},
        {"name": "greedy.text", "type": "strings", "value": [greedy_text]},
        {"name": "greedy.probs", "type": "floats", "decimals": DECIMALS, "value": rnd([s["prob"] for s in greedy])},
        {"name": "sampled.ids", "type": "ints", "value": sampled_ids},
        {"name": "sampled.text", "type": "strings", "value": [sampled_text]},
        {"name": "sampled.probs", "type": "floats", "decimals": DECIMALS, "value": rnd([s["prob"] for s in sampled])},
        {"name": "generation.step_logits_shape", "type": "shape", "value": greedy[0]["shape"]},
    ]
    payload = {
        "version": 1,
        "records": records,
        "meta": {
            "torch": torch.__version__.split("+")[0],
            "transformers": transformers.__version__,
            "nanogpt_commit": NANOGPT_COMMIT,
            "gpt2_revision": GPT2_REVISION,
            "seed": SEED,
        },
    }

    (HERE / "output.txt").write_text(text, encoding="ascii")
    (HERE / "output.json").write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
    print(text, end="")


if __name__ == "__main__":
    main()
