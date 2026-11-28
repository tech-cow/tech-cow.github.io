# Positional encoding inside the real GPT-2 small (L2 lesson code).
#
# Run from the repository root:
#
#     uv run python examples/positional-encoding/run.py
#
# What it does:
#   1. Builds nanoGPT's GPT (vendored, unmodified, commit 3adf61e) with the GPT-2 small config and
#      copies the Hugging Face "gpt2" weights at a pinned revision into it, the same way nanoGPT's
#      GPT.from_pretrained does (Conv1D weights transposed).
#   2. Shows the shapes of x = wte(idx) + wpe(pos), the input of block 0 (model.py lines 177 to 179).
#   3. Feeds two sentences that contain the same tokens in a different order into block 0's
#      attention, once without wpe and once with wpe, and measures whether the outputs are just a
#      reordering of each other (permutation equivariance).
#   4. Computes the sinusoidal positional encoding of "Attention Is All You Need" (Section 3.5)
#      with d_model = 768 for comparison with the learned wpe table.
#   5. Shows that wpe has exactly block_size = 1024 rows, so position 1024 does not exist.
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
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoConfig, AutoTokenizer, GPT2LMHeadModel

GPT2_MODEL = "gpt2"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
NANOGPT_COMMIT = "3adf61e154c3fe3fca428ad6bc3818b27a3b8291"
SENTENCE_A = "the dog chased the cat and"
SENTENCE_B = "the cat chased the dog and"
TRACKED_TOKEN = " dog"
DECIMALS = 4
EQUAL_ATOL = 1e-5  # "equal" means equal up to float32 rounding (summation order changes)

SIN_D_MODEL = 768  # same width as GPT-2 small so the two tables line up
SIN_POSITIONS = list(range(6))
SIN_DIMS = [0, 1, 2, 3, 766, 767]
SIN_OFFSET = 4
SIN_START_POSITIONS = [0, 7, 100, 1000]
SIN_FAR_POSITION = 1024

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


def attend(attn, x, causal):
    """Block attention with the module's own weights (model.py lines 53 to 75).

    causal=True is exactly CausalSelfAttention.forward on the explicit path.
    causal=False skips the mask (line 68): every token sees every token, the "set" view.
    """
    B, T, C = x.size()
    q, k, v = attn.c_attn(x).split(attn.n_embd, dim=2)
    k = k.view(B, T, attn.n_head, C // attn.n_head).transpose(1, 2)
    q = q.view(B, T, attn.n_head, C // attn.n_head).transpose(1, 2)
    v = v.view(B, T, attn.n_head, C // attn.n_head).transpose(1, 2)
    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
    if causal:
        att = att.masked_fill(attn.bias[:, :, :T, :T] == 0, float("-inf"))
    att = F.softmax(att, dim=-1)
    y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
    return attn.c_proj(y)


def sinusoidal(positions, d_model):
    """Section 3.5: PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(pos / 10000^(2i/d))."""
    pos = torch.tensor(positions, dtype=torch.float64)[:, None]
    two_i = torch.arange(0, d_model, 2, dtype=torch.float64)
    angle = pos / torch.pow(torch.tensor(10000.0, dtype=torch.float64), two_i / d_model)
    pe = torch.zeros(len(positions), d_model, dtype=torch.float64)
    pe[:, 0::2] = torch.sin(angle)
    pe[:, 1::2] = torch.cos(angle)
    return pe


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


def fmt_vec(values):
    return " ".join(f"{v:{DECIMALS + 4}.{DECIMALS}f}" for v in values)


def main():
    nanogpt = load_nanogpt()
    model = build_gpt2_small(nanogpt)
    block_size = model.config.block_size
    wte = model.transformer.wte
    wpe = model.transformer.wpe
    block0 = model.transformer.h[0]
    use_explicit_attention(block0.attn, block_size)  # only block 0's attention is used below
    hf_config = AutoConfig.from_pretrained(GPT2_MODEL, revision=GPT2_REVISION)

    tokenizer = AutoTokenizer.from_pretrained(GPT2_MODEL, revision=GPT2_REVISION)
    ids_a = tokenizer.encode(SENTENCE_A)
    ids_b = tokenizer.encode(SENTENCE_B)
    tokens_a = [tokenizer.decode([i]) for i in ids_a]
    tokens_b = [tokenizer.decode([i]) for i in ids_b]
    T = len(ids_a)
    # Explicit checks (not assert) so they still run under python -O.
    if sorted(ids_a) != sorted(ids_b):
        raise ValueError("the two sentences must hold the same tokens")
    if ids_a == ids_b:
        raise ValueError("the two sentences must differ in token order")
    if ids_a[-1] != ids_b[-1]:
        raise ValueError("the last token must be the same for the causal check")
    if TRACKED_TOKEN not in tokens_a:
        raise ValueError(f"TRACKED_TOKEN {TRACKED_TOKEN!r} must appear in both sentences")
    # perm[j] = position in sentence A of the token at position j of sentence B.
    perm = []
    used = set()
    for tid in ids_b:
        j = next(i for i, a in enumerate(ids_a) if a == tid and i not in used)
        used.add(j)
        perm.append(j)
    if [ids_a[j] for j in perm] != ids_b:
        raise RuntimeError("permutation does not map sentence A onto sentence B")
    moved = [j for j, p in enumerate(perm) if p != j]
    dog_a = tokens_a.index(TRACKED_TOKEN)
    dog_b = perm.index(dog_a)  # the same token (same id) in sentence B, found through perm

    with torch.no_grad():
        idx_a = torch.tensor([ids_a], dtype=torch.long, device=device)
        idx_b = torch.tensor([ids_b], dtype=torch.long, device=device)
        pos = torch.arange(0, T, dtype=torch.long, device=device)  # model.py line 174
        tok_emb = wte(idx_a)  # line 177, (B, T, C)
        pos_emb = wpe(pos)  # line 178, (T, C)
        x_embed = tok_emb + pos_emb  # line 179, (B, T, C) + (T, C) broadcasts over B

        # The causal path of attend() must be the module's own forward.
        x_check = block0.ln_1(x_embed)
        check_diff = (attend(block0.attn, x_check, causal=True) - block0.attn(x_check)).abs().max().item()
        assert check_diff < 1e-5, check_diff

        def block0_inputs(idx, with_wpe):
            e = wte(idx)
            if with_wpe:
                e = e + wpe(pos)
            return block0.ln_1(e)

        results = {}
        for with_wpe in (False, True):
            xa = block0_inputs(idx_a, with_wpe)
            xb = block0_inputs(idx_b, with_wpe)
            full_a = attend(block0.attn, xa, causal=False)[0]
            full_b = attend(block0.attn, xb, causal=False)[0]
            caus_a = attend(block0.attn, xa, causal=True)[0]
            caus_b = attend(block0.attn, xb, causal=True)[0]
            results[with_wpe] = dict(
                full_diff=(full_b - full_a[perm]).abs().max().item(),
                last_diff=(caus_b[-1] - caus_a[-1]).abs().max().item(),
                dog_a=full_a[dog_a, :4],
                dog_b=full_b[dog_b, :4],
            )

        wpe_norms = wpe.weight[: len(SIN_POSITIONS)].norm(dim=-1)
        wte_norm_mean = wte(idx_a)[0].norm(dim=-1).mean().item()
        wpe_rows = wpe.weight[SIN_POSITIONS][:, SIN_DIMS]

    sin_pe = sinusoidal(SIN_POSITIONS, SIN_D_MODEL)
    sin_rows = sin_pe[:, SIN_DIMS]
    wavelengths = [2 * math.pi * 10000 ** ((d - d % 2) / SIN_D_MODEL) for d in SIN_DIMS]
    pair_pe = sinusoidal([p for s in SIN_START_POSITIONS for p in (s, s + SIN_OFFSET)], SIN_D_MODEL)
    rel_dots = [float(pair_pe[2 * i] @ pair_pe[2 * i + 1]) for i in range(len(SIN_START_POSITIONS))]
    sin_far = sinusoidal([SIN_FAR_POSITION], SIN_D_MODEL)[0, :4]

    # Position 1024 does not exist in GPT-2.
    long_idx = torch.zeros((1, block_size + 1), dtype=torch.long, device=device)
    try:
        with torch.no_grad():
            model(long_idx)
        long_error = "no error"
    except (AssertionError, IndexError) as e:  # IndexError from wpe when python -O strips the assert
        long_error = f"{type(e).__name__}: {e}"
    try:
        with torch.no_grad():
            wpe(torch.tensor([block_size], dtype=torch.long, device=device))
        wpe_error = "no error"
    except IndexError as e:
        wpe_error = f"IndexError: {e}"

    def verdict(diff):
        return "equal" if diff < EQUAL_ATOL else "different"

    # ---------- output.txt ----------
    lines = []
    out = lines.append
    out("Positional encoding in GPT-2 small (nanoGPT GPT, learned wpe table)")
    out("")
    out("1. The two embedding tables")
    out(f"  wte.weight.shape = {fmt_shape(shape(wte.weight)):<13} (vocab_size, n_embd): one row per token id")
    out(f"  wpe.weight.shape = {fmt_shape(shape(wpe.weight)):<13} (block_size, n_embd): one row per position")
    out(f"  config.block_size = {block_size}, Hugging Face config n_positions = {hf_config.n_positions}")
    out("")
    out(f"2. x = wte(idx) + wpe(pos) for {SENTENCE_A!r}, T = {T}")
    for i, (tid, tok) in enumerate(zip(ids_a, tokens_a)):
        out(f"  pos {i}  id {tid:5d}  {tok!r}")
    shape_rows = [
        ("idx", shape(idx_a), "(B, T)"),
        ("pos = arange(T)", shape(pos), "(T)"),
        ("tok_emb = wte(idx)", shape(tok_emb), "(B, T, C)"),
        ("pos_emb = wpe(pos)", shape(pos_emb), "(T, C)"),
        ("x = tok_emb + pos_emb", shape(x_embed), "(B, T, C), pos_emb broadcast over B"),
    ]
    for name, s_, axes in shape_rows:
        out(f"  {name:<22} {fmt_shape(s_):<12} {axes}")
    out(f"  norm of wpe rows 0 to {len(SIN_POSITIONS) - 1}: " + " ".join(f"{v:.{DECIMALS}f}" for v in wpe_norms.tolist()))
    out(f"  mean norm of the {T} wte rows above: {wte_norm_mean:.{DECIMALS}f}")
    out("")
    out("3. Same tokens, different order, through block 0 attention")
    out(f"  A = {tokens_a}")
    out(f"  B = {tokens_b}")
    if len(moved) == 2:
        out(f"  B is A with positions {moved[0]} and {moved[1]} swapped: B[j] = A[perm[j]], perm = {perm}")
    else:
        out(f"  B is A reordered (positions {moved} moved): B[j] = A[perm[j]], perm = {perm}")
    out(f"  'equal' means max abs difference < {EQUAL_ATOL:.0e} (float32 rounding only).")
    out("")
    out("  Without the causal mask (every token sees every token):")
    for with_wpe in (False, True):
        r = results[with_wpe]
        label = "with wpe   " if with_wpe else "without wpe"
        out(f"    {label}  max |out_B - out_A[perm]| = {r['full_diff']:.{DECIMALS}f}  -> {verdict(r['full_diff'])}")
    out("    Without wpe the output is the same set of vectors, only reordered: attention is")
    out("    permutation equivariant. With wpe the outputs change, so the order is visible.")
    out("")
    out(f"  Output of {TRACKED_TOKEN!r} (first 4 of 768 dims), A position {dog_a} vs B position {dog_b}:")
    for with_wpe in (False, True):
        r = results[with_wpe]
        label = "with wpe   " if with_wpe else "without wpe"
        out(f"    {label}  A: {fmt_vec(r['dog_a'].tolist())}")
        out(f"    {'':<11}  B: {fmt_vec(r['dog_b'].tolist())}")
    out("")
    out(f"  With the causal mask (GPT-2's real attention), last token {tokens_a[-1]!r}:")
    for with_wpe in (False, True):
        r = results[with_wpe]
        label = "with wpe   " if with_wpe else "without wpe"
        out(f"    {label}  max |out_B[-1] - out_A[-1]| = {r['last_diff']:.{DECIMALS}f}  -> {verdict(r['last_diff'])}")
    out("    The last token attends to all T tokens, so without wpe it only sees a set and cannot")
    out("    tell 'dog chased cat' from 'cat chased dog'. Earlier tokens see different prefixes,")
    out("    so the mask alone already breaks the symmetry for them; the last token isolates the effect.")
    out(f"  Check: attend(causal=True) vs nanoGPT CausalSelfAttention.forward, max abs diff = {check_diff:.{DECIMALS}f}")
    out("")
    out(f"4. Sinusoidal encoding from the paper (Section 3.5), d_model = {SIN_D_MODEL}")
    out("  PE(pos, 2i) = sin(pos / 10000^(2i/d_model)),  PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))")
    header = "".join(f"{'dim ' + str(d):>{DECIMALS + 5}}" for d in SIN_DIMS)
    out(f"  {'':<8}{header}")
    out(f"  {'period':<8}" + "".join(f"{w:>{DECIMALS + 5}.1f}" for w in wavelengths))
    for p, row in zip(SIN_POSITIONS, sin_rows.tolist()):
        out(f"  {'pos ' + str(p):<8}" + "".join(f"{v:>{DECIMALS + 5}.{DECIMALS}f}" for v in row))
    out("  GPT-2 learned wpe at the same positions and dims (trained, no formula):")
    for p, row in zip(SIN_POSITIONS, wpe_rows.tolist()):
        out(f"  {'pos ' + str(p):<8}" + "".join(f"{v:>{DECIMALS + 5}.{DECIMALS}f}" for v in row))
    out(f"  Sinusoidal PE(p) . PE(p + {SIN_OFFSET}) depends only on the offset {SIN_OFFSET}, not on p:")
    for s, d in zip(SIN_START_POSITIONS, rel_dots):
        out(f"    p = {s:<5} {d:.{DECIMALS}f}")
    out(f"  Sinusoidal PE has a value for any position, e.g. pos {SIN_FAR_POSITION}, dims 0 to 3: "
        + " ".join(f"{v:.{DECIMALS}f}" for v in sin_far.tolist()))
    out("")
    out(f"5. {block_size} is the maximum context length of GPT-2")
    out(f"  wpe has {wpe.weight.shape[0]} rows: positions 0 to {wpe.weight.shape[0] - 1}.")
    out(f"  model(idx) with T = {block_size + 1}: {long_error}")
    out(f"  wpe(tensor([{block_size}])): {wpe_error}")
    out("  nanoGPT's generate crops the context to the last block_size tokens (model.py line 314).")
    out("")
    out(f"torch {torch.__version__.split('+')[0]}, transformers {transformers.__version__}, "
        f"nanoGPT {NANOGPT_COMMIT}, gpt2 revision {GPT2_REVISION}")
    text = "\n".join(lines) + "\n"

    # ---------- output.json ----------
    records = [
        {"name": "wte.weight.shape", "type": "shape", "value": shape(wte.weight)},
        {"name": "wpe.weight.shape", "type": "shape", "value": shape(wpe.weight)},
        {"name": "config.block_size", "type": "int", "value": int(block_size)},
        {"name": "hf.n_positions", "type": "int", "value": int(hf_config.n_positions)},
        {"name": "tokens_a", "type": "strings", "value": tokens_a},
        {"name": "token_ids_a", "type": "ints", "value": ids_a},
        {"name": "tokens_b", "type": "strings", "value": tokens_b},
        {"name": "token_ids_b", "type": "ints", "value": ids_b},
        {"name": "perm", "type": "ints", "value": perm},
        {"name": "idx.shape", "type": "shape", "value": shape(idx_a)},
        {"name": "pos.shape", "type": "shape", "value": shape(pos)},
        {"name": "tok_emb.shape", "type": "shape", "value": shape(tok_emb)},
        {"name": "pos_emb.shape", "type": "shape", "value": shape(pos_emb)},
        {"name": "x.shape", "type": "shape", "value": shape(x_embed)},
        {"name": "wpe_norms", "type": "floats", "decimals": DECIMALS, "value": rnd(wpe_norms)},
        {"name": "wte_norm_mean", "type": "float", "decimals": DECIMALS, "value": rnd(wte_norm_mean)},
        {"name": "nowpe.full_diff", "type": "float", "decimals": DECIMALS, "value": rnd(results[False]["full_diff"])},
        {"name": "wpe.full_diff", "type": "float", "decimals": DECIMALS, "value": rnd(results[True]["full_diff"])},
        {"name": "nowpe.full_verdict", "type": "strings", "value": [verdict(results[False]["full_diff"])]},
        {"name": "wpe.full_verdict", "type": "strings", "value": [verdict(results[True]["full_diff"])]},
        {"name": "tracked_token", "type": "strings", "value": [TRACKED_TOKEN]},
        {"name": "nowpe.dog_a", "type": "floats", "decimals": DECIMALS, "value": rnd(results[False]["dog_a"])},
        {"name": "nowpe.dog_b", "type": "floats", "decimals": DECIMALS, "value": rnd(results[False]["dog_b"])},
        {"name": "wpe.dog_a", "type": "floats", "decimals": DECIMALS, "value": rnd(results[True]["dog_a"])},
        {"name": "wpe.dog_b", "type": "floats", "decimals": DECIMALS, "value": rnd(results[True]["dog_b"])},
        {"name": "nowpe.last_diff", "type": "float", "decimals": DECIMALS, "value": rnd(results[False]["last_diff"])},
        {"name": "wpe.last_diff", "type": "float", "decimals": DECIMALS, "value": rnd(results[True]["last_diff"])},
        {"name": "nowpe.last_verdict", "type": "strings", "value": [verdict(results[False]["last_diff"])]},
        {"name": "wpe.last_verdict", "type": "strings", "value": [verdict(results[True]["last_diff"])]},
        {"name": "check.max_abs_diff", "type": "float", "decimals": DECIMALS, "value": rnd(check_diff)},
        {"name": "sin.dims", "type": "ints", "value": SIN_DIMS},
        {"name": "sin.periods", "type": "floats", "decimals": 1, "value": [round(w, 1) + 0.0 for w in wavelengths]},
        {"name": "sin.rows", "type": "floats", "decimals": DECIMALS, "value": rnd(sin_rows)},
        {"name": "wpe.rows", "type": "floats", "decimals": DECIMALS, "value": rnd(wpe_rows)},
        {"name": "sin.rel_dots", "type": "floats", "decimals": DECIMALS, "value": rnd(rel_dots)},
        {"name": "sin.far", "type": "floats", "decimals": DECIMALS, "value": rnd(sin_far)},
        {"name": "error.long_input", "type": "strings", "value": [long_error]},
        {"name": "error.wpe_index", "type": "strings", "value": [wpe_error]},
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

    write_outputs({
        HERE / "output.txt": text,
        HERE / "output.json": json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
    })
    print(text, end="")


def write_outputs(files):
    """Write every file to a unique temporary file first, then rename them all.

    A failed run never truncates the committed outputs and never leaves a temporary file behind.
    """
    tmps = {}
    try:
        for path, text in files.items():
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
            tmps[path] = tmp
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            os.chmod(tmp, 0o644)  # mkstemp creates 0600
        for path, tmp in tmps.items():
            os.replace(tmp, path)
    finally:
        for tmp in tmps.values():
            if os.path.exists(tmp):
                os.remove(tmp)


if __name__ == "__main__":
    main()
