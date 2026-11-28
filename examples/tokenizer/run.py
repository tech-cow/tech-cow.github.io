# The GPT-2 tokenizer, taken apart (L2 lesson code).
#
# Run from the repository root:
#
#     uv run python examples/tokenizer/run.py
#
# What it does:
#   1. Loads the GPT-2 tokenizer from Hugging Face at a pinned revision and cuts a few texts into
#      tokens, printing every token id and the bytes it stands for.
#   2. Reads GPT-2's own merges.txt (same revision) and runs a minimal byte level BPE loop on one
#      word, printing every merge (the pair, its rank, the line of merges.txt), then checks that the
#      minimal loop gives exactly the tokenizer's ids for every sample text.
#   3. Counts tokens for the same sentence in English and in Chinese and turns the count into the
#      number of positions prefill has to compute and the KV cache GPT-2 small would hold.
#   4. Shows that a string prefix is not always a token prefix, which matters for prefix caching,
#      and that single tokens can be incomplete UTF-8, which matters for streaming detokenization.
#   5. Explains vocab_size = 50257 = 256 byte tokens + 50000 merges + 1 special token, and the
#      padded 50304 in nanoGPT's GPTConfig (vendored, unmodified, commit 3adf61e).
#
# Writes output.txt and output.json next to this file and prints output.txt to stdout.
# CPU only, seeded, deterministic algorithms, one thread: two runs give identical files.

import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import regex
import torch
import transformers
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoTokenizer

GPT2_MODEL = "gpt2"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
NANOGPT_COMMIT = "3adf61e154c3fe3fca428ad6bc3818b27a3b8291"

# The pre-tokenization pattern of GPT-2 (openai/gpt-2 commit 9b63575, src/encoder.py line 53). Text is first
# split into chunks with it; BPE never merges across two chunks.
GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

SAMPLES = [
    ("english", "Hello world! Tokenizers turn text into integers."),
    ("case and leading space", "egg Egg EGG I have an egg."),
    ("numbers", "1234 + 5678 = 6912"),
    ("code indentation", "def f(x):\n        return x"),
    ("chinese", "你好，世界！"),
]
BPE_WORD = " tokenization"
BPE_WORD_ZH = "天气"
PAIRS = [
    ("The weather is nice today, so let's go for a walk in the park.", "今天天气很好，我们去公园散步吧。"),
    ("Large language models read text in units of tokens.", "大语言模型以词元为单位读取文本。"),
]
PREFIX_CASES = [
    ("The capital of France is", "The capital of France is Paris."),
    ("Hello wor", "Hello world"),
    ("unbelievab", "unbelievable"),
]
STREAM_TEXT = "模型"
KV_BYTES_PER_VALUE = 2  # fp16/bf16, how inference engines usually store the KV cache

HERE = Path(__file__).resolve().parent
VENDORED_MODEL = HERE.parent / "_vendor" / "nanogpt" / "model.py"

torch.manual_seed(1337)
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
transformers.utils.logging.set_verbosity_error()
transformers.utils.logging.disable_progress_bar()


def load_nanogpt():
    """Import the vendored nanoGPT model.py by file path (it is never edited)."""
    sys.dont_write_bytecode = True  # keep the vendored folder free of __pycache__
    spec = importlib.util.spec_from_file_location("nanogpt_model", VENDORED_MODEL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bytes_to_unicode():
    """GPT-2's reversible byte to character table (openai/gpt-2 src/encoder.py, lines 8 to 28).

    Printable bytes map to themselves; the other 68 bytes (space, control bytes, ...) map to
    characters from 256 upward, so a space becomes 'G' with a dot above (U+0120) in merges.txt.
    The order of this table is also the order of token ids 0 to 255.
    """
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) \
        + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


BYTE_ENCODER = bytes_to_unicode()
BYTE_DECODER = {c: b for b, c in BYTE_ENCODER.items()}


def symbol_bytes(symbol):
    """The raw bytes behind one BPE symbol written with the byte to character table."""
    return bytes(BYTE_DECODER[c] for c in symbol)


def show_bytes(raw):
    """Readable form of a token's bytes: the text if it is valid UTF-8, else <hex bytes>."""
    try:
        return repr(raw.decode("utf-8"))
    except UnicodeDecodeError:
        return "<" + " ".join(f"{b:02x}" for b in raw) + ">"


def load_merges(path):
    """merges.txt: a version line, then one merge per line, 'left right', in rank order."""
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    assert lines[0].startswith("#version"), lines[0]
    merges = [tuple(line.split(" ")) for line in lines[1:] if line]
    ranks = {pair: rank for rank, pair in enumerate(merges)}
    return merges, ranks


def bpe(chunk, ranks, steps=None):
    """Minimal byte level BPE on one pre-tokenized chunk.

    Start from one symbol per byte. Repeatedly take the adjacent pair with the lowest rank (the
    merge learned earliest), merge every occurrence of it left to right, and stop when no adjacent
    pair is in the merge table. Same loop as Encoder.bpe in openai/gpt-2 src/encoder.py
    (lines 55 to 94).
    """
    word = [BYTE_ENCODER[b] for b in chunk.encode("utf-8")]
    while len(word) > 1:
        pairs = set(zip(word, word[1:]))
        best = min(pairs, key=lambda p: ranks.get(p, float("inf")))
        if best not in ranks:
            break
        merged = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == best:
                merged.append(word[i] + word[i + 1])
                i += 2
            else:
                merged.append(word[i])
                i += 1
        word = merged
        if steps is not None:
            steps.append((best, ranks[best], list(word)))
    return word


def minimal_encode(text, ranks, vocab):
    ids = []
    for chunk in regex.findall(GPT2_PATTERN, text):
        ids.extend(vocab[s] for s in bpe(chunk, ranks))
    return ids


def common_prefix(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    nanogpt = load_nanogpt()
    tokenizer = AutoTokenizer.from_pretrained(GPT2_MODEL, revision=GPT2_REVISION)
    config = AutoConfig.from_pretrained(GPT2_MODEL, revision=GPT2_REVISION)
    merges_path = hf_hub_download(GPT2_MODEL, "merges.txt", revision=GPT2_REVISION)
    vocab_path = hf_hub_download(GPT2_MODEL, "vocab.json", revision=GPT2_REVISION)
    merges, ranks = load_merges(merges_path)
    vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))  # symbol string -> id
    id_to_symbol = {i: s for s, i in vocab.items()}
    eot_id = vocab["<|endoftext|>"]

    def token_bytes(tid):
        return symbol_bytes(id_to_symbol[tid])

    records = []
    lines = []
    out = lines.append

    # ---------- 1. text to token ids ----------
    out("The GPT-2 tokenizer: text -> bytes -> BPE merges -> token ids")
    out("")
    out("1. Cutting text into tokens (GPT-2 tokenizer, Hugging Face 'gpt2')")
    sample_ids = {}
    for name, text in SAMPLES:
        ids = tokenizer.encode(text)
        sample_ids[name] = ids
        n_bytes = len(text.encode("utf-8"))
        out(f"  [{name}] {text!r}")
        out(f"  {len(text)} characters, {n_bytes} UTF-8 bytes, {len(ids)} tokens")
        for tid in ids:
            out(f"    {tid:6d}  {show_bytes(token_bytes(tid))}")
        out("")
        records.append({"name": f"ids.{name}", "type": "ints", "value": ids})
        records.append({"name": f"pieces.{name}", "type": "strings",
                        "value": [show_bytes(token_bytes(t)) for t in ids]})
    out("  A leading space is part of the token (' egg' is not 'egg'), case changes the id,")
    out("  long numbers split into arbitrary chunks, indentation spaces are one token each (220)")
    out("  with the last space joining ' return', and a Chinese character is 3 UTF-8 bytes that")
    out("  end up as 1, 2 or 3 tokens (<e4 bd> means bytes that are not a whole character).")
    out("")

    # ---------- 2. BPE by hand from merges.txt ----------
    out(f"2. BPE by hand from merges.txt ({len(merges)} merges, rank = line number - 2)")
    steps = []
    start = [BYTE_ENCODER[b] for b in BPE_WORD.encode("utf-8")]
    final = bpe(BPE_WORD, ranks, steps)
    out(f"  word {BPE_WORD!r}: {len(start)} bytes -> start with {len(start)} symbols")
    out("    start      " + " ".join(show_bytes(symbol_bytes(s)) for s in start))
    for k, (pair, rank, word) in enumerate(steps, 1):
        raw_line = f"{pair[0]} {pair[1]}"
        out(f"    merge {k:2d}   rank {rank:5d}  merges.txt line {rank + 2:5d}: {raw_line!r}")
        out("               " + " ".join(show_bytes(symbol_bytes(s)) for s in word))
    hand_ids = [vocab[s] for s in final]
    tok_ids = tokenizer.encode(BPE_WORD)
    assert hand_ids == tok_ids, (hand_ids, tok_ids)
    out(f"  minimal loop ids: {hand_ids}   tokenizer ids: {tok_ids}   "
        f"{'same' if hand_ids == tok_ids else 'DIFFERENT'}")
    out("  In merges.txt a space byte is written as 'G' with a dot (U+0120), the byte to character")
    out("  table of GPT-2's encoder.py, so ' token' appears as '\\u0120token'.")
    records.append({"name": "bpe.word", "type": "strings", "value": [BPE_WORD]})
    records.append({"name": "bpe.ranks", "type": "ints", "value": [r for _, r, _ in steps]})
    records.append({"name": "bpe.final", "type": "strings",
                    "value": [show_bytes(symbol_bytes(s)) for s in final]})
    records.append({"name": "bpe.ids", "type": "ints", "value": hand_ids})
    records.append({"name": "bpe.tokenizer_ids", "type": "ints", "value": tok_ids})

    zh_steps = []
    zh_start = [BYTE_ENCODER[b] for b in BPE_WORD_ZH.encode("utf-8")]
    zh_final = bpe(BPE_WORD_ZH, ranks, zh_steps)
    out("")
    out(f"  word {BPE_WORD_ZH!r}: {len(zh_start)} bytes, {len(zh_steps)} merges")
    out("    start      " + " ".join(show_bytes(symbol_bytes(s)) for s in zh_start))
    for k, (pair, rank, word) in enumerate(zh_steps, 1):
        out(f"    merge {k:2d}   rank {rank:5d}  "
            + " ".join(show_bytes(symbol_bytes(s)) for s in word))
    zh_ids = [vocab[s] for s in zh_final]
    zh_tok_ids = tokenizer.encode(BPE_WORD_ZH)
    assert zh_ids == zh_tok_ids, (zh_ids, zh_tok_ids)
    out(f"  minimal loop ids: {zh_ids}   tokenizer ids: {zh_tok_ids}")
    records.append({"name": "bpe_zh.ranks", "type": "ints", "value": [r for _, r, _ in zh_steps]})
    records.append({"name": "bpe_zh.ids", "type": "ints", "value": zh_ids})
    records.append({"name": "bpe_zh.tokenizer_ids", "type": "ints", "value": zh_tok_ids})

    check_texts = [t for _, t in SAMPLES] + [t for pair in PAIRS for t in pair]
    n_same = sum(minimal_encode(t, ranks, vocab) == tokenizer.encode(t) for t in check_texts)
    out("")
    out(f"  Check on all {len(check_texts)} texts in this script: minimal loop == tokenizer for "
        f"{n_same} of {len(check_texts)}")
    records.append({"name": "check.same", "type": "ints", "value": [n_same, len(check_texts)]})
    assert n_same == len(check_texts), (n_same, len(check_texts))
    out("")

    # ---------- 3. English vs Chinese: tokens are the unit of cost ----------
    n_layer, n_embd, n_ctx = config.n_layer, config.n_embd, config.n_positions
    kv_per_token = 2 * n_layer * n_embd  # one K and one V vector per layer
    out("3. The same sentence in English and Chinese")
    out(f"  GPT-2 small: n_layer {n_layer}, n_embd {n_embd}, context {n_ctx} tokens.")
    out(f"  Prefill computes one position per prompt token in each of the {n_layer} layers; the KV")
    out(f"  cache keeps 2 x {n_layer} x {n_embd} = {kv_per_token} values per token "
        f"({kv_per_token * KV_BYTES_PER_VALUE} bytes at {KV_BYTES_PER_VALUE} bytes per value).")
    for k, (en, zh) in enumerate(PAIRS, 1):
        en_ids, zh_ids_ = tokenizer.encode(en), tokenizer.encode(zh)
        out(f"  pair {k}")
        for lang, text, ids in (("en", en, en_ids), ("zh", zh, zh_ids_)):
            out(f"    {lang} {text!r}")
            out(f"       {len(text):3d} chars  {len(text.encode('utf-8')):3d} bytes  {len(ids):3d} tokens"
                f"  = {len(ids):3d} prefill positions  KV cache {len(ids) * kv_per_token * KV_BYTES_PER_VALUE:7d} bytes"
                f"  fits {n_ctx // len(ids):3d} times in {n_ctx}")
        ratio = len(zh_ids_) / len(en_ids)
        out(f"    zh / en tokens = {ratio:.2f}")
        records.append({"name": f"pair{k}.en_tokens", "type": "int", "value": len(en_ids)})
        records.append({"name": f"pair{k}.zh_tokens", "type": "int", "value": len(zh_ids_)})
        records.append({"name": f"pair{k}.ratio", "type": "float", "decimals": 2, "value": round(ratio, 2)})
    records.append({"name": "kv_values_per_token", "type": "int", "value": kv_per_token})
    out("  GPT-2's merges were learned mostly from English web text, so Chinese keeps many raw")
    out("  bytes as separate tokens: more positions to prefill, more KV cache, less text per context.")
    out("")

    # ---------- 4. token boundaries: prefix caching and streaming ----------
    out("4. Token boundaries")
    out("  A string prefix is not always a token prefix (prefix caches match token ids):")
    for k, (a, b) in enumerate(PREFIX_CASES, 1):
        ia, ib = tokenizer.encode(a), tokenizer.encode(b)
        n = common_prefix(ia, ib)
        whole = "all of A" if n == len(ia) else f"only {n} of {len(ia)}"
        out(f"    A {a!r:34} {ia}")
        out(f"    B {b!r:34} {ib}")
        out(f"      shared leading tokens: {whole}")
        records.append({"name": f"prefix{k}.shared", "type": "ints", "value": [n, len(ia)]})
    out("")
    s_ids = tokenizer.encode(STREAM_TEXT)
    out(f"  Streaming {STREAM_TEXT!r} = {s_ids}: decode after each new token")
    for k in range(1, len(s_ids) + 1):
        raw = b"".join(token_bytes(t) for t in s_ids[:k])
        text = raw.decode("utf-8", errors="replace")
        out(f"    after {k} token(s): bytes {raw.hex(' ')!s:<18} -> {text!r}")
    out("  U+FFFD (the replacement character) means the last token ended inside a character;")
    out("  a streaming server has to hold those bytes back until the character is complete.")
    records.append({"name": "stream.ids", "type": "ints", "value": s_ids})
    out("")

    # ---------- 5. vocab_size ----------
    n_byte_tokens = 256
    merge_ids_ok = all(vocab["".join(p)] == n_byte_tokens + r for r, p in enumerate(merges))
    # The 256 single-byte symbols must take ids 0 to 255, each id exactly once.
    byte_ids_ok = sorted(vocab[BYTE_ENCODER[b]] for b in range(256)) == list(range(n_byte_tokens))
    gptconf = nanogpt.GPTConfig()
    padded = -(-len(tokenizer) // 64) * 64
    out("5. vocab_size = 50257")
    out(f"  len(tokenizer) = {len(tokenizer)}, vocab.json entries = {len(vocab)}, config.vocab_size = {config.vocab_size}")
    out(f"  {n_byte_tokens} byte tokens (the 256 byte values take ids 0 to 255, each id once: {byte_ids_ok})")
    out(f"  + {len(merges)} merges (merge of rank r has id 256 + r for all of them: {merge_ids_ok})")
    out(f"  + 1 special token: id {eot_id} = '<|endoftext|>'")
    out(f"  = {n_byte_tokens + len(merges) + 1}")
    out(f"  The space byte 0x20 is id {vocab[BYTE_ENCODER[0x20]]}; byte ids follow GPT-2's byte to character table, not byte values.")
    out(f"  Token ids index the rows of the embedding table wte: shape [vocab_size, n_embd] = [{config.vocab_size}, {n_embd}].")
    out(f"  nanoGPT GPTConfig default vocab_size = {gptconf.vocab_size} = 50257 rounded up to a multiple of 64 ({padded});")
    out("  GPT.from_pretrained forces vocab_size = 50257 for the real checkpoints (model.py line 223).")
    records += [
        {"name": "len_tokenizer", "type": "int", "value": len(tokenizer)},
        {"name": "vocab_json_entries", "type": "int", "value": len(vocab)},
        {"name": "n_merges", "type": "int", "value": len(merges)},
        {"name": "eot_id", "type": "int", "value": eot_id},
        {"name": "space_id", "type": "int", "value": vocab[BYTE_ENCODER[0x20]]},
        {"name": "merge_ids_ok", "type": "strings", "value": [str(merge_ids_ok)]},
        {"name": "byte_ids_ok", "type": "strings", "value": [str(byte_ids_ok)]},
        {"name": "wte.shape", "type": "shape", "value": [config.vocab_size, n_embd]},
        {"name": "nanogpt.default_vocab_size", "type": "int", "value": gptconf.vocab_size},
    ]
    out("")
    out(f"torch {torch.__version__.split('+')[0]}, transformers {transformers.__version__}, "
        f"nanoGPT {NANOGPT_COMMIT}, gpt2 revision {GPT2_REVISION}")
    text = "\n".join(lines) + "\n"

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
    (HERE / "output.txt").write_text(text, encoding="utf-8")
    (HERE / "output.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
