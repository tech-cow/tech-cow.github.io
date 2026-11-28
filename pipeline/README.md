# pipeline

Deterministic scripts for the Learning Studio lesson pipeline. Steps that need judgment (picking transcript windows, writing briefs, choosing figures, writing validation questions) and the ChatGPT driver are not here; they live in a private local skill that calls these scripts.

All scripts:

- run on Python 3.12 or later with the standard library only; external tools (`yt-dlp`, `ffmpeg`, `cwebp`, `curl`) are called through subprocess;
- print usage with `--help` and document their exit codes in the module docstring;
- write private material (transcripts, videos, state) only under `$LS_PRIVATE_DIR`, never into a worktree.

## Environment

| Variable | Default | Used by |
|---|---|---|
| `LS_PRIVATE_DIR` | `<main checkout>/.cache/lessons` | fetch_transcript, extract_frames, lesson_state |
| `LS_BLOCKERS_FILE` | `<main checkout>/.gstack/BLOCKERS.md` | notify.sh |
| `LS_NOTIFY_URL` | unset (no POST) | notify.sh |
| `LS_OBSIDIAN_LESSONS_DIR` | unset (required unless `--obsidian-dir`) | sync_learning_log |

`<main checkout>` is the parent of `git rev-parse --path-format=absolute --git-common-dir`, so a Conductor worktree finds the same private directory as the main checkout.

## Tests

```sh
python3 -m unittest discover -s pipeline/tests -p 'test_*.py'
```

Tests never touch the network; subprocess calls are mocked. Fixtures under `tests/fixtures/` are fictional.

## import_chatgpt.py

Turns a raw ChatGPT markdown answer into an MDX fragment. The words are never changed; only these format conversions happen:

- `\( .. \)` becomes `$..$`; `\[ .. \]` and `$$ .. $$` become a display block with `$$` on lines of their own (text before or after the block on the same line moves to its own line). Existing `$..$` formulas are kept; a bare `$` that is not a delimiter (currency such as `$5` or `$10 美元`) becomes `\$`.
- Outside code and math, `{`, `}` and every `<` are backslash escaped (MDX reads `<div>`, but also `<=`, `<3`, `<<` or a trailing `<`, as the start of JSX; `\<` always renders as `<`). Empty `\[\]` / `$$$$` and a `\(..\)` holding a `$` stay literal.
- In GFM table rows, a `|` inside a code span becomes `\|` and inside math becomes `\vert ` (GFM would otherwise split the cell), and display math stays inline so the row is not broken. HTML comments are removed (a comment never spans a blank line). `<https://..>` becomes `[https://..](https://..)`. Indented code blocks become fenced blocks, and an unclosed fence is closed at the end of the fragment so the end marker stays outside the code. `\[0\]`-style escaped brackets in the middle of a sentence stay literal.
- `--base-level N` puts the highest heading of the answer at level N; deeper headings keep their relative depth, capped at `######`.
- Images listed in `--image-map` (original URL or ChatGPT file id to a local file name of letters, digits, `.`, `_` or `-`) are rewritten to `/lessons/<lesson-id>/<file>`. Every other image is removed and the count goes to stderr.
- A line that starts with `import` or `export` would be parsed as ESM by MDX, so its first letter is written as a character reference (`&#105;mport`). This renders identically.
- ChatGPT "visual answer" (DIL) widgets, a JSX-like DSL MDX cannot render, are replaced, whole, by a screenshot of the rendered widget. Outside code, a visual block starts at a column-0 line `<tag` for any tag name except `caption`, `text`, `FileCite` and `img` (seen so far: `card`, `box`, `grid`, `svg`, `LearningViz`; any letter case). It includes the column-0 `{@body ...}` statements right before it (a statement may span lines: it runs until its `{}`, `[]` and `()` balance, ignoring brackets inside strings and template strings) and ends where the tag closes: a self-closing `/>` (the opening tag may span lines), a close on the same line, or the matching `</tag>` line. Nested or indented tags, `{#each}` and `{/each}` inside never end it. All visual blocks share one numbering. `--visual-map` maps the 1-based block number to `{"file": "chatgpt-visual-1.png", "alt": "..."}`; block k becomes `![alt](/lessons/<lesson-id>/<file>)` on its own line with one blank line on each side. A block without a map entry, or a map entry without a block (the numbering would no longer line up), stops the import with exit 1.
- A column-0 line `<caption>..</caption>` becomes an italic paragraph `*..*`, and `<text ..>..</text>` a bold paragraph `**..**`; Markdown inside is converted as usual.
- Citation tags `<FileCite .../>`, `<Cite .../>` and `<MemoryCite .../>` are removed everywhere outside code, and `<Entity value="X" .../>` becomes the text X (what ChatGPT shows); a line left empty, or a caption left empty, is dropped.
- Lint (on by default, before anything is written, and in `--check`): outside code and math, an escaped tag start (`\<` followed by a letter, not preceded by a letter or digit) or a template leftover (`{#each`, `{/each}`, `{@body`) means a DIL construct leaked into the page; the run fails with exit 1 and lists fragment line numbers. `--no-lint` skips it for a manual conversion.

Running the conversion on its own output gives the same output (tested), with known exceptions for unusual input: `\(..\)` holding only CJK text, a lone `#` right before display math, and fences inside display math. `--check` always converts from the raw file, so these never cause a false mismatch. Setext headings (`Title` over `===`) are not shifted.

The fragment is wrapped in `{/* chatgpt:begin <segment> */}` and `{/* chatgpt:end <segment> */}`. A sidecar JSON (`<raw stem>.import.json` next to the raw file by default) records the input sha256, every parameter (including the visual map entries), the number of visual blocks and the script version. Paths in the sidecar are repo relative.

```sh
# write the fragment into the lesson page (replaces the marked block, or appends it)
pipeline/import_chatgpt.py <repo>/content-raw/<lesson-id>/l1.md \
  --lesson-id <lesson-id> --segment l1 --base-level 3 \
  --image-map <repo>/content-raw/<lesson-id>/images.json \
  --visual-map <repo>/content-raw/<lesson-id>/visuals.json \
  --into <repo>/content/docs/<stage>/<lesson-id>.mdx

# print the fragment instead
pipeline/import_chatgpt.py <raw.md> --lesson-id <lesson-id> --segment l1 --no-sidecar

# verify that MDX between the markers is exactly the conversion of content-raw
pipeline/import_chatgpt.py --check --lesson-id <lesson-id>
pipeline/import_chatgpt.py --check --all
```

Manifest format, `content-raw/<lesson-id>/manifest.json`:

```json
{
  "version": 1,
  "lesson_id": "<lesson-id>",
  "segments": [
    {
      "name": "l1",
      "raw": "l1.md",
      "target": "content/docs/<stage>/<lesson-id>.mdx",
      "base_level": 3,
      "image_map": "images.json",
      "visual_map": "visuals.json"
    }
  ]
}
```

`raw` and path-valued `image_map` / `visual_map` are relative to the manifest; `target` is relative to the repo root; either map may also be an inline object. Prefer ChatGPT file ids (`file-...`) as image map keys: signed download URLs carry tokens and should not be committed. On a mismatch `--check` prints the lesson, segment and the first differing line in the MDX file; a segment whose markers appear more than once in a page also fails. Exit codes: 0 ok, 1 mismatch, missing marker, a visual block without a map entry or a lint failure, 2 usage or input error.

## check_overlap.py

Flags runs of 20 or more consecutive English words that a generated text shares with the private transcript (lowercased, punctuation removed; CJK text breaks a run). Only positions in the generated text and the run length are printed, never transcript text.

```sh
pipeline/check_overlap.py <repo>/content-raw/<lesson-id>/l1.md --transcript $LS_PRIVATE_DIR/<lesson-id>/transcript.json
```

Raw subtitle files (`.vtt`, `.json3`, `.srt`) are rejected because their timestamps would hide overlaps; `[mm:ss]` stamps in plain text (the `fetch_transcript.py --from/--to` output) are stripped, and a transcript with fewer words than the threshold is an input error. Exit codes: 0 clean, 1 overlap found, 2 input error. A hit does not change the text: the lesson is regenerated in a new conversation and the redo is counted with `lesson_state.py bump <lesson-id> <layer> overlap`.

## fetch_transcript.py

Wraps yt-dlp to fetch English subtitles: manual `en` first, then `en-orig`, then automatic `en`. On HTTP 429 it backs off exponentially (`--backoff` seconds times 1, 2, 4) and retries up to 3 times, asking only for `en-orig` on retries. The result is written to `$LS_PRIVATE_DIR/<lesson-id>/transcript.json` as `[{"start": seconds, "end": seconds, "text": "..."}]`.

```sh
pipeline/fetch_transcript.py <lesson-id> --url <video-url>
# print one window as plain text with [mm:ss] stamps (reads the cached transcript.json)
pipeline/fetch_transcript.py <lesson-id> --from 1:02:00 --to 1:05:30
```

Exit codes: 0 ok, 1 input error, 2 usage, 3 yt-dlp failed or missing, 4 still rate limited after retries, 5 no English subtitles.

## extract_frames.py

Downloads the lesson video (720p at most) to `$LS_PRIVATE_DIR/<lesson-id>/video.*` (reused when present), grabs one frame per timestamp, encodes WebP and strips metadata. File names carry the timestamp, for example `frame-01h02m13s.webp`. Frames are grabbed as a temporary PNG and then encoded with `cwebp` when installed (otherwise ffmpeg), because some ffmpeg builds ship without a WebP encoder.

```sh
pipeline/extract_frames.py <lesson-id> --url <video-url> --out <repo>/public/lessons/<lesson-id> 1:02:13 75
pipeline/extract_frames.py <lesson-id> --out <repo>/public/lessons/<lesson-id> --timestamps-file $LS_PRIVATE_DIR/<lesson-id>/frames.txt
```

Exit codes: 0 ok, 1 input error, 2 usage, 3 yt-dlp failed, 4 ffmpeg or cwebp failed, 5 metadata strip failed.

## strip_metadata.py

Removes metadata from images. PNG keeps only rendering chunks (IHDR, PLTE, IDAT, IEND, tRNS, color and animation chunks) and drops tEXt, zTXt, iTXt, eXIf, tIME and other ancillary chunks. JPEG drops APP1 to APP15 and COM, keeps APP0 (JFIF), the APP2 ICC profile and the APP14 Adobe segment (color data needed to render), and drops everything after EOI (embedded second images and their EXIF). WebP drops EXIF and XMP chunks and fixes the VP8X flags and RIFF size. SVG drops `<metadata>`, comments and `sodipodi:` / `inkscape:` elements and attributes. Rewrites in place (atomic, permissions kept) unless `-o` is given.

```sh
pipeline/strip_metadata.py <repo>/public/lessons/<lesson-id>/figure.png
pipeline/strip_metadata.py <in.jpg> -o <out.jpg>
```

Exit codes: 0 ok, 1 I/O error, 2 usage or unsupported format, 3 malformed image.

## compare_printout.py

Compares two structured printouts (`output.json`) record by record. `shape`, `int`, `ints` (a list or a nested list such as `[[58, 64], [139, 154]]`, whose shape must match, compared element by element) and `strings` must match exactly; `floats` (a list or a nested list such as a 10 x 10 attention matrix, whose shape must match first) and `float` (a single number) are rounded to the record's `decimals` and compared with `--atol` (default 1e-4). The top-level `meta` object is ignored. Every difference is printed.

```sh
git show HEAD:examples/<lesson-id>/output.json > /tmp/expected.json
uv run python examples/<lesson-id>/run.py
pipeline/compare_printout.py /tmp/expected.json <repo>/examples/<lesson-id>/output.json
```

Exit codes: 0 match, 1 differences, 2 input error.

### How run.py produces output.json and output.txt

Each `examples/<lesson-id>/run.py` writes two files next to itself from the same list of records: `output.json` for `compare_printout.py`, and `output.txt`, which the lesson page embeds as the printout (never copied by hand). Rules:

- Run on CPU with `torch.manual_seed(1337)` and `torch.use_deterministic_algorithms(True)`; pin dependencies with `uv.lock`, weights by Hugging Face revision and reference code by commit. Put the run command in the header comment.
- Use `list(t.shape)` for shapes, `int(...)` for scalars, `ints` for id lists such as token ids, `strings` for decoded tokens.
- Round floats with `round(x, decimals)` before writing, where `decimals` is the precision the page shows, so `output.txt` and `output.json` agree.
- Put environment facts (torch version, commits, weight revision) in `meta`; they are recorded but not compared.

```python
# Run: uv run python examples/<lesson-id>/run.py
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
records = []

def shape(name, t): records.append({"name": name, "type": "shape", "value": list(t.shape)})
def integer(name, n): records.append({"name": name, "type": "int", "value": int(n)})
def ints(name, xs): records.append({"name": name, "type": "ints", "value": [int(x) for x in xs]})
def strings(name, xs): records.append({"name": name, "type": "strings", "value": [str(x) for x in xs]})
def floats(name, t, decimals=4):
    def rnd(v): return [rnd(x) for x in v] if isinstance(v, list) else round(float(v), decimals)
    records.append({"name": name, "type": "floats", "decimals": decimals, "value": rnd(t.tolist())})
def scalar(name, x, decimals=4):
    records.append({"name": name, "type": "float", "decimals": decimals, "value": round(float(x), decimals)})

# ... build the model and run it ...
ints("token_ids", idx[0])
shape("q.shape", q)
floats("att[0,0]", att[0, 0], decimals=4)        # a T x T matrix
scalar("loss", loss, decimals=4)
integer("n_params", sum(p.numel() for p in model.parameters()))

def fmt(r):
    return f"{r['name']} = {json.dumps(r['value'], ensure_ascii=False)}"

meta = {"torch": torch.__version__, "reference_commit": "<commit>"}
(HERE / "output.json").write_text(json.dumps({"version": 1, "records": records, "meta": meta}, indent=2) + "\n")
(HERE / "output.txt").write_text("\n".join(fmt(r) for r in records) + "\n")
```

## notify.sh

The single notification entry point. Appends `YYYY-MM-DD HH:MM | <blocker> | <action needed>` to `$LS_BLOCKERS_FILE`; when `LS_NOTIFY_URL` is set it also POSTs `{"time", "blocker", "action"}` as JSON with curl. A failed POST only prints a warning. Newlines in arguments become spaces and `|` becomes `/` so each entry stays one line.

```sh
pipeline/notify.sh "ChatGPT login expired" "Log in again in the browser profile"
```

Exit codes: 0 appended (even if the POST failed), 1 cannot write the file or locate the checkout, 2 wrong number of arguments.

## sync_learning_log.py

Reads lesson notes (`*.md`, top level of `$LS_OBSIDIAN_LESSONS_DIR`) and writes the lessons with `status: passed` to `data/learning-log.json` as `{"version": 1, "entries": [{"lesson_id", "status", "passed_at"}]}`, sorted by lesson id. Only status and date are published; `score` and every other field never leave the notes. The frontmatter parser is a minimal YAML subset (scalars, quoted strings, empty values, dates); lists and nested mappings are skipped. An unchanged file is not rewritten.

```sh
pipeline/sync_learning_log.py --repo <repo> --dry-run
pipeline/sync_learning_log.py --repo <repo> --obsidian-dir <notes-dir>
```

`lesson_id` must match `[a-z0-9][a-z0-9-]*`, so free text from a note can never reach the public log, and a notes folder without any `*.md` file is refused instead of emptying the log. Exit codes: 0 ok (written, unchanged or dry run), 1 bad note data (named by file), 2 missing or empty notes dir, or no repo.

## lesson_state.py

Redo budget and per-lesson state in `$LS_PRIVATE_DIR/state/<lesson-id>.json` (phase, attempts per layer, reasoning tier, conversation URLs, last error, updated_at), written with a temporary file and an atomic rename. The reasons `reviewer-fail`, `overlap` and `depersonalize` share one budget per layer: two redos are allowed, and the third `bump` exits 3, meaning the lesson needs the author.

```sh
pipeline/lesson_state.py bump <lesson-id> L1 overlap
pipeline/lesson_state.py set <lesson-id> tier high
pipeline/lesson_state.py set <lesson-id> conversation_url https://chatgpt.com/c/<id>
pipeline/lesson_state.py show <lesson-id>
```

Layers: `L1`, `L2`, `L3`, `validation`. Keys for `set`: `phase`, `tier`, `last_error` (`-` clears it), `conversation_url` (appended, deduplicated). Exit codes: 0 ok, 2 usage error or corrupt state file, 3 redo budget exhausted.
