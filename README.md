# Learning Studio

A public study site for LLM inference foundations: linear algebra, the Transformer, and on to inference engines. Each core concept is taught in three layers (Intuition, Implementation, Frontier) and ends with a closed-book validation. The goal is to derive why inference systems are designed the way they are from what happens inside the model.

Live at https://tech-cow.github.io (work in progress). Site language: Chinese, with English technical terms.

## Repository layout

| Path | What it holds |
| --- | --- |
| `curriculum/` | `lessons.yaml` (stages, lessons, video timestamps, cross-stage mappings) and `validator-prompt.md` (template copied by the self-test button). |
| `content/docs/` | MDX pages: home of each stage (milestone pages), the 14 v1 lessons, methodology, daily learning. Only this directory is compiled into pages. |
| `content-raw/` | Raw ChatGPT captures per lesson, kept to verify that lesson text is format-converted only. Not compiled. |
| `pipeline/` | Deterministic scripts with tests: personal information scan, link checker, and the lesson import tooling. |
| `examples/` | Runnable L2 code per lesson (`examples/<lesson-id>/run.py`) and its recorded output. |
| `data/learning-log.json` | The author's validation log (lesson, status, date). Read-only for the site; the build fails on unknown lesson ids. |
| `app/`, `components/`, `lib/` | Fumadocs (Next.js App Router) site code. Lesson components live in `components/lesson/`. |

How lessons are organised, what each status badge means, and how to fork the project: see the methodology page (`content/docs/methodology.mdx`).

## Local development

Requires Node 22+, pnpm 10, and Python 3.12+ for the pipeline scripts.

```sh
pnpm install
pnpm dev                 # http://localhost:3000
pnpm build               # static export to out/
python3 -m http.server -d out 4173   # preview the export
```

Checks that CI runs on every pull request:

```sh
pnpm build
python3 -m unittest discover -s pipeline/tests -p 'test_*.py'
pnpm test:lib
python3 pipeline/scan_public.py --path out/
python3 pipeline/check_links.py out/
```

Enable the pre-push hook once per checkout:

```sh
git config core.hooksPath .githooks
```

`pipeline/scan_public.py` reads personal keywords from `$LS_KEYWORDS_FILE` (default `~/.config/learning-studio/personal-keywords.txt`, outside the repo). CI reads hashed keywords from the `PERSONAL_KEYWORD_HASHES` secret; generate it with `python3 pipeline/scan_public.py --make-hashes <keywords-file>`.

## License

Site code and pipeline scripts: MIT (see `LICENSE`). Videos, model weights, third-party code excerpts and generated text keep their own terms (see `THIRD_PARTY.md`).
