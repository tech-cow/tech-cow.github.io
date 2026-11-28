# Third-party material

The MIT license in `LICENSE` covers the site code and the scripts in `pipeline/`. The material below belongs to its original authors and keeps its own terms.

| Material | Owner | License or terms | How it is used here |
| --- | --- | --- | --- |
| [nanoGPT](https://github.com/karpathy/nanoGPT) | Andrej Karpathy | MIT | Short excerpts of model code in L2 sections and `examples/`, pinned to a commit and linked to the source. |
| [vLLM](https://github.com/vllm-project/vllm) | vLLM project | Apache-2.0 | Short excerpts and links in L3 sections, pinned to a commit. |
| GPT-2 weights | OpenAI | [Modified MIT](https://github.com/openai/gpt-2/blob/master/LICENSE) | Downloaded at run time by `examples/` scripts (pinned Hugging Face revision); the weights are not stored in this repository. |
| [Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra) videos | 3Blue1Brown (Grant Sanderson) | All rights reserved by the author | Embedded through `youtube-nocookie.com`. A few screenshots may appear, each with attribution. |
| [Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero) videos | Andrej Karpathy | All rights reserved by the author | Embedded through `youtube-nocookie.com` at lesson timestamps. A few screenshots may appear, each with attribution. Transcripts are used only as input for generating explanations and are never published. |
| Lesson explanations marked "ChatGPT 原文" | Generated with ChatGPT (OpenAI) | Used under the OpenAI terms of use | Published as generated, with format-only conversion (math delimiters, MDX escaping, heading levels). The raw capture is kept in `content-raw/` so the conversion can be checked mechanically. |

Site framework: [Fumadocs](https://fumadocs.dev) (MIT), [Next.js](https://nextjs.org) (MIT), [KaTeX](https://katex.org) (MIT), [Orama tokenizers](https://github.com/oramasearch/orama) (Apache-2.0). Dependency licenses are listed in `pnpm-lock.yaml` and each package.
