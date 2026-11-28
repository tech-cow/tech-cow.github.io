import { defineConfig } from 'fumadocs-mdx/config';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

// Global MDX options for every docs collection (collections are declared in lib/source.ts).
export default defineConfig({
  mdxOptions: {
    remarkPlugins: [remarkMath],
    // KaTeX must run before the default code highlighter so math is not treated as code.
    rehypePlugins: (v) => [rehypeKatex, ...v],
  },
});
