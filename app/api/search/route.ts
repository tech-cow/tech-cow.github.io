import { source } from '@/lib/source';
import { createFromSource } from 'fumadocs-core/search/server';
import type { StructuredData } from 'fumadocs-core/mdx-plugins';
import { createSearchTokenizer } from '@/lib/search-tokenizer';
import { getLesson } from '@/lib/curriculum';

// Static search: the index is exported once at build time and queried in the browser.
export const revalidate = false;

// Search snippets show indexed text as is, so TeX source such as `$\odot$` would appear raw.
// Drop math from the indexed text (it is not searchable anyway), and keep everything else.
function stripMath(text: string): string {
  return text
    .replace(/\$\$[\s\S]*?\$\$/g, ' ')
    .replace(/(?<!\\)\$(?!\s)[^$\n]+?(?<![\s\\])\$/g, ' ')
    .replace(/\\\(|\\\)|\\\[|\\\]/g, ' ')
    .replace(/[ \t]{2,}/g, ' ')
    .trim();
}

async function loadStructuredData(page: (ReturnType<typeof source.getPages>)[number]): Promise<StructuredData> {
  const data = page.data as unknown as {
    structuredData?: StructuredData | (() => Promise<StructuredData>);
    load?: () => Promise<{ structuredData: StructuredData }>;
  };
  if (typeof data.structuredData === 'function') return data.structuredData();
  if (data.structuredData) return data.structuredData;
  if (typeof data.load === 'function') return (await data.load()).structuredData;
  throw new Error(`search index: no structured data for ${page.url}`);
}

// Query options (threshold, tolerance) live in components/search.tsx, where the static index is queried.
export const { staticGET: GET } = createFromSource(source, {
  tokenizer: createSearchTokenizer(),
  async buildIndex(page) {
    const structured = await loadStructuredData(page);
    const lessonId = (page.data as { lesson_id?: string }).lesson_id;
    const lesson = lessonId ? getLesson(lessonId) : undefined;
    // Lesson titles are English; add the Chinese title so a Chinese query ranks the lesson itself first.
    const zh = lesson && lesson.title_zh && lesson.title_zh !== lesson.title ? lesson.title_zh : undefined;
    return {
      id: page.url,
      url: page.url,
      title: zh ? `${page.data.title} ${zh}` : page.data.title,
      description: page.data.description,
      structuredData: {
        headings: structured.headings.map((h) => ({ ...h, content: stripMath(h.content) })),
        contents: structured.contents
          .map((c) => ({ ...c, content: stripMath(c.content) }))
          .filter((c) => c.content.length > 0),
      },
    };
  },
});
