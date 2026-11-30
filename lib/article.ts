// Article lesson pages (frontmatter `page_format: article`): one long body imported from ChatGPT.
// Pure functions with no imports, so they can be unit tested with node --test.

export const ARTICLE = 'article';
/** Article pages list only h1 and h2 headings in the TOC. */
export const ARTICLE_TOC_DEPTH = 2;

/** Entries at or above `maxDepth` (depth 1 is h1), in their original order. */
export function tocUpToDepth<T extends { depth: number }>(toc: readonly T[], maxDepth: number): T[] {
  return toc.filter((t) => t.depth <= maxDepth);
}

/** `appendixPage` is the page found at the frontmatter `appendix` URL, if any. */
export function validateArticlePage(
  page: { path: string; lessonId?: string; appendix?: string },
  appendixPage?: { appendix_of?: string },
): string[] {
  const problems: string[] = [];
  if (!page.lessonId) problems.push(`${page.path}: page_format ${ARTICLE} needs lesson_id`);
  if (page.appendix === undefined) return problems;
  if (!appendixPage) problems.push(`${page.path}: appendix ${page.appendix} is not a page`);
  else if (appendixPage.appendix_of !== page.lessonId)
    problems.push(`${page.path}: appendix ${page.appendix} must set appendix_of: ${page.lessonId}`);
  return problems;
}
