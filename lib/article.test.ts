import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ARTICLE_TOC_DEPTH, tocUpToDepth, validateArticlePage } from './article.ts';

test('the TOC keeps depth 1 and 2 in order and drops deeper headings', () => {
  const toc = [
    { url: '#part-1', depth: 2 },
    { url: '#q-1', depth: 3 },
    { url: '#detail', depth: 4 },
    { url: '#title', depth: 1 },
    { url: '#part-2', depth: 2 },
  ];
  assert.deepEqual(
    tocUpToDepth(toc, ARTICLE_TOC_DEPTH).map((t) => t.url),
    ['#part-1', '#title', '#part-2'],
  );
  assert.deepEqual(tocUpToDepth([], ARTICLE_TOC_DEPTH), []);
});

test('an article page needs lesson_id; appendix is optional', () => {
  assert.deepEqual(validateArticlePage({ path: 'a/b.mdx', lessonId: 'vectors' }), []);
  assert.deepEqual(validateArticlePage({ path: 'a/b.mdx' }), ['a/b.mdx: page_format article needs lesson_id']);
});

test('a set appendix must be a page whose appendix_of is the lesson id', () => {
  const page = { path: 'a/b.mdx', lessonId: 'vectors', appendix: '/docs/a/b-original' };
  assert.deepEqual(validateArticlePage(page, { appendix_of: 'vectors' }), []);
  assert.deepEqual(validateArticlePage(page), ['a/b.mdx: appendix /docs/a/b-original is not a page']);
  assert.deepEqual(validateArticlePage(page, { appendix_of: 'embedding' }), [
    'a/b.mdx: appendix /docs/a/b-original must set appendix_of: vectors',
  ]);
  assert.deepEqual(validateArticlePage(page, {}), ['a/b.mdx: appendix /docs/a/b-original must set appendix_of: vectors']);
});
