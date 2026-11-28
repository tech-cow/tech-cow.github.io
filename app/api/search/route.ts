import { source } from '@/lib/source';
import { createFromSource } from 'fumadocs-core/search/server';
import { createSearchTokenizer } from '@/lib/search-tokenizer';

// Static search: the index is exported once at build time and queried in the browser.
export const revalidate = false;

// Query options (threshold, tolerance) live in components/search.tsx, where the static index is queried.
export const { staticGET: GET } = createFromSource(source, {
  tokenizer: createSearchTokenizer(),
});
