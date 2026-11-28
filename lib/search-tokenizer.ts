import { createTokenizer as createMandarinTokenizer } from '@orama/tokenizers/mandarin';

// Mixed Chinese and English content: segment with the mandarin tokenizer (Intl.Segmenter),
// then lowercase so "Attention" in a title matches the query "attention".
// The same tokenizer must be used when building the index and when querying it in the browser.
export function createSearchTokenizer() {
  const base = createMandarinTokenizer();
  const tokenize = base.tokenize as (input: string, language?: string, prop?: string) => string[];
  return {
    ...base,
    tokenize: (input: string, language?: string, prop?: string) =>
      Array.from(new Set(tokenize(input, language, prop).map((t) => (typeof t === 'string' ? t.toLowerCase() : t)))),
  };
}
