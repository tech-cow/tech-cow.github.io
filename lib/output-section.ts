// Slices one lettered section ("c. GPT-2 small ...") out of an examples/*/output.txt printout.
// Pure function with no imports, so it can be unit tested with node --test.

const HEADER = /^([a-z])\. /;

/** Lines from the `<letter>. ` header through the line before the next blank line. */
export function sliceSection(text: string, letter: string, src: string): string {
  if (!/^[a-z]$/.test(letter)) throw new Error(`OutputBlock: section must be a single lowercase letter, got "${letter}"`);
  const lines = text.split(/\r?\n/);
  const headers = lines.flatMap((line, i) => {
    const m = HEADER.exec(line);
    return m ? [{ letter: m[1], line: i }] : [];
  });
  const matches = headers.filter((h) => h.letter === letter);
  if (matches.length === 0) {
    const available = [...new Set(headers.map((h) => h.letter))].join(', ') || 'none';
    throw new Error(`OutputBlock: section "${letter}" not found in ${src}; available: ${available}`);
  }
  if (matches.length > 1) throw new Error(`OutputBlock: section "${letter}" appears ${matches.length} times in ${src}`);
  const start = matches[0].line;
  let end = start + 1;
  while (end < lines.length && lines[end].trim() !== '') end++;
  return lines.slice(start, end).join('\n');
}
