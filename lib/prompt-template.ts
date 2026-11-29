// Fills {{name}} placeholders in the public prompt templates (curriculum/ask-prompt.md, retell-prompt.md).
// Pure function with no imports, so it can be unit tested with node --test.

const PLACEHOLDER = /\{\{(\w+)\}\}/g;

/**
 * Replaces each {{key}} with values[key] in one pass, so a filled value is never scanned again
 * (reader text may contain "{{", "$$" or "$&").
 * Placeholders named in `keep` stay for a later fill in the browser.
 * Throws when the template has a placeholder that is neither filled nor kept,
 * or lacks one that the caller fills or keeps.
 */
export function fillTemplate(template: string, values: Record<string, string>, keep: readonly string[] = []): string {
  const found = new Set([...template.matchAll(PLACEHOLDER)].map((m) => m[1]));
  const unknown = [...found].filter((name) => !Object.hasOwn(values, name) && !keep.includes(name));
  if (unknown.length) throw new Error(`prompt template: unresolved placeholder ${unknown.map((n) => `{{${n}}}`).join(', ')}`);
  const missing = [...Object.keys(values), ...keep].filter((name) => !found.has(name));
  if (missing.length) throw new Error(`prompt template: missing placeholder ${missing.map((n) => `{{${n}}}`).join(', ')}`);
  return template.replace(PLACEHOLDER, (match, name: string) => (Object.hasOwn(values, name) ? values[name] : match));
}
