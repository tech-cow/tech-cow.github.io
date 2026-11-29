// Turns a selected DOM fragment into plain text for the ask panel, with KaTeX math written back as TeX.
// Works over a minimal node interface (DOM nodes satisfy it), so it can be unit tested without a DOM.

export interface NodeLike {
  /** 1 element, 3 text, 9 document, 11 fragment */
  nodeType: number;
  nodeName: string;
  nodeValue: string | null;
  childNodes: ArrayLike<NodeLike>;
  getAttribute?(name: string): string | null;
}

const BLOCK = new Set([
  'ADDRESS', 'BLOCKQUOTE', 'DD', 'DIV', 'DL', 'DT', 'FIGCAPTION', 'FIGURE', 'H1', 'H2', 'H3', 'H4', 'H5', 'H6',
  'HR', 'LI', 'OL', 'P', 'PRE', 'SECTION', 'TABLE', 'TR', 'UL',
]);
// Controls and decoration carry no reading text.
const SKIP = new Set(['BUTTON', 'INPUT', 'SCRIPT', 'STYLE', 'SVG', 'TEMPLATE', 'TEXTAREA']);

const classesOf = (node: NodeLike) => (node.getAttribute?.('class') ?? '').split(/\s+/);

function textOf(node: NodeLike): string {
  if (node.nodeType === 3) return node.nodeValue ?? '';
  return Array.from(node.childNodes, textOf).join('');
}

function findTex(node: NodeLike): string | undefined {
  if (node.nodeType !== 1 && node.nodeType !== 11) return undefined;
  if (node.nodeName.toLowerCase() === 'annotation' && node.getAttribute?.('encoding') === 'application/x-tex')
    return textOf(node).trim();
  for (const child of Array.from(node.childNodes)) {
    const tex = findTex(child);
    if (tex !== undefined) return tex;
  }
  return undefined;
}

function walk(node: NodeLike, out: string[], display: boolean): void {
  if (node.nodeType === 3) {
    out.push(node.nodeValue ?? '');
    return;
  }
  if (node.nodeType === 1) {
    const name = node.nodeName.toUpperCase();
    if (SKIP.has(name)) return;
    const classes = classesOf(node);
    // .katex-html is the visual copy of the formula; the TeX comes from the MathML annotation.
    if (classes.includes('katex-html')) return;
    if (classes.includes('katex-display')) display = true;
    if (classes.includes('katex') || classes.includes('katex-mathml')) {
      const tex = findTex(node);
      if (tex !== undefined) out.push(display ? `\n$$${tex}$$\n` : `$${tex}$`);
      return;
    }
    if (name === 'BR') out.push('\n');
    const block = BLOCK.has(name);
    if (block) out.push('\n');
    for (const child of Array.from(node.childNodes)) walk(child, out, display);
    if (block) out.push('\n');
    return;
  }
  for (const child of Array.from(node.childNodes)) walk(child, out, display);
}

/** Plain text of a selection fragment: one line per block, inline math as $...$, display math as $$...$$. */
export function selectionToText(root: NodeLike): string {
  const out: string[] = [];
  walk(root, out, false);
  return out
    .join('')
    .replace(/\u200b/g, '')
    .replace(/[ \t]+\n/g, '\n')
    .replace(/\n{2,}/g, '\n')
    .trim();
}
