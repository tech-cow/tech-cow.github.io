import assert from 'node:assert/strict';
import fs from 'node:fs';
import { test } from 'node:test';
import { selectionToText, type NodeLike } from './selection-text.ts';

// Markup copied from the built page out/docs/linear-algebra/vectors/index.html:
// a paragraph with the inline formula (3,4) and the display formula for the norm of (3, 4).
const fixture = fs.readFileSync(new URL('./fixtures/katex.html', import.meta.url), 'utf8');

// A tiny HTML reader for the fixture: enough for KaTeX output (double-quoted attributes, <tag/>, entities).
const VOID = new Set(['br', 'hr', 'img', 'input', 'meta', 'link']);
function decode(s: string): string {
  return s
    .replace(/&#x([0-9a-f]+);/gi, (_, h) => String.fromCodePoint(parseInt(h, 16)))
    .replace(/&#(\d+);/g, (_, d) => String.fromCodePoint(Number(d)))
    .replace(/&(amp|lt|gt|quot|apos);/g, (_, e) => ({ amp: '&', lt: '<', gt: '>', quot: '"', apos: "'" })[e as 'amp']);
}
function parse(html: string): NodeLike {
  const node = (nodeType: number, nodeName: string, attrs: Record<string, string> = {}, nodeValue: string | null = null) => {
    const childNodes: NodeLike[] = [];
    return { nodeType, nodeName, nodeValue, childNodes, getAttribute: (n: string) => attrs[n] ?? null };
  };
  const root = node(11, '#document-fragment');
  const stack = [root];
  for (const m of html.matchAll(/<(\/?)([a-zA-Z][\w:-]*)([^>]*?)(\/?)>|([^<]+)/g)) {
    const top = stack.at(-1)!;
    if (m[5] !== undefined) {
      top.childNodes.push({ nodeType: 3, nodeName: '#text', nodeValue: decode(m[5]), childNodes: [] });
    } else if (m[1]) {
      assert.equal(stack.pop()!.nodeName, m[2].toUpperCase(), `unbalanced </${m[2]}>`);
    } else {
      const attrs = Object.fromEntries([...m[3].matchAll(/([^\s=]+)="([^"]*)"/g)].map((a) => [a[1], decode(a[2])]));
      const el = node(1, m[2].toUpperCase(), attrs);
      top.childNodes.push(el);
      if (!m[4] && !VOID.has(m[2].toLowerCase())) stack.push(el);
    }
  }
  assert.equal(stack.length, 1, 'unclosed tags in fixture');
  return root;
}

test('KaTeX copies as TeX: inline as $...$, display as $$...$$, never the visual .katex-html', () => {
  const text = selectionToText(parse(fixture));
  assert.equal(text, '对于向量 $(3,4)$：\n$$\\|\\mathbf v\\|=\\sqrt{3^2+4^2}=5$$');
});

test('blocks become lines; controls and decorations are skipped', () => {
  const html =
    '<h2 id="x"><a href="#x">顺序为什么重要</a><button aria-label="copy">复制<svg><path d="M0"/></svg></button></h2>' +
    '<p>A = [3, 4]<br>B = [4, 3]</p>\n<ul>\n<li>one</li>\n<li>two &amp; three</li>\n</ul><textarea>draft</textarea>';
  assert.equal(selectionToText(parse(html)), '顺序为什么重要\nA = [3, 4]\nB = [4, 3]\none\ntwo & three');
});

test('a formula with no TeX annotation (a partial clone) is dropped rather than copied as glyphs', () => {
  const partial = '<p>x <span class="katex"><span class="katex-html" aria-hidden="true"><span class="mord">v</span></span></span> y</p>';
  assert.equal(selectionToText(parse(partial)), 'x  y');
});
