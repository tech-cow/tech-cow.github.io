import assert from 'node:assert/strict';
import fs from 'node:fs';
import { test } from 'node:test';
import { fillTemplate } from './prompt-template.ts';

const read = (name: string) => fs.readFileSync(new URL(`../curriculum/${name}`, import.meta.url), 'utf8');

test('placeholders are filled, and kept ones survive for the browser', () => {
  const partial = fillTemplate('【{{a}} · {{b}}】{{c}}', { a: 'A' }, ['b', 'c']);
  assert.equal(partial, '【A · {{b}}】{{c}}');
  assert.equal(fillTemplate(partial, { b: 'B', c: 'C' }), '【A · B】C');
});

test('filled values are inserted literally and never rescanned', () => {
  assert.equal(fillTemplate('{{q}} / {{c}}', { q: '$$x$$ $& {{c}}', c: 'ctx' }), '$$x$$ $& {{c}} / ctx');
});

test('an unresolved or a missing placeholder is an error', () => {
  assert.throws(() => fillTemplate('{{a}} {{typo}}', { a: 'A' }), /unresolved placeholder \{\{typo\}\}/);
  assert.throws(() => fillTemplate('{{a}}', { a: 'A' }, ['context']), /missing placeholder \{\{context\}\}/);
  assert.throws(() => fillTemplate('{{a}}', { a: 'A', b: 'B' }), /missing placeholder \{\{b\}\}/);
});

test('the committed ask and retell templates use exactly the documented placeholders', () => {
  const ask = fillTemplate(read('ask-prompt.md'), { lesson_title: '向量' }, ['question_title', 'question_id', 'context', 'question']);
  assert.ok(ask.startsWith('【向量 · {{question_title}} · {{question_id}}】'));
  const retell = fillTemplate(
    read('retell-prompt.md'),
    { lesson_title: '向量', question_title: '顺序为什么重要', question_id: 'q-order-matters', points: '1. a\n2. b' },
    ['retell'],
  );
  assert.ok(retell.includes('「顺序为什么重要」'));
  assert.equal(fillTemplate(retell, { retell: 'my words' }).includes('{{'), false);
});
