import assert from 'node:assert/strict';
import { test } from 'node:test';
import { sliceSection } from './output-section.ts';

const sample = ['Title line, only in the full output', '', 'a. First', '  one', '  two', '', 'b. Second', '  three', ''].join(
  '\n',
);

test('a section runs from its header to the line before the next blank line', () => {
  assert.equal(sliceSection(sample, 'a', 'x.txt'), 'a. First\n  one\n  two');
  assert.equal(sliceSection(sample, 'b', 'x.txt'), 'b. Second\n  three');
});

test('the last section may end at the end of the file, and CRLF is accepted', () => {
  assert.equal(sliceSection('a. Only\r\n  line', 'a', 'x.txt'), 'a. Only\n  line');
});

test('a missing section lists the available ones', () => {
  assert.throws(() => sliceSection(sample, 'g', 'examples/vectors/output.txt'), {
    message: 'OutputBlock: section "g" not found in examples/vectors/output.txt; available: a, b',
  });
});

test('a duplicated section header is an error', () => {
  assert.throws(() => sliceSection(`${sample}\na. Again\n`, 'a', 'x.txt'), /section "a" appears 2 times in x\.txt/);
});

test('only an unindented "<letter>. " line is a header, and the letter must be one lowercase letter', () => {
  assert.equal(sliceSection('a. Head\n  b. not a header\n', 'a', 'x.txt'), 'a. Head\n  b. not a header');
  assert.throws(() => sliceSection(sample, 'ab', 'x.txt'), /single lowercase letter/);
  assert.throws(() => sliceSection(sample, 'A', 'x.txt'), /single lowercase letter/);
});
