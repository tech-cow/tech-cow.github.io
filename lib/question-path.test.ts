import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  groupQuestions,
  validateAppendixPage,
  validateQuestionPathPage,
  validateQuestions,
  type QuestionMeta,
} from './question-path.ts';

const questions: QuestionMeta[] = [
  { id: 'q-why-many-numbers', part: '向量本身', level: 'core', minutes: 7 },
  { id: 'q-order-matters', part: '向量本身', level: 'core', minutes: 9 },
  { id: 'q-gpt2-768', part: 'GPT-2 里的向量', level: 'core', minutes: 10 },
  { id: 'q-memory', part: 'GPT-2 里的向量', level: 'optional', minutes: 8 },
];
const toc = [
  { url: '#q-why-many-numbers', depth: 2 },
  { url: '#norm', depth: 3 },
  { url: '#q-order-matters', depth: 2 },
  { url: '#summary', depth: 2 },
  { url: '#q-gpt2-768', depth: 2 },
  { url: '#q-memory', depth: 2 },
  { url: '#hands-on', depth: 2 },
  { url: '#validation', depth: 2 },
  { url: '#where-next', depth: 2 },
];
const page = { path: 'linear-algebra/vectors.mdx', lessonId: 'vectors', questions, appendix: '/docs/linear-algebra/vectors-original', toc };

test('groups follow consecutive parts; core questions are numbered across the page', () => {
  const groups = groupQuestions(questions);
  assert.deepEqual(
    groups.map((g) => [g.part, g.questions.map((q) => q.number ?? '选读'), g.resumeAt]),
    [
      ['向量本身', [1, 2], 3],
      ['GPT-2 里的向量', [3, '选读'], undefined],
    ],
  );
});

test('a stop point is shown only when a core question follows', () => {
  const groups = groupQuestions([
    { id: 'q-a', part: 'A', level: 'core', minutes: 1 },
    { id: 'q-b', part: 'B', level: 'optional', minutes: 1 },
    { id: 'q-c', part: 'A', level: 'core', minutes: 1 },
  ]);
  assert.deepEqual(groups.map((g) => g.resumeAt), [2, 2, undefined]);
  assert.deepEqual(groupQuestions([...questions.slice(0, 3), { id: 'q-x', part: 'Z', level: 'optional', minutes: 2 }]).map((g) => g.resumeAt), [3, undefined, undefined]);
});

test('valid questions pass; bad ones are reported', () => {
  assert.deepEqual(validateQuestions(questions), []);
  assert.deepEqual(validateQuestions([]), ['questions must be a non-empty list']);
  const problems = validateQuestions([
    { id: 'order', part: 'A', level: 'core', minutes: 1 },
    { id: 'q-a', part: '', level: 'core', minutes: 1 },
    { id: 'q-a', part: 'A', level: 'extra', minutes: 0 },
    null,
  ]).join('\n');
  for (const expected of ['questions[0].id must match', 'questions[1].part', 'duplicate question id "q-a"', 'questions[2].level', 'questions[2].minutes', 'questions[3] must be an object'])
    assert.ok(problems.includes(expected), expected);
});

test('a complete question-path page passes', () => {
  assert.deepEqual(validateQuestionPathPage(page, { appendix_of: 'vectors' }), []);
});

test('question headings must equal the frontmatter ids, in order', () => {
  const swapped = [toc[2], toc[0], ...toc.slice(3)];
  assert.match(validateQuestionPathPage({ ...page, toc: swapped }, { appendix_of: 'vectors' }).join('\n'), /must equal the questions ids/);
  // a depth-3 #q- heading does not count as a question
  const demoted = toc.map((t) => (t.url === '#q-memory' ? { ...t, depth: 3 } : t));
  assert.match(validateQuestionPathPage({ ...page, toc: demoted }, { appendix_of: 'vectors' }).join('\n'), /must equal the questions ids/);
});

test('fixed sections, lesson id and the appendix are required', () => {
  const problems = validateQuestionPathPage({ ...page, lessonId: undefined, toc: toc.filter((t) => t.url !== '#where-next') }, { appendix_of: 'vectors' }).join('\n');
  assert.match(problems, /missing "## \.\.\. \[#where-next\]" heading/);
  assert.match(problems, /needs lesson_id/);
  assert.match(validateQuestionPathPage({ ...page, appendix: undefined }).join('\n'), /needs appendix/);
  assert.match(validateQuestionPathPage(page).join('\n'), /is not a page/);
  assert.match(validateQuestionPathPage(page, { appendix_of: 'dot-products' }).join('\n'), /must set appendix_of: vectors/);
});

test('an appendix page must point at an existing lesson and has no lesson_id', () => {
  const lessons = new Set(['vectors']);
  assert.deepEqual(validateAppendixPage({ path: 'a.mdx', appendix_of: 'vectors' }, lessons), []);
  assert.match(validateAppendixPage({ path: 'a.mdx', appendix_of: 'nope' }, lessons).join(), /is not a lesson/);
  assert.match(validateAppendixPage({ path: 'a.mdx', appendix_of: 'vectors', lessonId: 'vectors' }, lessons).join(), /must not set lesson_id/);
});
