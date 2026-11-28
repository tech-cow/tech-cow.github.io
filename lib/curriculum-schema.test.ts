// Run with: node --experimental-strip-types --test lib/*.test.ts
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { test } from 'node:test';
import { parse } from 'yaml';
import { isIsoDate, validateCurriculum, validateLearningLog } from './curriculum-schema.ts';

const curriculum = parse(fs.readFileSync(new URL('../curriculum/lessons.yaml', import.meta.url), 'utf8'));
const lessonIds = new Set<string>(curriculum.lessons.map((l: { id: string }) => l.id));
const clone = () => structuredClone(curriculum);

test('the committed curriculum is valid', () => {
  assert.deepEqual(validateCurriculum(curriculum), []);
});

test('curriculum problems are reported', () => {
  const bad = clone();
  bad.version = 2;
  bad.lessons[0].depth = 'L4';
  bad.lessons[1].video.youtube_id = 'x';
  bad.lessons[2].mappings = undefined;
  bad.lessons[3].mappings.push({ target: 'toString', why: 'inherited property is not a concept' });
  bad.stages.push({ ...bad.stages[0] });
  const problems = validateCurriculum(bad).join('\n');
  for (const expected of ['version must be 1', 'depth must be L1, L2 or L3', 'youtube_id', 'mappings must be a list',
    'unknown target "toString"', 'duplicate stage id'])
    assert.match(problems, new RegExp(expected.replace(/[()]/g, '\\$&')));
});

test('a lesson missing from its stage list is reported', () => {
  const bad = clone();
  bad.stages[0].lessons = bad.stages[0].lessons.slice(1);
  assert.match(validateCurriculum(bad).join('\n'), /is not listed in stage/);
});

test('isIsoDate accepts only real calendar dates', () => {
  assert.equal(isIsoDate('2026-12-03'), true);
  assert.equal(isIsoDate('2028-02-29'), true);
  for (const bad of ['2026-02-30', '2026-13-01', '2026-1-01', 20261203, null]) assert.equal(isIsoDate(bad), false);
});

test('the empty learning log is valid', () => {
  assert.deepEqual(validateLearningLog({ version: 1, entries: [] }, lessonIds), []);
});

test('the learning log publishes only lesson, status and date', () => {
  const log = {
    version: 1,
    entries: [
      { lesson_id: 'self-attention', status: 'passed', passed_at: '2026-12-03', score: 9 },
      { lesson_id: 'vectors', status: 'passed', passed_at: '2026-02-30' },
      { lesson_id: 'no-such-lesson', status: 'passed', passed_at: '2026-12-03' },
      { lesson_id: 'vectors', status: 'failed', passed_at: '2026-12-04' },
    ],
    note: 'private',
  };
  const problems = validateLearningLog(log, lessonIds).join('\n');
  for (const expected of ['must not be published: score', 'invalid passed_at', 'not in curriculum/lessons.yaml',
    'duplicate entry for "vectors"', 'expected "passed"', 'unexpected top-level fields: note'])
    assert.ok(problems.includes(expected), expected);
  assert.deepEqual(validateLearningLog(null, lessonIds), ['top level must be an object']);
});
