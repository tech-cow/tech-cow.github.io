import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  CHATGPT_URL_KEY,
  DEFAULT_CHATGPT_URL,
  clockTime,
  isoWithOffset,
  normalizeChatgptUrl,
  recordKey,
  recordPrefix,
} from './learning-store.ts';

test('storage keys follow the documented layout', () => {
  assert.equal(recordKey('stuck', 'vectors', 'q-order-matters'), 'learning-studio:stuck:vectors:q-order-matters');
  assert.equal(recordKey('retell', 'vectors', 'q-gpt2-768'), 'learning-studio:retell:vectors:q-gpt2-768');
  assert.equal(recordPrefix('retell', 'vectors'), 'learning-studio:retell:vectors:');
  assert.equal(CHATGPT_URL_KEY, 'learning-studio:chatgpt-url');
});

test('normalizeChatgptUrl accepts only https://chatgpt.com/ addresses', () => {
  const project = 'https://chatgpt.com/g/g-p-abc123-vectors/project';
  assert.equal(normalizeChatgptUrl(project), project);
  assert.equal(normalizeChatgptUrl(`  ${project}\n`), project);
  assert.equal(normalizeChatgptUrl('https://chatgpt.com/'), 'https://chatgpt.com/');
  for (const bad of [
    'https://chatgpt.com',
    'http://chatgpt.com/',
    'https://chatgpt.com.evil.example/',
    'https://evil.example/https://chatgpt.com/',
    'javascript:alert(1)',
    'https://chatgpt.com/ x',
    '',
    null,
    42,
  ])
    assert.equal(normalizeChatgptUrl(bad), DEFAULT_CHATGPT_URL, String(bad));
});

test('isoWithOffset writes local time with the offset', () => {
  const instant = new Date('2026-12-01T18:05:00Z');
  assert.equal(isoWithOffset(instant, -480), '2026-12-01T10:05:00-08:00');
  assert.equal(isoWithOffset(instant, 0), '2026-12-01T18:05:00+00:00');
  assert.equal(isoWithOffset(instant, 330), '2026-12-01T23:35:00+05:30');
  assert.equal(isoWithOffset(instant, 480), '2026-12-02T02:05:00+08:00');
  assert.equal(isoWithOffset(new Date('2026-03-01T00:30:00Z'), -570), '2026-02-28T15:00:00-09:30');
  assert.match(isoWithOffset(new Date()), /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}$/);
});

test('clockTime keeps the time of day as recorded', () => {
  assert.equal(clockTime('2026-12-01T14:32:09+08:00'), '14:32');
  assert.equal(clockTime('not a time'), '');
});
