import assert from 'node:assert/strict';
import { test } from 'node:test';
import { buildLearningRecord } from './learning-record.ts';

const questions = [
  { id: 'q-why-many-numbers', title: '为什么一个数字不够用' },
  { id: 'q-order-matters', title: '顺序为什么重要' },
  { id: 'q-gpt2-768', title: 'GPT-2 里一个 token 为什么是 768 个数' },
];
const base = { lessonTitle: '向量', questions, exportedAt: '2026-12-01T10:30:00-08:00' };

test('nothing recorded gives null', () => {
  assert.equal(buildLearningRecord({ ...base, stuck: {}, retell: {} }), null);
  // malformed or empty values do not count
  assert.equal(buildLearningRecord({ ...base, stuck: { 'q-order-matters': 'x' }, retell: { 'q-gpt2-768': { text: ' ', at: 'x' } } }), null);
});

test('records follow frontmatter order, with multi-line retells quoted line by line', () => {
  const out = buildLearningRecord({
    ...base,
    stuck: { 'q-gpt2-768': { at: '2026-12-01T10:20:00-08:00' }, 'q-order-matters': { at: '2026-12-01T10:05:00-08:00' } },
    retell: { 'q-order-matters': { text: '位置有含义。\r\n\n[3, 4] 和 [4, 3] 不同。\n', at: '2026-12-01T10:12:00-08:00' } },
  });
  assert.equal(
    out,
    [
      '# 学习记录：向量',
      '导出时间：2026-12-01T10:30:00-08:00',
      '',
      '## 顺序为什么重要（q-order-matters）',
      '- 卡点标记：2026-12-01T10:05:00-08:00',
      '- 最近一次复述（2026-12-01T10:12:00-08:00）：',
      '  > 位置有含义。',
      '  > ',
      '  > [3, 4] 和 [4, 3] 不同。',
      '',
      '## GPT-2 里一个 token 为什么是 768 个数（q-gpt2-768）',
      '- 卡点标记：2026-12-01T10:20:00-08:00',
      '- 最近一次复述：无',
      '',
    ].join('\n'),
  );
});

test('keys for ids no longer on the page go last, under 其他记录, with the raw id', () => {
  const out = buildLearningRecord({
    ...base,
    stuck: { 'q-removed': { at: '2026-11-30T09:00:00-08:00' } },
    retell: { 'q-why-many-numbers': { text: '一个数只能描述一个量。', at: '2026-12-01T10:01:00-08:00' }, 'q-old': { text: '旧题', at: '2026-11-29T09:00:00-08:00' } },
  });
  assert.ok(out);
  const tail = out.slice(out.indexOf('## 其他记录'));
  assert.equal(
    tail,
    [
      '## 其他记录',
      '',
      '### q-old',
      '- 卡点标记：无',
      '- 最近一次复述（2026-11-29T09:00:00-08:00）：',
      '  > 旧题',
      '',
      '### q-removed',
      '- 卡点标记：2026-11-30T09:00:00-08:00',
      '- 最近一次复述：无',
      '',
    ].join('\n'),
  );
  assert.ok(out.indexOf('## 为什么一个数字不够用（q-why-many-numbers）') < out.indexOf('## 其他记录'));
});
