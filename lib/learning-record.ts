// Markdown export of the reader's stuck marks and latest retells on a question-path page.
// Pure function with no imports, so it can be unit tested with node --test.

export interface RecordQuestion {
  id: string;
  title: string;
}

export interface LearningRecordInput {
  lessonTitle: string;
  /** questions in frontmatter order */
  questions: RecordQuestion[];
  /** parsed localStorage values by question id; malformed values are ignored */
  stuck: Record<string, unknown>;
  retell: Record<string, unknown>;
  /** isoWithOffset of the export time */
  exportedAt: string;
}

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null;
const stuckAt = (v: unknown) => (isObject(v) && typeof v.at === 'string' ? v.at : undefined);
const retellOf = (v: unknown) =>
  isObject(v) && typeof v.text === 'string' && typeof v.at === 'string' && v.text.trim()
    ? { text: v.text, at: v.at }
    : undefined;

function entry(heading: string, stuck: unknown, retell: unknown): string {
  const lines = [heading, `- 卡点标记：${stuckAt(stuck) ?? '无'}`];
  const r = retellOf(retell);
  if (r) {
    lines.push(`- 最近一次复述（${r.at}）：`);
    for (const line of r.text.trim().replace(/\r\n?/g, '\n').split('\n')) lines.push(`  > ${line}`);
  } else {
    lines.push('- 最近一次复述：无');
  }
  return lines.join('\n');
}

/** Returns null when there is no mark and no retell, so the export button can be disabled. */
export function buildLearningRecord({ lessonTitle, questions, stuck, retell, exportedAt }: LearningRecordInput): string | null {
  const has = (id: string) => stuckAt(stuck[id]) !== undefined || retellOf(retell[id]) !== undefined;
  const known = new Set(questions.map((q) => q.id));
  const sections = questions.filter((q) => has(q.id)).map((q) => entry(`## ${q.title}（${q.id}）`, stuck[q.id], retell[q.id]));
  const orphans = [...new Set([...Object.keys(stuck), ...Object.keys(retell)])]
    .filter((id) => !known.has(id) && has(id))
    .sort();
  if (orphans.length) sections.push(['## 其他记录', ...orphans.map((id) => entry(`### ${id}`, stuck[id], retell[id]))].join('\n\n'));
  if (!sections.length) return null;
  return [`# 学习记录：${lessonTitle}\n导出时间：${exportedAt}`, ...sections].join('\n\n') + '\n';
}
