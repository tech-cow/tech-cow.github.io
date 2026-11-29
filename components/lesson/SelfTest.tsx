import fs from 'node:fs';
import path from 'node:path';
import { getLesson } from '@/lib/curriculum';
import { Checklist } from './Checklist';
import { SelfTestClient } from './SelfTestClient';

export interface SelfTestProps {
  lessonId?: string;
  /** closed-book questions; visitors tick the ones they can answer */
  questions: string[];
  /** transfer question applied to a new scenario */
  transfer?: string;
  /** mark the questions as draft questions */
  draft?: boolean;
  /** bound by the page on question-path lessons */
  questionPath?: boolean;
}

const TEMPLATE_PATH = path.join(process.cwd(), 'curriculum', 'validator-prompt.md');

/** Keep only the rule block for this depth and drop template comments. */
export function buildValidatorPrompt(
  template: string,
  values: { lesson_title: string; lesson_goal: string; depth: string; questions: string },
): string {
  const keep = values.depth === 'L1' ? 'L1' : 'L2L3';
  let out = template.replace(/<!-- rule:(\w+) -->([\s\S]*?)<!-- \/rule:\1 -->/g, (_, rule: string, body: string) =>
    rule === keep ? body.trim() : '',
  );
  out = out.replace(/<!--[\s\S]*?-->/g, '');
  // Function replacer: lesson text may contain "$$" (math) or "$&", which a string replacement would expand.
  for (const [key, value] of Object.entries(values)) out = out.replaceAll(`{{${key}}}`, () => value);
  if (out.includes('<!--') || out.includes('{{lesson_') || !out.includes('{{answer}}'))
    throw new Error('curriculum/validator-prompt.md: unresolved markers or missing {{answer}}');
  return out.replace(/\n{3,}/g, '\n\n').trim() + '\n';
}

export function SelfTest({ lessonId, questions, transfer, draft, questionPath }: SelfTestProps) {
  const lesson = lessonId ? getLesson(lessonId) : undefined;
  if (!lesson) throw new Error(`SelfTest: unknown lesson "${lessonId}"`);
  const numbered = [...questions, ...(transfer ? [`迁移题：${transfer}`] : [])]
    .map((q, i) => `${i + 1}. ${q}`)
    .join('\n');
  const promptTemplate = buildValidatorPrompt(fs.readFileSync(TEMPLATE_PATH, 'utf8'), {
    lesson_title: lesson.title_zh === lesson.title ? lesson.title : `${lesson.title} (${lesson.title_zh})`,
    lesson_goal: lesson.goal,
    depth: lesson.depth,
    questions: numbered,
  });

  return (
    <div className="flex flex-col">
      <Checklist id={`${lesson.id}:validation`} items={questions} title="闭卷题" label={draft ? '草稿题' : undefined} />
      {transfer && (
        <div className="not-prose my-2 rounded-xl border px-4 py-3 text-sm">
          <span className="mr-2 font-semibold">迁移题</span>
          {transfer}
          {draft && <span className="ml-2 text-xs text-amber-700 dark:text-amber-300">(草稿题)</span>}
        </div>
      )}
      {/* questionPath is passed only when set, so other pages keep the exact same props */}
      <SelfTestClient lessonId={lesson.id} promptTemplate={promptTemplate} {...(questionPath && { questionPath })} />
    </div>
  );
}
