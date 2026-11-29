import fs from 'node:fs';
import path from 'node:path';
import { fillTemplate } from '@/lib/prompt-template';

// Public prompt templates for question-path pages, read at build time like curriculum/validator-prompt.md.
// Build-time values are filled here; the reader's own text is filled in the browser.

const read = (name: string) => fs.readFileSync(path.join(process.cwd(), 'curriculum', name), 'utf8');

export const ASK_BROWSER_FIELDS = ['question_title', 'question_id', 'context', 'question'] as const;

/** curriculum/ask-prompt.md with the lesson title filled. */
export function askPromptTemplate(lessonTitle: string): string {
  return fillTemplate(read('ask-prompt.md'), { lesson_title: lessonTitle }, ASK_BROWSER_FIELDS);
}

/** curriculum/retell-prompt.md for one question, with only {{retell}} left for the browser. */
export function retellPromptTemplate(values: {
  lessonTitle: string;
  questionTitle: string;
  questionId: string;
  points: string[];
}): string {
  return fillTemplate(
    read('retell-prompt.md'),
    {
      lesson_title: values.lessonTitle,
      question_title: values.questionTitle,
      question_id: values.questionId,
      points: values.points.map((p, i) => `${i + 1}. ${p}`).join('\n'),
    },
    ['retell'],
  );
}
