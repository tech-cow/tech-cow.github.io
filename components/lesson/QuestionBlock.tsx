import type { ReactNode } from 'react';
import type { QuestionMeta } from '@/lib/question-path';
import { retellPromptTemplate } from './question-path-prompts';
import { QuestionBlockClient } from './QuestionBlockClient';

/** What app/docs/[[...slug]]/page.tsx binds into the question-path components. */
export interface QuestionPathContext {
  lessonId: string;
  /** title_zh from curriculum/lessons.yaml */
  lessonTitle: string;
  questions: QuestionMeta[];
  /** question id to its heading text from the toc */
  titles: Record<string, string>;
}

export interface QuestionBlockProps {
  /** a question id from the frontmatter `questions`; the "## ... [#q-...]" heading goes right before the block */
  id: string;
  /** the key points of the answer, sent with the reader's retell */
  points: string[];
  children?: ReactNode;
  context?: QuestionPathContext;
}

export function QuestionBlock({ id, points, children, context }: QuestionBlockProps) {
  if (!context) throw new Error(`QuestionBlock "${id}": only available on page_format: question-path lessons`);
  const meta = context.questions.find((q) => q.id === id);
  if (!meta) throw new Error(`QuestionBlock: id "${id}" is not in the frontmatter questions`);
  if (!Array.isArray(points) || points.length === 0 || points.some((p) => typeof p !== 'string' || !p.trim()))
    throw new Error(`QuestionBlock "${id}": points must be a non-empty list of strings`);
  const retellPrompt = retellPromptTemplate({
    lessonTitle: context.lessonTitle,
    questionTitle: context.titles[id] ?? id,
    questionId: id,
    points,
  });
  return (
    <QuestionBlockClient lessonId={context.lessonId} id={id} level={meta.level} minutes={meta.minutes} retellPrompt={retellPrompt}>
      {children}
    </QuestionBlockClient>
  );
}
