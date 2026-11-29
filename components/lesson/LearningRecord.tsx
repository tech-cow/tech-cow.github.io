import type { QuestionPathContext } from './QuestionBlock';
import { LearningRecordClient } from './LearningRecordClient';

/** Copies the reader's stuck marks and latest retells on this page as Markdown. */
export function LearningRecord({ context }: { context?: QuestionPathContext }) {
  if (!context) throw new Error('LearningRecord: only available on page_format: question-path lessons');
  return (
    <LearningRecordClient
      lessonId={context.lessonId}
      lessonTitle={context.lessonTitle}
      questions={context.questions.map((q) => ({ id: q.id, title: context.titles[q.id] ?? q.id }))}
    />
  );
}
