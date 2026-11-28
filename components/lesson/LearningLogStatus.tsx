import { CircleCheck, CircleDashed } from 'lucide-react';
import { getPassedEntry } from '@/lib/curriculum';

// Validation status comes only from data/learning-log.json, written by the author's main session.
export function LearningLogStatus({ lessonId }: { lessonId?: string }) {
  if (!lessonId) throw new Error('LearningLogStatus: lessonId is required');
  const entry = getPassedEntry(lessonId);
  if (entry) {
    return (
      <div className="not-prose my-4 flex items-center justify-between gap-3 rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-800 dark:text-emerald-200">
        <span className="flex items-center gap-2">
          <CircleCheck className="size-4" aria-hidden />
          学习日志：作者已通过本节闭卷验收
        </span>
        <time dateTime={entry.passed_at}>{entry.passed_at}</time>
      </div>
    );
  }
  return (
    <div className="not-prose my-4 flex items-center gap-2 rounded-lg border px-4 py-3 text-sm text-fd-muted-foreground">
      <CircleDashed className="size-4" aria-hidden />
      学习日志：作者尚未通过本节验收
    </div>
  );
}
