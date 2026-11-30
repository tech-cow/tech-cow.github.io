import { getLesson, getStage } from '@/lib/curriculum';
import type { LessonStatus } from '@/lib/source';
import { StatusBadge } from './StatusBadge';

const layerNames = { L1: 'L1 Intuition', L2: 'L2 Implementation', L3: 'L3 Frontier' } as const;

export interface LessonMetaProps {
  lessonId?: string;
  status?: LessonStatus;
  authorReviewedAt?: string | null;
  /** question-path and article pages show only the goal, the duration and the status badge */
  compact?: boolean;
}

export function LessonMeta({ lessonId, status, authorReviewedAt, compact }: LessonMetaProps) {
  const lesson = lessonId ? getLesson(lessonId) : undefined;
  if (!lesson) throw new Error(`LessonMeta: unknown lesson "${lessonId}"`);
  const stage = getStage(lesson.stage)!;
  const tags = compact
    ? [`约 ${lesson.duration_min} 分钟`]
    : [...(stage.layers ?? []).map((l) => layerNames[l]), `约 ${lesson.duration_min} 分钟`, `目标深度 ${lesson.depth}`];
  return (
    <div className="not-prose flex flex-col gap-3">
      <p className="text-lg text-fd-muted-foreground">{lesson.goal}</p>
      <div className="flex flex-wrap items-center gap-2">
        {tags.map((tag) => (
          <span key={tag} className="rounded-md border px-2 py-0.5 text-xs text-fd-muted-foreground">
            {tag}
          </span>
        ))}
        <StatusBadge status={status} authorReviewedAt={authorReviewedAt} />
      </div>
    </div>
  );
}
