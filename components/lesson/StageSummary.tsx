import Link from 'next/link';
import { getStage, getStageLessons, getPassedEntry, lessonUrl, stageLabel } from '@/lib/curriculum';
import { stageContent } from '@/lib/stage-content';

const layerNames = { L1: 'L1 Intuition', L2: 'L2 Implementation', L3: 'L3 Frontier' } as const;

// Milestone header: goal, time budget, acceptance criteria and (for v1 stages) the lesson list.
export function StageSummary({ stage: stageId }: { stage: string }) {
  const stage = getStage(stageId);
  if (!stage) throw new Error(`StageSummary: unknown stage "${stageId}"`);
  const content = stageContent[stage.id];
  const lessons = getStageLessons(stage.id);
  return (
    <div className="not-prose my-6 flex flex-col gap-4">
      <dl className="grid gap-x-6 gap-y-3 rounded-xl border bg-fd-card p-4 text-sm sm:grid-cols-[auto_1fr]">
        <dt className="font-medium text-fd-muted-foreground">阶段</dt>
        <dd>
          {stageLabel(stage)} · {stage.title_zh}
        </dd>
        <dt className="font-medium text-fd-muted-foreground">时长</dt>
        <dd>{stage.hours} 小时 (第一轮预算，含课程、实验、深挖和验收)</dd>
        <dt className="font-medium text-fd-muted-foreground">课程层级</dt>
        <dd>{stage.layers ? stage.layers.map((l) => layerNames[l]).join('、') : '本阶段课程尚未制作'}</dd>
        <dt className="font-medium text-fd-muted-foreground">主题</dt>
        <dd>{content?.topics}</dd>
        <dt className="font-medium text-fd-muted-foreground">验收标准</dt>
        <dd>{content?.acceptance}</dd>
      </dl>
      {lessons.length > 0 && (
        <ol className="grid gap-2 sm:grid-cols-2">
          {lessons.map((lesson) => {
            const passed = getPassedEntry(lesson.id);
            return (
              <li key={lesson.id}>
                <Link
                  href={lessonUrl(lesson)}
                  className="flex h-full flex-col gap-1 rounded-xl border p-3 transition-colors hover:bg-fd-accent/60"
                >
                  <span className="text-sm font-medium">
                    <span aria-hidden className="mr-1.5 text-fd-muted-foreground">
                      {passed ? '✓' : '○'}
                    </span>
                    {lesson.order}. {lesson.title}
                    {lesson.title_zh !== lesson.title && (
                      <span className="ml-1.5 text-fd-muted-foreground">{lesson.title_zh}</span>
                    )}
                  </span>
                  <span className="text-xs text-fd-muted-foreground">{lesson.goal}</span>
                </Link>
              </li>
            );
          })}
        </ol>
      )}
    </div>
  );
}
