import Link from 'next/link';
import { getLesson, resolveMapping } from '@/lib/curriculum';

/** The lesson's mappings from curriculum/lessons.yaml as a plain list, for the "学完去哪" section. */
export function MappingList({ lessonId }: { lessonId?: string }) {
  const lesson = lessonId ? getLesson(lessonId) : undefined;
  if (!lesson) throw new Error(`MappingList: unknown lesson "${lessonId}"`);
  return (
    <ul>
      {lesson.mappings.map(resolveMapping).map((m) => (
        <li key={m.target}>
          <Link href={m.href} className="font-semibold">
            {m.title}
          </Link>{' '}
          ({m.stageTitle})：{m.why}
        </li>
      ))}
    </ul>
  );
}
