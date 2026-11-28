import Link from 'next/link';
import { Callout } from 'fumadocs-ui/components/callout';
import { getLesson, resolveMapping } from '@/lib/curriculum';

export const MAPPING_ANCHOR = 'mapping';
export const MAPPING_TITLE = '这节课在后面哪里会用到';

export function MappingCallout({ lessonId }: { lessonId?: string }) {
  const lesson = lessonId ? getLesson(lessonId) : undefined;
  if (!lesson) throw new Error(`MappingCallout: unknown lesson "${lessonId}"`);
  const items = lesson.mappings.map(resolveMapping);
  return (
    <div id={MAPPING_ANCHOR} className="scroll-mt-24">
      <Callout type="info" title={MAPPING_TITLE}>
        <ul className="my-0">
          {items.map((m) => (
            <li key={m.target}>
              <Link href={m.href} className="font-semibold">
                {m.title}
              </Link>{' '}
              ({m.stageTitle})：{m.why}
            </li>
          ))}
        </ul>
      </Callout>
    </div>
  );
}
