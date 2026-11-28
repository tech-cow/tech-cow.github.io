import Link from 'next/link';
import { getLearningLog, getLesson, getStage, lessonUrl } from '@/lib/curriculum';

// Public learning log: only lesson, status and date. Nothing else is published.
export function LearningLogList() {
  const entries = [...getLearningLog().entries]
    .filter((e) => e.status === 'passed')
    .sort((a, b) => b.passed_at.localeCompare(a.passed_at));
  if (entries.length === 0) {
    return <p className="text-fd-muted-foreground">还没有通过记录。</p>;
  }
  return (
    <div className="not-prose overflow-hidden rounded-xl border">
      <table className="w-full text-sm">
        <thead className="bg-fd-muted text-left text-fd-muted-foreground">
          <tr>
            <th className="px-4 py-2 font-medium">课程</th>
            <th className="px-4 py-2 font-medium">阶段</th>
            <th className="px-4 py-2 font-medium">通过日期</th>
          </tr>
        </thead>
        <tbody>
          {entries.map((e) => {
            const lesson = getLesson(e.lesson_id)!;
            return (
              <tr key={e.lesson_id} className="border-t">
                <td className="px-4 py-2">
                  <Link href={lessonUrl(lesson)} className="font-medium underline-offset-4 hover:underline">
                    ✓ {lesson.title}
                  </Link>
                </td>
                <td className="px-4 py-2 text-fd-muted-foreground">{getStage(lesson.stage)!.title}</td>
                <td className="px-4 py-2">
                  <time dateTime={e.passed_at}>{e.passed_at}</time>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
