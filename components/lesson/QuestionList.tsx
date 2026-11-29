import { Fragment, type ReactNode } from 'react';
import Link from 'next/link';
import { groupQuestions, type QuestionMeta } from '@/lib/question-path';

export interface QuestionListProps {
  questions: QuestionMeta[];
  /** question id to its heading from the toc */
  titles: Record<string, ReactNode>;
  /** URL of the appendix page with the original material */
  appendixUrl: string;
}

const footer = [
  { href: '#hands-on', label: '动手验证' },
  { href: '#validation', label: '自测' },
  { href: '#where-next', label: '学完去哪' },
];

// The first screen of a question-path lesson: what the lesson answers, and in which order.
export function QuestionList({ questions, titles, appendixUrl }: QuestionListProps) {
  const groups = groupQuestions(questions);
  return (
    <nav aria-labelledby="question-list-title" className="not-prose mt-6 flex flex-col gap-3 rounded-xl border bg-fd-card p-4">
      <h2 id="question-list-title" className="text-base font-semibold">
        这节课要回答的问题
      </h2>
      {groups.map((group, i) => (
        <Fragment key={i}>
          <section aria-labelledby={`question-part-${i}`} className="flex flex-col gap-1">
            <h3 id={`question-part-${i}`} className="text-xs font-medium text-fd-muted-foreground">
              {group.part}
            </h3>
            <ol className="flex flex-col">
              {group.questions.map((q) => (
                <li key={q.id}>
                  <a
                    href={`#${q.id}`}
                    className="-mx-2 flex min-h-11 items-center gap-3 rounded-lg px-2 py-1.5 text-sm transition-colors hover:bg-fd-accent"
                  >
                    <span className="w-8 shrink-0 text-center text-xs tabular-nums text-fd-muted-foreground">
                      {q.number ?? '选读'}
                    </span>
                    <span className="flex-1">{titles[q.id] ?? q.id}</span>
                    <span className="shrink-0 text-xs text-fd-muted-foreground">
                      {q.level === 'core' ? '核心' : '选读'} · 约 {q.minutes} 分钟
                    </span>
                  </a>
                </li>
              ))}
            </ol>
          </section>
          {group.resumeAt !== undefined && (
            <p className="pl-9 text-xs text-fd-muted-foreground">（读到这里可以停，下次从第 {group.resumeAt} 题接着读）</p>
          )}
        </Fragment>
      ))}
      <p className="flex flex-wrap items-center gap-x-1 border-t pt-3 text-sm">
        {footer.map((link) => (
          <Fragment key={link.href}>
            <a href={link.href} className="inline-flex min-h-11 items-center px-1 underline-offset-4 hover:underline">
              {link.label}
            </a>
            <span aria-hidden className="text-fd-muted-foreground">
              ·
            </span>
          </Fragment>
        ))}
        <Link href={appendixUrl} className="inline-flex min-h-11 items-center px-1 underline-offset-4 hover:underline">
          原始讲解（附录页）
        </Link>
      </p>
    </nav>
  );
}
