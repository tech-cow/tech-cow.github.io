import Link from 'next/link';
import { getProgress } from '@/lib/curriculum';

export function ProgressBar() {
  const { passed, total } = getProgress();
  const pct = total ? Math.round((passed / total) * 100) : 0;
  return (
    <Link href="/docs/daily-learning/" className="block rounded-lg px-2 py-1.5 hover:bg-fd-accent/50">
      <div className="flex items-center justify-between text-xs text-fd-muted-foreground">
        <span>学习日志 · 已通过</span>
        <span className="font-medium text-fd-foreground">
          {passed} / {total}
        </span>
      </div>
      <div
        className="mt-1.5 h-1 overflow-hidden rounded-full bg-fd-muted"
        role="progressbar"
        aria-label="学习日志通过进度"
        aria-valuemin={0}
        aria-valuemax={total}
        aria-valuenow={passed}
      >
        <div className="h-full rounded-full bg-fd-primary" style={{ width: `${pct}%` }} />
      </div>
      <p className="mt-1 text-[11px] text-fd-muted-foreground">作者的验收记录，只读</p>
    </Link>
  );
}
