import type { LessonStatus } from '@/lib/source';

export interface StatusBadgeProps {
  status?: LessonStatus;
  authorReviewedAt?: string | null;
}

// Content status and author review come from the lesson frontmatter (never from the learning log).
export function statusLabel(status: LessonStatus = 'planned', authorReviewedAt?: string | null) {
  switch (status) {
    case 'planned':
      return { text: '未完成', tone: 'muted' as const, hint: '课程内容还在制作中' };
    case 'needs-author':
      return { text: '需作者处理', tone: 'warn' as const, hint: '自动生产没有通过质量检查，等待作者处理' };
    case 'draft':
    case 'published':
      if (!authorReviewedAt) return { text: '未审核初稿', tone: 'warn' as const, hint: '内容已生成，作者尚未审核' };
      return status === 'draft'
        ? { text: '初稿', tone: 'muted' as const, hint: `作者已于 ${authorReviewedAt} 审核` }
        : { text: '已发布', tone: 'ok' as const, hint: `作者已于 ${authorReviewedAt} 审核` };
  }
}

const tones = {
  muted: 'border-fd-border bg-fd-muted text-fd-muted-foreground',
  warn: 'border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300',
  ok: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300',
};

export function StatusBadge({ status, authorReviewedAt }: StatusBadgeProps) {
  const label = statusLabel(status, authorReviewedAt);
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium ${tones[label.tone]}`}
      title={label.hint}
      data-status={status ?? 'planned'}
    >
      内容状态：{label.text}
    </span>
  );
}
