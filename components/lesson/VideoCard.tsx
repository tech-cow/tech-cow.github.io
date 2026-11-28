import { getLesson } from '@/lib/curriculum';

export interface VideoCardProps {
  lessonId?: string;
  /** seconds; defaults to the lesson's video.start */
  start?: number;
  youtubeId?: string;
  title?: string;
  author?: string;
}

export function formatTimestamp(seconds: number): string {
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = seconds % 60;
  const mm = String(m).padStart(h ? 2 : 1, '0');
  return `${h ? `${h}:` : ''}${mm}:${String(s).padStart(2, '0')}`;
}

export function VideoCard(props: VideoCardProps) {
  const lesson = props.lessonId ? getLesson(props.lessonId) : undefined;
  const youtubeId = props.youtubeId ?? lesson?.video.youtube_id;
  if (!youtubeId) throw new Error(`VideoCard: no video for lesson "${props.lessonId}"`);
  const title = props.title ?? lesson?.video.title ?? '';
  const author = props.author ?? lesson?.video.author ?? '';
  const start = props.start ?? lesson?.video.start ?? 0;
  const src = `https://www.youtube-nocookie.com/embed/${encodeURIComponent(youtubeId)}?start=${start}&rel=0`;

  return (
    <figure className="not-prose my-6 flex flex-col gap-2">
      <div className="relative aspect-video w-full overflow-hidden rounded-xl border bg-fd-muted">
        <iframe
          className="absolute inset-0 size-full"
          src={src}
          title={title}
          loading="lazy"
          allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
          referrerPolicy="strict-origin-when-cross-origin"
          allowFullScreen
        />
      </div>
      <figcaption className="flex flex-wrap items-center justify-between gap-2 text-sm text-fd-muted-foreground">
        <span>
          {author} · {title}
        </span>
        {start > 0 && <span className="text-xs">从 {formatTimestamp(start)} 开始</span>}
      </figcaption>
    </figure>
  );
}
