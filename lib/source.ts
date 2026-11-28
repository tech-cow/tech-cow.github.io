import { loader } from 'fumadocs-core/source';
import { lucideIconsPlugin } from 'fumadocs-core/source/lucide-icons';
import { defineDocs } from 'fumadocs-mdx/macro';
import { metaSchema, pageSchema } from 'fumadocs-core/source/schema';
import { z } from 'zod';
import { docsRoute } from './shared';

// Lesson pages carry the mutable per-lesson fields; stable fields live in curriculum/lessons.yaml.
export const lessonStatuses = ['planned', 'draft', 'needs-author', 'published'] as const;
export type LessonStatus = (typeof lessonStatuses)[number];

const isoDate = z
  .union([z.string().regex(/^\d{4}-\d{2}-\d{2}$/), z.date()])
  .transform((v) => (typeof v === 'string' ? v : v.toISOString().slice(0, 10)));

const docSchema = pageSchema.extend({
  lesson_id: z.string().optional(),
  status: z.enum(lessonStatuses).optional(),
  // YAML `author_reviewed_at:` with no value parses as null.
  author_reviewed_at: isoDate.nullish(),
  video_start: z.number().int().nonnegative().optional(),
});

// Only content/docs is a page source; content-raw/ (raw captures) is never compiled.
const docs = defineDocs({
  dir: 'content/docs',
  docs: {
    schema: docSchema,
  },
  meta: {
    schema: metaSchema,
  },
});

export const source = loader({
  baseUrl: docsRoute,
  source: docs.toFumadocsSource(),
  plugins: [lucideIconsPlugin()],
});

export type DocPage = NonNullable<ReturnType<typeof source.getPage>>;
