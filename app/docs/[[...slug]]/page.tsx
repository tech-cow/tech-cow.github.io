import type { ComponentProps } from 'react';
import type { Metadata } from 'next';
import Link from 'next/link';
import { notFound } from 'next/navigation';
import { DocsBody, DocsDescription, DocsPage, DocsTitle } from 'fumadocs-ui/layouts/docs/page';
import { createRelativeLink } from 'fumadocs-ui/mdx';
import type { TOCItemType } from 'fumadocs-core/toc';
import { source } from '@/lib/source';
import { getLesson, getStage, stageUrl } from '@/lib/curriculum';
import { validateContent } from '@/lib/validate-content';
import { stageContent } from '@/lib/stage-content';
import { getMDXComponents } from '@/components/mdx';
import {
  LearningLogStatus,
  LessonMeta,
  MAPPING_ANCHOR,
  MAPPING_TITLE,
  MappingCallout,
  SelfTest,
  VideoCard,
} from '@/components/lesson';

export default async function Page(props: PageProps<'/docs/[[...slug]]'>) {
  validateContent();
  const params = await props.params;
  const page = source.getPage(params.slug);
  if (!page) notFound();

  const MDX = page.data.body;
  const data = page.data;
  const lesson = data.lesson_id ? getLesson(data.lesson_id) : undefined;
  const components = getMDXComponents({
    a: createRelativeLink(source, page),
    // On lesson pages these components pick up the lesson from the frontmatter.
    ...(lesson && {
      VideoCard: (p: ComponentProps<typeof VideoCard>) => (
        <VideoCard lessonId={lesson.id} start={data.video_start} {...p} />
      ),
      MappingCallout: (p: ComponentProps<typeof MappingCallout>) => <MappingCallout lessonId={lesson.id} {...p} />,
      LearningLogStatus: (p: ComponentProps<typeof LearningLogStatus>) => (
        <LearningLogStatus lessonId={lesson.id} {...p} />
      ),
      SelfTest: (p: ComponentProps<typeof SelfTest>) => <SelfTest lessonId={lesson.id} {...p} />,
      LessonMeta: (p: ComponentProps<typeof LessonMeta>) => (
        <LessonMeta lessonId={lesson.id} status={data.status} authorReviewedAt={data.author_reviewed_at} {...p} />
      ),
    }),
  });

  if (!lesson) {
    return (
      <DocsPage toc={data.toc} full={data.full}>
        <DocsTitle>{data.title}</DocsTitle>
        <DocsDescription className="mb-0">{data.description}</DocsDescription>
        <DocsBody>
          <MDX components={components} />
        </DocsBody>
      </DocsPage>
    );
  }

  const stage = getStage(lesson.stage)!;
  const toc: TOCItemType[] = [{ title: MAPPING_TITLE, url: `#${MAPPING_ANCHOR}`, depth: 2 }, ...data.toc];
  return (
    <DocsPage toc={toc} full={data.full} breadcrumb={{ enabled: false }}>
      <nav aria-label="Breadcrumb" className="text-sm text-fd-muted-foreground">
        <Link href={stageUrl(stage.id)} className="hover:text-fd-foreground">
          {stageContent[stage.id]?.short ?? stage.title}
        </Link>{' '}
        / Lesson {String(lesson.order).padStart(2, '0')}
      </nav>
      <DocsTitle>{data.title}</DocsTitle>
      <LessonMeta lessonId={lesson.id} status={data.status} authorReviewedAt={data.author_reviewed_at} />
      <DocsBody>
        <VideoCard lessonId={lesson.id} start={data.video_start} />
        <MappingCallout lessonId={lesson.id} />
        <MDX components={components} />
      </DocsBody>
    </DocsPage>
  );
}

export async function generateStaticParams() {
  return source.generateParams();
}

export async function generateMetadata(props: PageProps<'/docs/[[...slug]]'>): Promise<Metadata> {
  const params = await props.params;
  const page = source.getPage(params.slug);
  if (!page) notFound();
  return {
    title: page.data.title,
    description: page.data.description,
  };
}
