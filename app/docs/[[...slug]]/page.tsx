import { isValidElement, type ComponentProps, type ReactNode } from 'react';
import type { Metadata } from 'next';
import Link from 'next/link';
import { notFound } from 'next/navigation';
import { DocsBody, DocsDescription, DocsPage, DocsTitle } from 'fumadocs-ui/layouts/docs/page';
import { createRelativeLink } from 'fumadocs-ui/mdx';
import type { TOCItemType } from 'fumadocs-core/toc';
import { source } from '@/lib/source';
import { getLesson, getStage, stageUrl } from '@/lib/curriculum';
import { validateContent } from '@/lib/validate-content';
import { QUESTION_PATH, trimSlash } from '@/lib/question-path';
import { ARTICLE, ARTICLE_TOC_DEPTH, tocUpToDepth } from '@/lib/article';
import { stageContent } from '@/lib/stage-content';
import { getMDXComponents } from '@/components/mdx';
import {
  AskPanel,
  LearningLogStatus,
  LearningRecord,
  LessonMeta,
  MAPPING_ANCHOR,
  MAPPING_TITLE,
  MappingCallout,
  MappingList,
  QuestionBlock,
  QuestionList,
  SelfTest,
  VideoCard,
  type QuestionPathContext,
} from '@/components/lesson';
import { askPromptTemplate } from '@/components/lesson/question-path-prompts';

/** Plain text of a toc title (a string, or JSX when the heading has inline formatting). */
function nodeText(node: ReactNode): string {
  if (typeof node === 'string' || typeof node === 'number') return String(node);
  if (Array.isArray(node)) return node.map(nodeText).join('');
  if (isValidElement<{ children?: ReactNode }>(node)) return nodeText(node.props.children);
  return '';
}

export default async function Page(props: PageProps<'/docs/[[...slug]]'>) {
  validateContent();
  const params = await props.params;
  const page = source.getPage(params.slug);
  if (!page) notFound();

  const MDX = page.data.body;
  const data = page.data;
  const lesson = data.lesson_id ? getLesson(data.lesson_id) : undefined;
  // Question-path lessons (frontmatter page_format); validateContent has checked questions, headings and appendix.
  const tocTitles = new Map(data.toc.filter((t) => t.depth === 2).map((t) => [t.url.slice(1), t.title]));
  const questionPath: QuestionPathContext | undefined =
    lesson && data.page_format === QUESTION_PATH && data.questions
      ? {
          lessonId: lesson.id,
          lessonTitle: lesson.title_zh,
          questions: data.questions,
          titles: Object.fromEntries(data.questions.map((q) => [q.id, nodeText(tocTitles.get(q.id))])),
        }
      : undefined;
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
      MappingList: (p: ComponentProps<typeof MappingList>) => <MappingList lessonId={lesson.id} {...p} />,
    }),
    ...(questionPath && {
      SelfTest: (p: ComponentProps<typeof SelfTest>) => (
        <SelfTest lessonId={questionPath.lessonId} questionPath {...p} />
      ),
      QuestionBlock: (p: ComponentProps<typeof QuestionBlock>) => <QuestionBlock context={questionPath} {...p} />,
      LearningRecord: (p: ComponentProps<typeof LearningRecord>) => <LearningRecord context={questionPath} {...p} />,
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
  const breadcrumb = (
    <nav aria-label="Breadcrumb" className="text-sm text-fd-muted-foreground">
      <Link href={stageUrl(stage.id)} className="hover:text-fd-foreground">
        {stageContent[stage.id]?.short ?? stage.title}
      </Link>{' '}
      / Lesson {String(lesson.order).padStart(2, '0')}
    </nav>
  );

  if (questionPath) {
    const appendix = source.getPages().find((p) => trimSlash(p.url) === trimSlash(data.appendix ?? ''));
    if (!appendix) throw new Error(`${page.path}: appendix ${data.appendix} is not a page`);
    // No top video or mapping callout; the TOC is the page's own headings.
    return (
      <DocsPage toc={data.toc} full={data.full} breadcrumb={{ enabled: false }}>
        {breadcrumb}
        <DocsTitle>{lesson.title_zh}</DocsTitle>
        <LessonMeta lessonId={lesson.id} status={data.status} authorReviewedAt={data.author_reviewed_at} compact />
        <QuestionList
          questions={questionPath.questions}
          titles={Object.fromEntries(questionPath.questions.map((q) => [q.id, tocTitles.get(q.id)]))}
          appendixUrl={`${trimSlash(appendix.url)}/`}
        />
        <DocsBody data-ask-scope="">
          <MDX components={components} />
        </DocsBody>
        <AskPanel lessonTitle={lesson.title_zh} askPrompt={askPromptTemplate(lesson.title_zh)} titles={questionPath.titles} />
      </DocsPage>
    );
  }

  if (data.page_format === ARTICLE) {
    // Title, goal and status, then the imported body. No top video or mapping; the TOC lists h1 and h2 only.
    return (
      <DocsPage toc={tocUpToDepth(data.toc, ARTICLE_TOC_DEPTH)} full={data.full} breadcrumb={{ enabled: false }}>
        {breadcrumb}
        <DocsTitle>{lesson.title_zh}</DocsTitle>
        <LessonMeta lessonId={lesson.id} status={data.status} authorReviewedAt={data.author_reviewed_at} compact />
        <DocsBody data-ask-scope="">
          <MDX components={components} />
        </DocsBody>
        <AskPanel lessonTitle={lesson.title_zh} askPrompt={askPromptTemplate(lesson.title_zh)} titles={{}} />
      </DocsPage>
    );
  }

  const toc: TOCItemType[] = [{ title: MAPPING_TITLE, url: `#${MAPPING_ANCHOR}`, depth: 2 }, ...data.toc];
  return (
    <DocsPage toc={toc} full={data.full} breadcrumb={{ enabled: false }}>
      {breadcrumb}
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
