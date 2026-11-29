import defaultMdxComponents from 'fumadocs-ui/mdx';
import type { MDXComponents } from 'mdx/types';
import {
  Checklist,
  LearningLogList,
  LearningLogStatus,
  LearningRecord,
  LessonMeta,
  MappingCallout,
  MappingList,
  Misconception,
  OutputBlock,
  ProgressBar,
  QuestionBlock,
  SelfTest,
  StageSummary,
  StatusBadge,
  StopPoint,
  VideoCard,
} from '@/components/lesson';

// Every lesson component is available in any MDX file without an import.
// On lesson pages, app/docs/[[...slug]]/page.tsx binds lessonId from the frontmatter,
// and on question-path lessons also the questions, their titles and the prompt templates.
export function getMDXComponents(components?: MDXComponents) {
  return {
    ...defaultMdxComponents,
    Checklist,
    LearningLogList,
    LearningLogStatus,
    LearningRecord,
    LessonMeta,
    MappingCallout,
    MappingList,
    Misconception,
    OutputBlock,
    ProgressBar,
    QuestionBlock,
    SelfTest,
    StageSummary,
    StatusBadge,
    StopPoint,
    VideoCard,
    ...components,
  } satisfies MDXComponents;
}

export const useMDXComponents = getMDXComponents;

declare global {
  type MDXProvidedComponents = ReturnType<typeof getMDXComponents>;
}
