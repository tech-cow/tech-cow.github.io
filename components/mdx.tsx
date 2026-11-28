import defaultMdxComponents from 'fumadocs-ui/mdx';
import type { MDXComponents } from 'mdx/types';
import {
  Checklist,
  LearningLogList,
  LearningLogStatus,
  LessonMeta,
  MappingCallout,
  OutputBlock,
  ProgressBar,
  SelfTest,
  StageSummary,
  StatusBadge,
  VideoCard,
} from '@/components/lesson';

// Every lesson component is available in any MDX file without an import.
// On lesson pages, app/docs/[[...slug]]/page.tsx binds lessonId from the frontmatter.
export function getMDXComponents(components?: MDXComponents) {
  return {
    ...defaultMdxComponents,
    Checklist,
    LearningLogList,
    LearningLogStatus,
    LessonMeta,
    MappingCallout,
    OutputBlock,
    ProgressBar,
    SelfTest,
    StageSummary,
    StatusBadge,
    VideoCard,
    ...components,
  } satisfies MDXComponents;
}

export const useMDXComponents = getMDXComponents;

declare global {
  type MDXProvidedComponents = ReturnType<typeof getMDXComponents>;
}
