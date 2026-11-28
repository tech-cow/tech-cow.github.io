import type { ReactNode } from 'react';
import { DocsLayout } from 'fumadocs-ui/layouts/docs';
import type * as PageTree from 'fumadocs-core/page-tree';
import { source } from '@/lib/source';
import { baseOptions } from '@/lib/layout.shared';
import { getCurriculum, getPassedEntry, lessonUrl, stageLabel, stageUrl } from '@/lib/curriculum';
import { ProgressBar } from '@/components/lesson';
import { stageContent } from '@/lib/stage-content';

const strip = (url: string) => url.replace(/\/$/, '');

function Glyph({ symbol, label }: { symbol: string; label: string }) {
  return (
    <span className="inline-flex w-4 justify-center text-fd-muted-foreground" title={label}>
      <span aria-hidden>{symbol}</span>
      <span className="sr-only">{label}</span>
    </span>
  );
}

// Lesson items get "n. Title" and a learning-log mark; later milestones get a diamond.
function decorateTree(tree: PageTree.Root): PageTree.Root {
  const { lessons, stages } = getCurriculum();
  const byUrl = new Map(lessons.map((l) => [strip(lessonUrl(l)), l]));
  const laterStages = new Map(stages.filter((s) => !s.lessons?.length).map((s) => [strip(stageUrl(s.id)), s]));
  // v1 stages list their milestone page inside the lesson section, so a short name is enough there.
  const v1Stages = new Map(stages.filter((s) => s.lessons?.length).map((s) => [strip(stageUrl(s.id)), s]));

  const visit = (node: PageTree.Node): PageTree.Node => {
    if (node.type === 'folder') {
      // A milestone folder with only its index page renders as a plain page, not an empty expander.
      if (node.index && node.children.length === 0) return visit(node.index);
      return { ...node, children: node.children.map(visit) };
    }
    if (node.type !== 'page') return node;
    const url = strip(node.url);
    if (url === '/docs/methodology') return { ...node, name: '方法论' };
    const lesson = byUrl.get(url);
    if (lesson) {
      const passed = Boolean(getPassedEntry(lesson.id));
      return {
        ...node,
        name: `${lesson.order}. ${lesson.title}`,
        icon: passed ? <Glyph symbol="✓" label="学习日志已通过" /> : <Glyph symbol="○" label="尚未通过" />,
      };
    }
    const v1Stage = v1Stages.get(url);
    if (v1Stage) return { ...node, name: `${stageLabel(v1Stage)}总览` };
    const later = laterStages.get(url);
    if (later)
      return { ...node, name: stageContent[later.id]?.short ?? later.title, icon: <Glyph symbol="◇" label="后续阶段" /> };
    return node;
  };
  return { ...tree, children: tree.children.map(visit) };
}

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <DocsLayout tree={decorateTree(source.getPageTree())} {...baseOptions()} sidebar={{ banner: <ProgressBar /> }}>
      {children}
    </DocsLayout>
  );
}
