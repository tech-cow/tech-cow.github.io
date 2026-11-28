import Link from 'next/link';
import { ArrowRight } from 'lucide-react';
import { getProgress, getStages, getStageLessons, stageLabel, stageUrl } from '@/lib/curriculum';
import { stageContent } from '@/lib/stage-content';

const abilities = [
  { name: 'Explain', text: '不看资料，独立解释一个概念。' },
  { name: 'Derive', text: '从模型配置推导 Tensor Shape、显存占用和性能瓶颈。' },
  { name: 'Implement', text: '能够写出简化版实现，验证自己的理解。' },
  { name: 'Diagnose', text: '在真实推理系统中，根据指标定位性能问题。' },
];

export default function HomePage() {
  const stages = getStages();
  const { passed, total } = getProgress();
  return (
    <main className="mx-auto flex w-full max-w-5xl flex-1 flex-col gap-14 px-4 py-12 md:py-16">
      <section className="flex flex-col gap-5">
        <p className="text-sm font-medium text-fd-muted-foreground">Learning Studio · LLM Inference</p>
        <h1 className="text-3xl font-bold leading-tight md:text-4xl">
          面向推理系统的 LLM Inference 学习站
        </h1>
        <p className="max-w-2xl text-lg text-fd-muted-foreground">
          从模型内部的计算，推导推理系统为什么这样设计。
        </p>
        <div className="flex flex-wrap items-center gap-3">
          <Link
            href="/docs/linear-algebra/"
            className="inline-flex items-center gap-1.5 rounded-lg bg-fd-primary px-4 py-2 text-sm font-medium text-fd-primary-foreground hover:opacity-90"
          >
            从阶段零开始
            <ArrowRight className="size-4" aria-hidden />
          </Link>
          <Link
            href="/docs/methodology/"
            className="inline-flex items-center rounded-lg border px-4 py-2 text-sm font-medium hover:bg-fd-accent"
          >
            方法论
          </Link>
          <Link href="/docs/daily-learning/" className="text-sm text-fd-muted-foreground hover:text-fd-foreground">
            学习日志 · 已通过 {passed} / {total}
          </Link>
        </div>
        <p className="text-sm text-fd-muted-foreground">
          每节课三层：Intuition、Implementation、Frontier。
          <Link href="/docs/methodology/#three-layers" className="ml-1 underline underline-offset-4 hover:text-fd-foreground">
            为什么这样分层
          </Link>
        </p>
      </section>

      <section className="flex flex-col gap-4">
        <h2 className="text-xl font-semibold">要建立的四种能力</h2>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {abilities.map((a) => (
            <div key={a.name} className="rounded-xl border bg-fd-card p-4">
              <p className="font-semibold">{a.name}</p>
              <p className="mt-1 text-sm text-fd-muted-foreground">{a.text}</p>
            </div>
          ))}
        </div>
        <p className="text-sm text-fd-muted-foreground">这四项才是学习的验收标准，而不是看完了多少小时的视频。</p>
      </section>

      <section className="flex flex-col gap-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-xl font-semibold">学习路线</h2>
          <span className="text-sm text-fd-muted-foreground">
            第一轮约 {stages.reduce((n, s) => n + s.hours, 0)} 小时，含课程、实验、深挖和验收
          </span>
        </div>
        <ol className="grid gap-3 md:grid-cols-2">
          {stages.map((stage) => {
            const lessons = getStageLessons(stage.id);
            const content = stageContent[stage.id];
            return (
              <li key={stage.id}>
                <Link
                  href={stageUrl(stage.id)}
                  className="flex h-full flex-col gap-2 rounded-xl border bg-fd-card p-4 transition-colors hover:bg-fd-accent/60"
                >
                  <div className="flex items-center justify-between gap-2 text-xs text-fd-muted-foreground">
                    <span>
                      {stageLabel(stage)} · {stage.hours} 小时
                    </span>
                    <span>{lessons.length ? `${lessons.length} 节课 · ${stage.layers?.join(' + ')}` : '课程尚未制作'}</span>
                  </div>
                  <p className="font-semibold">
                    {stage.title_zh}
                    <span className="ml-2 text-sm font-normal text-fd-muted-foreground">{stage.title}</span>
                  </p>
                  <p className="text-sm text-fd-muted-foreground">{content?.topics}</p>
                  <p className="text-sm">
                    <span className="font-medium">验收：</span>
                    {content?.acceptance}
                  </p>
                </Link>
              </li>
            );
          })}
        </ol>
      </section>
    </main>
  );
}
