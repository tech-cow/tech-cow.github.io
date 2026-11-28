import type { Metadata } from 'next';
import type { ReactNode } from 'react';
import { Provider } from '@/components/provider';
import { appName, siteUrl } from '@/lib/shared';
import 'katex/dist/katex.css';
import './global.css';

export const metadata: Metadata = {
  metadataBase: new URL(siteUrl),
  title: { default: `${appName} · LLM Inference`, template: `%s · ${appName}` },
  description: '面向推理系统的 LLM Inference 学习站：从模型内部的计算推导推理系统为什么这样设计。',
};

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <html lang="zh-CN" suppressHydrationWarning>
      <body className="flex min-h-screen flex-col">
        <Provider>{children}</Provider>
      </body>
    </html>
  );
}
