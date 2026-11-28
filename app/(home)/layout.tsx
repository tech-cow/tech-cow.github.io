import type { ReactNode } from 'react';
import { HomeLayout } from 'fumadocs-ui/layouts/home';
import { baseOptions } from '@/lib/layout.shared';

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <HomeLayout
      {...baseOptions()}
      links={[
        { text: '课程', url: '/docs/linear-algebra/' },
        { text: '方法论', url: '/docs/methodology/' },
        { text: 'Daily Learning', url: '/docs/daily-learning/' },
      ]}
    >
      {children}
    </HomeLayout>
  );
}
