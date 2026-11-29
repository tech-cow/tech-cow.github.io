import type { ReactNode } from 'react';

/** A quiet full-width note where the reader can stop, e.g. between two groups of questions. */
export function StopPoint({ children }: { children?: ReactNode }) {
  return (
    <aside
      data-stop-point=""
      className="my-8 border-y border-dashed py-3 text-center text-sm text-fd-muted-foreground [&_p]:my-0"
    >
      {children}
    </aside>
  );
}
