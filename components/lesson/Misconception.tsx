import type { CSSProperties, ReactNode } from 'react';
import { Callout } from 'fumadocs-ui/components/callout';
import { MessageCircleQuestion } from 'lucide-react';

export interface MisconceptionProps {
  /** the wrong belief, quoted in the title */
  belief: string;
  children?: ReactNode;
}

// One fixed style (violet, question icon), distinct from the blue info callouts and the plain MappingList.
const style = { '--callout-color': 'oklch(60.6% 0.25 292.717)' } as CSSProperties;

export function Misconception({ belief, children }: MisconceptionProps) {
  if (!belief) throw new Error('Misconception: belief is required');
  return (
    <Callout
      data-misconception=""
      style={style}
      icon={<MessageCircleQuestion className="size-5 -me-0.5 text-(--callout-color)" aria-hidden />}
      title={`如果你也以为“${belief}”`}
    >
      {children}
    </Callout>
  );
}
