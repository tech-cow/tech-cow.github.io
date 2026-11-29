'use client';
import { useEffect, useRef, useState } from 'react';

export type CopyState = 'idle' | 'copied' | 'manual';

// One clipboard path for SelfTest, the ask panel, retells and the learning record:
// write to the clipboard, and when that fails show the text in a box for manual copying.
export function useCopy() {
  const [state, setState] = useState<CopyState>('idle');
  const [manualText, setManualText] = useState('');

  const copy = (text: string) => {
    const manual = () => {
      setManualText(text);
      setState('manual');
    };
    try {
      navigator.clipboard.writeText(text).then(() => setState('copied'), manual);
    } catch {
      // navigator.clipboard is missing outside secure contexts
      manual();
    }
  };

  return { state, manualText, copy, reset: () => setState('idle') };
}

export interface ManualCopyProps {
  text: string;
  /** what to do with the text, e.g. where to paste it */
  hint: string;
  label: string;
}

/** Shown after a failed clipboard write; the text is selected so the reader can copy it by hand. */
export function ManualCopy({ text, hint, label }: ManualCopyProps) {
  const ref = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    ref.current?.select();
  }, [text]);
  return (
    <div className="flex flex-col gap-2" role="status">
      <span className="text-sm text-fd-muted-foreground">{hint}</span>
      <textarea
        ref={ref}
        readOnly
        aria-label={label}
        className="min-h-40 w-full rounded-xl border bg-fd-muted p-3 font-mono text-xs"
        value={text}
        onFocus={(e) => e.currentTarget.select()}
      />
    </div>
  );
}
