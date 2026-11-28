'use client';
import { useEffect, useRef, useState } from 'react';
import { ArrowUpRight } from 'lucide-react';

export interface SelfTestClientProps {
  lessonId: string;
  /** validator prompt with every placeholder filled except {{answer}} */
  promptTemplate: string;
}

const answerKey = (lessonId: string) => `learning-studio:selftest:${lessonId}`;
const CHATGPT_URL = 'https://chatgpt.com/';

export function SelfTestClient({ lessonId, promptTemplate }: SelfTestClientProps) {
  const [answer, setAnswer] = useState('');
  const [state, setState] = useState<'idle' | 'copied' | 'manual'>('idle');
  const [manualText, setManualText] = useState('');
  const manualRef = useRef<HTMLTextAreaElement>(null);

  // Read saved answer only after mount so server and client markup match.
  useEffect(() => {
    try {
      setAnswer(localStorage.getItem(answerKey(lessonId)) ?? '');
    } catch {
      // storage unavailable
    }
  }, [lessonId]);

  useEffect(() => {
    if (state === 'manual') manualRef.current?.select();
  }, [state]);

  const onChange = (value: string) => {
    setAnswer(value);
    setState('idle');
    try {
      localStorage.setItem(answerKey(lessonId), value);
    } catch {
      // keep in memory only
    }
  };

  const onSubmit = () => {
    const text = promptTemplate.replace('{{answer}}', () => answer.trim() || '(未作答)');
    // Open synchronously inside the click so the popup is not blocked, then copy.
    window.open(CHATGPT_URL, '_blank', 'noopener,noreferrer');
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

  return (
    <div className="not-prose my-4 flex flex-col gap-3">
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <span className="text-sm font-semibold">自己试试</span>
        <span className="text-xs text-fd-muted-foreground">作答只保存在你的浏览器里，在你自己的 ChatGPT 中评分</span>
      </div>
      <textarea
        aria-label="你的回答"
        className="min-h-32 w-full rounded-xl border bg-fd-background p-3 text-sm outline-none focus-visible:ring-2 focus-visible:ring-fd-ring"
        placeholder="不看资料，用自己的话回答上面的题目……"
        value={answer}
        onChange={(e) => onChange(e.target.value)}
      />
      <div className="flex flex-wrap items-center justify-end gap-3">
        {state === 'copied' && (
          <span role="status" className="text-sm text-emerald-700 dark:text-emerald-300">
            已复制，粘贴到 ChatGPT 里评分
          </span>
        )}
        <button
          type="button"
          onClick={onSubmit}
          className="inline-flex items-center gap-1.5 rounded-lg bg-fd-primary px-4 py-2 text-sm font-medium text-fd-primary-foreground hover:opacity-90"
        >
          Submit for Validation
          <ArrowUpRight className="size-4" aria-hidden />
        </button>
      </div>
      {state === 'manual' && (
        <div className="flex flex-col gap-2" role="status">
          <span className="text-sm text-fd-muted-foreground">自动复制失败，请全选下面的内容，手动复制后粘贴到 ChatGPT：</span>
          <textarea
            ref={manualRef}
            readOnly
            aria-label="validator prompt"
            className="min-h-40 w-full rounded-xl border bg-fd-muted p-3 font-mono text-xs"
            value={manualText}
            onFocus={(e) => e.currentTarget.select()}
          />
        </div>
      )}
    </div>
  );
}
