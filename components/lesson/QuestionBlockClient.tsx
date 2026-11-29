'use client';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { clockTime, isoWithOffset, recordKey } from '@/lib/learning-store';
import { fillTemplate } from '@/lib/prompt-template';
import type { QuestionLevel } from '@/lib/question-path';
import { copiedStatus, openChatgpt, readChatgptUrl, readJSON, removeKey, useStoreVersion, writeJSON } from './browser-store';
import { ManualCopy, useCopy } from './clipboard';
import { secondaryButton } from './question-path-ui';

export interface QuestionBlockClientProps {
  lessonId: string;
  id: string;
  level: QuestionLevel;
  minutes: number;
  /** retell prompt with only {{retell}} left */
  retellPrompt: string;
  children?: ReactNode;
}

function StuckToggle({ storageKey }: { storageKey: string }) {
  const version = useStoreVersion();
  const [at, setAt] = useState<string>();
  useEffect(() => {
    const saved = readJSON(storageKey) as { at?: unknown } | undefined;
    setAt(typeof saved?.at === 'string' ? saved.at : undefined);
  }, [storageKey, version]);

  // One button whose text changes, so keyboard focus stays on it after marking or undoing.
  return (
    <button
      type="button"
      className={`${secondaryButton} shrink-0`}
      onClick={() => (at ? removeKey(storageKey) : writeJSON(storageKey, { at: isoWithOffset(new Date()) }))}
    >
      {at ? (
        <span>
          已标记 {clockTime(at)} · <span className="underline underline-offset-4">撤销</span>
        </span>
      ) : (
        '我卡在这里'
      )}
    </button>
  );
}

export function QuestionBlockClient({ lessonId, id, level, minutes, retellPrompt, children }: QuestionBlockClientProps) {
  const [retelling, setRetelling] = useState(false);
  const [collapsed, setCollapsed] = useState(false);
  const [retell, setRetell] = useState('');
  const [status, setStatus] = useState('');
  const { state, manualText, copy, reset } = useCopy();
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const bodyRef = useRef<HTMLDivElement>(null);
  const toggled = useRef(false);

  // Collapsing moves focus to the retell box; expanding moves it back to the text.
  useEffect(() => {
    if (!toggled.current) return;
    if (collapsed) textareaRef.current?.focus();
    else bodyRef.current?.focus();
  }, [collapsed]);

  const setBody = (collapse: boolean) => {
    toggled.current = true;
    setCollapsed(collapse);
  };

  const startRetell = () => {
    setRetelling(true);
    setBody(true);
  };

  const copyRetell = () => {
    const text = retell.trim();
    if (!text) return;
    setStatus(copiedStatus(readChatgptUrl().custom));
    copy(fillTemplate(retellPrompt, { retell: text }));
    // Only the latest attempt is kept.
    writeJSON(recordKey('retell', lessonId, id), { text, at: isoWithOffset(new Date()) });
  };

  return (
    <section data-question-id={id} aria-labelledby={id} className="my-4">
      <div className="not-prose flex flex-wrap items-center justify-between gap-2">
        <span className="flex items-center gap-2 text-xs text-fd-muted-foreground">
          <span
            className={
              level === 'core'
                ? 'rounded-full border border-fd-primary/40 bg-fd-primary/10 px-2 py-0.5 font-medium text-fd-primary'
                : 'rounded-full border px-2 py-0.5 font-medium'
            }
          >
            {level === 'core' ? '核心' : '选读'}
          </span>
          <span>约 {minutes} 分钟</span>
        </span>
        <StuckToggle storageKey={recordKey('stuck', lessonId, id)} />
      </div>

      {collapsed && (
        <p className="not-prose my-3 text-sm text-fd-muted-foreground">
          （正文已折叠 ·{' '}
          <button
            type="button"
            className="min-h-11 underline underline-offset-4 hover:text-fd-foreground"
            onClick={() => setBody(false)}
          >
            展开正文
          </button>
          ）
        </p>
      )}
      <div ref={bodyRef} data-question-body="" hidden={collapsed} tabIndex={-1} className="outline-none">
        {children}
      </div>

      {retelling && (
        <div className="not-prose my-3 flex flex-col gap-2">
          <textarea
            ref={textareaRef}
            aria-label="复述"
            className="min-h-28 w-full rounded-xl border bg-fd-background p-3 text-sm outline-none focus-visible:ring-2 focus-visible:ring-fd-ring"
            placeholder="用自己的话说一遍，三句话就够；可以打字，也可以粘贴刚才口述的话"
            value={retell}
            onChange={(e) => {
              setRetell(e.target.value);
              reset();
            }}
          />
          <div className="flex flex-wrap items-center gap-2">
            <button type="button" className={secondaryButton} disabled={!retell.trim()} onClick={copyRetell}>
              复制复述
            </button>
            <button type="button" className={secondaryButton} onClick={openChatgpt}>
              打开 ChatGPT
            </button>
            {state === 'copied' && (
              <span role="status" className="text-sm text-emerald-700 dark:text-emerald-300">
                {status}
              </span>
            )}
          </div>
          {state === 'manual' && (
            <ManualCopy text={manualText} hint="自动复制失败，请全选下面的内容，手动复制后粘贴到你的学习对话：" label="复述提示词" />
          )}
        </div>
      )}

      {!collapsed && (
        <div className="not-prose my-3">
          <button type="button" className={secondaryButton} onClick={startRetell}>
            合上正文，复述一遍
          </button>
        </div>
      )}
    </section>
  );
}
