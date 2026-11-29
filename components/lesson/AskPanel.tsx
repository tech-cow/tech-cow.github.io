'use client';
import { useEffect, useId, useRef, useState, type MouseEvent } from 'react';
import { MessageCircleQuestion, X } from 'lucide-react';
import { CHATGPT_URL_KEY, DEFAULT_CHATGPT_URL, normalizeChatgptUrl } from '@/lib/learning-store';
import { fillTemplate } from '@/lib/prompt-template';
import { selectionToText } from '@/lib/selection-text';
import { copiedStatus, openChatgpt, readChatgptUrl, readJSON, removeKey, writeJSON } from './browser-store';
import { ManualCopy, useCopy } from './clipboard';
import { secondaryButton } from './question-path-ui';

export interface AskPanelProps {
  lessonTitle: string;
  /** curriculum/ask-prompt.md with {{question_title}}, {{question_id}}, {{context}} and {{question}} left */
  askPrompt: string;
  /** question id to its heading text */
  titles: Record<string, string>;
}

interface AskSource {
  text: string;
  title: string;
  /** empty outside a question block */
  id: string;
  selected: boolean;
}

const SCOPE = '[data-ask-scope]';
const ENTRY = '[data-ask-entry]';
const PREVIEW_CHARS = 300;
const CONTEXT_CHARS = 1500;
/** px below the viewport top (under the sticky header) that counts as the reading position */
const READING_LINE = 120;

const elementOf = (node: Node | null) =>
  node ? (node.nodeType === Node.ELEMENT_NODE ? (node as Element) : node.parentElement) : null;
const headingsIn = (scope: Element) => Array.from(scope.querySelectorAll('h2, h3'));
const cap = (text: string, max: number) => (text.length > max ? `${text.slice(0, max - 1)}…` : text);

function blockSource(block: Element, titles: Record<string, string>): AskSource {
  const id = block.getAttribute('data-question-id') ?? '';
  const body = block.querySelector('[data-question-body]') ?? block;
  return { id, title: titles[id] ?? id, text: cap(selectionToText(body), CONTEXT_CHARS), selected: false };
}

/** The question block for an element: the block around it, or the block right after its "## [#q-...]" heading. */
function questionAt(scope: Element, el: Element, titles: Record<string, string>) {
  const block = el.closest('[data-question-id]');
  if (block) return block;
  const heading = el.closest('h2');
  return heading && Object.hasOwn(titles, heading.id) ? scope.querySelector(`[data-question-id="${heading.id}"]`) : null;
}

/** The last h2 or h3 that starts before `node` or contains it. */
function headingBefore(scope: Element, node: Node): Element | undefined {
  let found: Element | undefined;
  for (const h of headingsIn(scope)) {
    if (h.contains(node) || h.compareDocumentPosition(node) & Node.DOCUMENT_POSITION_FOLLOWING) found = h;
    else break;
  }
  return found;
}

/** Text from a heading up to the next h2 or h3. */
function sectionText(scope: Element, heading: Element): string {
  const all = headingsIn(scope);
  const next = all[all.indexOf(heading) + 1];
  const range = document.createRange();
  range.setStartAfter(heading);
  if (next) range.setEndBefore(next);
  else range.setEnd(scope, scope.childNodes.length);
  return selectionToText(range.cloneContents());
}

/** The current selection as a range, if it lies inside the article and outside any text field. */
function articleSelection(scope: Element): Range | undefined {
  const sel = document.getSelection();
  if (!sel || sel.isCollapsed || sel.rangeCount === 0) return undefined;
  const anchor = elementOf(sel.anchorNode);
  const focus = elementOf(sel.focusNode);
  if (!anchor || !focus || !scope.contains(anchor) || !scope.contains(focus)) return undefined;
  const field = 'input, textarea, [contenteditable]';
  const active = document.activeElement;
  if (anchor.closest(field) || focus.closest(field) || (active && active.matches(field))) return undefined;
  if (!sel.toString().trim()) return undefined;
  return sel.getRangeAt(0).cloneRange();
}

function selectionSource(scope: Element, range: Range, titles: Record<string, string>, lessonTitle: string) {
  // A selection that starts or ends inside a formula takes the whole formula, so its TeX can be copied.
  const mathAt = (node: Node) => {
    const katex = elementOf(node)?.closest('.katex');
    return katex ? (katex.closest('.katex-display') ?? katex) : null;
  };
  const startMath = mathAt(range.startContainer);
  const endMath = mathAt(range.endContainer);
  if (startMath) range.setStartBefore(startMath);
  if (endMath) range.setEndAfter(endMath);
  const text = selectionToText(range.cloneContents());
  if (!text) return undefined;
  const start = elementOf(range.startContainer) ?? scope;
  const block = questionAt(scope, start, titles);
  if (block) return { ...blockSource(block, titles), text, selected: true };
  const heading = headingBefore(scope, start);
  return { id: '', title: heading ? selectionToText(heading) : lessonTitle, text, selected: true };
}

/** No selection: the question block at the reading position, else the section above it. */
function positionSource(scope: Element, titles: Record<string, string>, lessonTitle: string): AskSource {
  const blocks = Array.from(scope.querySelectorAll('[data-question-id]'));
  const spanning = blocks.find((b) => {
    const r = b.getBoundingClientRect();
    return r.top <= READING_LINE && r.bottom > READING_LINE;
  });
  if (spanning) return blockSource(spanning, titles);
  const above = headingsIn(scope)
    .filter((h) => h.getBoundingClientRect().top <= READING_LINE)
    .at(-1);
  if (above) {
    const block = questionAt(scope, above, titles);
    if (block) return blockSource(block, titles);
    return { id: '', title: selectionToText(above), text: cap(sectionText(scope, above), CONTEXT_CHARS), selected: false };
  }
  if (blocks[0]) return blockSource(blocks[0], titles);
  return { id: '', title: lessonTitle, text: '', selected: false };
}

function floatPosition(range: Range): { top: number; left: number } | undefined {
  const rects = range.getClientRects();
  const last = rects[rects.length - 1] ?? range.getBoundingClientRect();
  if (last.bottom < 0 || last.top > window.innerHeight) return undefined;
  const below = last.bottom + 8;
  const top = below + 44 > window.innerHeight - 8 ? last.top - 52 : below;
  const left = Math.min(Math.max(last.right - 32, 8), window.innerWidth - 88);
  return { top, left };
}

export function AskPanel({ lessonTitle, askPrompt, titles }: AskPanelProps) {
  const [open, setOpen] = useState(false);
  const [source, setSource] = useState<AskSource>();
  const [question, setQuestion] = useState('');
  const [status, setStatus] = useState('');
  const [floatAt, setFloatAt] = useState<{ top: number; left: number }>();
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [urlInput, setUrlInput] = useState('');
  const [urlMessage, setUrlMessage] = useState<{ ok: boolean; text: string }>();
  const { state, manualText, copy, reset } = useCopy();
  // The last non-empty article selection, kept so tapping the fixed entry (which clears it on touch) still uses it.
  const cached = useRef<Range | null>(null);
  const opener = useRef<HTMLElement | null>(null);
  const fixedRef = useRef<HTMLButtonElement>(null);
  const questionRef = useRef<HTMLTextAreaElement>(null);
  const urlRef = useRef<HTMLInputElement>(null);
  const uid = useId();

  useEffect(() => {
    const scope = document.querySelector(SCOPE);
    if (!scope) return;
    const onSelection = () => {
      const range = articleSelection(scope);
      if (range) cached.current = range;
      setFloatAt(range ? floatPosition(range) : undefined);
    };
    // Pressing anywhere except an ask entry starts a new selection or dismisses the old one.
    const onPointerDown = (e: PointerEvent) => {
      if (!(e.target instanceof Element && e.target.closest(ENTRY))) cached.current = null;
    };
    document.addEventListener('selectionchange', onSelection);
    window.addEventListener('scroll', onSelection, { passive: true });
    document.addEventListener('pointerdown', onPointerDown, true);
    return () => {
      document.removeEventListener('selectionchange', onSelection);
      window.removeEventListener('scroll', onSelection);
      document.removeEventListener('pointerdown', onPointerDown, true);
    };
  }, []);

  const close = () => {
    setOpen(false);
    setSettingsOpen(false);
    // The floating entry is gone once its selection was used; fall back to the fixed entry.
    const target = opener.current?.isConnected ? opener.current : fixedRef.current;
    requestAnimationFrame(() => target?.focus());
  };

  useEffect(() => {
    if (!open) return;
    questionRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') close();
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
    // close only reads refs and setters
  }, [open]);

  useEffect(() => {
    if (settingsOpen) urlRef.current?.focus();
  }, [settingsOpen]);

  const openPanel = (el: HTMLElement) => {
    const scope = document.querySelector(SCOPE);
    if (!scope) return;
    const range = cached.current;
    cached.current = null;
    opener.current = el;
    setSource((range && selectionSource(scope, range, titles, lessonTitle)) || positionSource(scope, titles, lessonTitle));
    setFloatAt(undefined);
    setQuestion('');
    reset();
    setOpen(true);
  };

  const onCopy = () => {
    if (!source) return;
    setStatus(copiedStatus(readChatgptUrl().custom));
    copy(
      fillTemplate(askPrompt, {
        question_title: source.title,
        question_id: source.id,
        context: source.text,
        question: question.trim(),
      }),
    );
  };

  const toggleSettings = () => {
    if (!settingsOpen) {
      const saved = readJSON(CHATGPT_URL_KEY);
      setUrlInput(typeof saved === 'string' && normalizeChatgptUrl(saved) === saved ? saved : '');
      setUrlMessage(undefined);
    }
    setSettingsOpen(!settingsOpen);
  };

  const saveUrl = () => {
    const value = urlInput.trim();
    if (!value) return resetUrl();
    if (normalizeChatgptUrl(value) !== value)
      return setUrlMessage({ ok: false, text: `只接受 ${DEFAULT_CHATGPT_URL} 开头的地址` });
    writeJSON(CHATGPT_URL_KEY, value);
    setUrlInput(value);
    setUrlMessage({ ok: true, text: '已保存；追问、复述和自测都会打开这个地址' });
  };

  const resetUrl = () => {
    removeKey(CHATGPT_URL_KEY);
    setUrlInput('');
    setUrlMessage({ ok: true, text: `已恢复默认地址 ${DEFAULT_CHATGPT_URL}` });
  };

  const entryProps = {
    'data-ask-entry': '',
    type: 'button' as const,
    'aria-haspopup': 'dialog' as const,
    // Keep the text selection when the entry is pressed with a mouse.
    onMouseDown: (e: MouseEvent) => e.preventDefault(),
    onClick: (e: MouseEvent<HTMLButtonElement>) => openPanel(e.currentTarget),
  };

  const preview = source && source.text.length > PREVIEW_CHARS ? `${source.text.slice(0, PREVIEW_CHARS)}…` : source?.text;

  return (
    <>
      {floatAt && !open && (
        <button
          {...entryProps}
          style={{ top: floatAt.top, left: floatAt.left }}
          className="fixed z-40 inline-flex min-h-11 items-center gap-1 rounded-lg border bg-fd-popover px-3 text-sm font-medium text-fd-popover-foreground shadow-md hover:bg-fd-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-fd-ring"
        >
          <MessageCircleQuestion className="size-4" aria-hidden />
          追问
        </button>
      )}
      <button
        {...entryProps}
        ref={fixedRef}
        aria-expanded={open}
        className="fixed right-4 bottom-[max(1rem,env(safe-area-inset-bottom))] z-40 inline-flex min-h-11 min-w-11 items-center gap-1.5 rounded-full border bg-fd-background px-4 text-sm font-medium text-fd-foreground shadow-lg hover:bg-fd-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-fd-ring"
      >
        <MessageCircleQuestion className="size-4" aria-hidden />
        追问
      </button>

      {open && source && (
        <div
          role="dialog"
          aria-labelledby={`${uid}-title`}
          className="fixed inset-x-2 bottom-[max(0.5rem,env(safe-area-inset-bottom))] z-50 flex max-h-[min(85vh,44rem)] flex-col gap-3 overflow-y-auto rounded-xl border bg-fd-popover p-4 text-fd-popover-foreground shadow-xl sm:inset-x-auto sm:right-4 sm:bottom-4 sm:w-[28rem]"
        >
          <div className="flex items-center justify-between gap-2">
            <h2 id={`${uid}-title`} className="text-sm font-semibold">
              追问
            </h2>
            <button
              type="button"
              aria-label="关闭追问面板"
              onClick={close}
              className="-my-2 -mr-2 inline-flex size-11 items-center justify-center rounded-lg text-fd-muted-foreground hover:bg-fd-accent hover:text-fd-foreground"
            >
              <X className="size-4" aria-hidden />
            </button>
          </div>

          <figure className="flex flex-col gap-1">
            <figcaption className="text-xs text-fd-muted-foreground">
              {source.selected ? '选中的文字' : '没有选中文字，使用当前内容'} · {source.title}
            </figcaption>
            <blockquote className="max-h-40 overflow-y-auto border-l-2 pl-3 text-sm whitespace-pre-wrap text-fd-muted-foreground">
              {preview || '（这里没有正文）'}
            </blockquote>
            {source.text.length > PREVIEW_CHARS && (
              <span className="text-xs text-fd-muted-foreground">只显示前 {PREVIEW_CHARS} 字，复制时包含全部 {source.text.length} 字</span>
            )}
          </figure>

          <label htmlFor={`${uid}-question`} className="text-sm font-medium">
            我的问题
          </label>
          <textarea
            id={`${uid}-question`}
            ref={questionRef}
            className="-mt-2 min-h-20 w-full rounded-xl border bg-fd-background p-3 text-sm outline-none focus-visible:ring-2 focus-visible:ring-fd-ring"
            value={question}
            onChange={(e) => {
              setQuestion(e.target.value);
              reset();
            }}
          />

          <div className="flex flex-wrap items-center gap-2">
            <button type="button" className={secondaryButton} onClick={onCopy}>
              复制
            </button>
            <button type="button" className={secondaryButton} onClick={openChatgpt}>
              打开 ChatGPT
            </button>
            <button
              type="button"
              aria-expanded={settingsOpen}
              onClick={toggleSettings}
              className="ml-auto inline-flex min-h-11 items-center px-2 text-sm text-fd-muted-foreground underline underline-offset-4 hover:text-fd-foreground"
            >
              设置
            </button>
          </div>
          {state === 'copied' && (
            <p role="status" className="text-sm text-emerald-700 dark:text-emerald-300">
              {status}
            </p>
          )}
          {state === 'manual' && (
            <ManualCopy text={manualText} hint="自动复制失败，请全选下面的内容，手动复制后粘贴到你的学习对话：" label="追问提示词" />
          )}

          {settingsOpen && (
            <div className="flex flex-col gap-2 border-t pt-3">
              <label htmlFor={`${uid}-url`} className="text-sm font-medium">
                ChatGPT 地址
              </label>
              <input
                id={`${uid}-url`}
                ref={urlRef}
                type="url"
                inputMode="url"
                autoComplete="off"
                placeholder={DEFAULT_CHATGPT_URL}
                aria-describedby={`${uid}-url-help`}
                aria-invalid={urlMessage?.ok === false}
                className="min-h-11 w-full rounded-lg border bg-fd-background px-3 text-sm outline-none focus-visible:ring-2 focus-visible:ring-fd-ring"
                value={urlInput}
                onChange={(e) => {
                  setUrlInput(e.target.value);
                  setUrlMessage(undefined);
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') saveUrl();
                }}
              />
              <p id={`${uid}-url-help`} className="text-xs text-fd-muted-foreground">
                可以填你的 ChatGPT Project 地址；只接受 {DEFAULT_CHATGPT_URL} 开头的地址，只保存在你的浏览器里。
              </p>
              <div className="flex flex-wrap items-center gap-2">
                <button type="button" className={secondaryButton} onClick={saveUrl}>
                  保存
                </button>
                <button type="button" className={secondaryButton} onClick={resetUrl}>
                  恢复默认
                </button>
              </div>
              {urlMessage && (
                <p
                  role={urlMessage.ok ? 'status' : 'alert'}
                  className={urlMessage.ok ? 'text-sm text-emerald-700 dark:text-emerald-300' : 'text-sm text-red-700 dark:text-red-300'}
                >
                  {urlMessage.text}
                </p>
              )}
            </div>
          )}
        </div>
      )}
    </>
  );
}
