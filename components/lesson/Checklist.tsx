'use client';
import { useEffect, useId, useState } from 'react';

export interface ChecklistProps {
  /** stable localStorage key suffix, e.g. "linear-algebra:graduation" */
  id: string;
  items: string[];
  title?: string;
  /** small label next to the title, e.g. "草稿题" */
  label?: string;
}

// Ticks are stored by item text, so rewording or reordering questions never moves a tick to another item.
const storageKey = (id: string) => `learning-studio:checklist:v2:${id}`;

function readTicks(id: string): Record<string, boolean> {
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey(id)) ?? '{}');
    return saved && typeof saved === 'object' && !Array.isArray(saved) ? saved : {};
  } catch {
    return {};
  }
}

// Visitor-only state: ticks live in this browser's localStorage and never reach the site.
export function Checklist({ id, items, title, label }: ChecklistProps) {
  const [checked, setChecked] = useState<boolean[]>(() => items.map(() => false));
  const uid = useId();

  const itemsKey = items.join('\n');
  useEffect(() => {
    const saved = readTicks(id);
    setChecked(items.map((item) => Object.hasOwn(saved, item) && saved[item] === true));
    // itemsKey stands in for items, whose array identity changes on every render
  }, [id, itemsKey]);

  const toggle = (i: number) => {
    setChecked((prev) => {
      const next = prev.map((v, j) => (j === i ? !v : v));
      try {
        // Merge with what is stored now so another open tab's ticks are kept.
        localStorage.setItem(storageKey(id), JSON.stringify({ ...readTicks(id), [items[i]]: next[i] }));
      } catch {
        // storage may be unavailable (private mode); keep in memory only
      }
      return next;
    });
  };

  const done = checked.filter(Boolean).length;
  return (
    <div className="not-prose my-4 rounded-xl border bg-fd-card p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-sm font-medium">
          {title && <span>{title}</span>}
          {label && (
            <span className="rounded-full border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-xs text-amber-700 dark:text-amber-300">
              {label}
            </span>
          )}
        </div>
        <span className="text-xs text-fd-muted-foreground">
          {done} / {items.length} · 只存在你的浏览器里
        </span>
      </div>
      <ul className="flex flex-col gap-2">
        {items.map((item, i) => (
          <li key={i}>
            <label htmlFor={`${uid}-${i}`} className="flex cursor-pointer items-start gap-2.5 text-sm">
              <input
                id={`${uid}-${i}`}
                type="checkbox"
                className="mt-0.5 size-4 shrink-0 accent-fd-primary"
                checked={checked[i] ?? false}
                onChange={() => toggle(i)}
              />
              <span className={checked[i] ? 'text-fd-muted-foreground line-through' : undefined}>{item}</span>
            </label>
          </li>
        ))}
      </ul>
    </div>
  );
}
