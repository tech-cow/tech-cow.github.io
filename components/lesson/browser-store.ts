'use client';
import { useEffect, useState } from 'react';
import { CHATGPT_URL_KEY, DEFAULT_CHATGPT_URL, normalizeChatgptUrl } from '@/lib/learning-store';

// Reader-side storage for question-path pages. localStorage when it works; otherwise (private mode,
// quota) the values live in this tab's memory and everything keeps working with no error shown.
// Values are JSON. Call these only after mount or in event handlers, never during render.

const memory = new Map<string, string | null>(); // null: removed in this tab
const CHANGE_EVENT = 'learning-studio:store-change';

function notify() {
  window.dispatchEvent(new Event(CHANGE_EVENT));
}

function rawGet(key: string): string | null {
  if (memory.has(key)) return memory.get(key)!;
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

export function readJSON(key: string): unknown {
  const raw = rawGet(key);
  if (raw === null) return undefined;
  try {
    return JSON.parse(raw);
  } catch {
    return undefined;
  }
}

export function writeJSON(key: string, value: unknown): void {
  const raw = JSON.stringify(value);
  memory.set(key, raw);
  try {
    localStorage.setItem(key, raw);
  } catch {
    // memory only
  }
  notify();
}

export function removeKey(key: string): void {
  memory.set(key, null);
  try {
    localStorage.removeItem(key);
  } catch {
    // memory only
  }
  notify();
}

/** Every stored key that starts with `prefix`. */
export function keysWithPrefix(prefix: string): string[] {
  const keys = new Set<string>();
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i);
      if (key?.startsWith(prefix)) keys.add(key);
    }
  } catch {
    // memory only
  }
  for (const [key, raw] of memory) {
    if (!key.startsWith(prefix)) continue;
    if (raw === null) keys.delete(key);
    else keys.add(key);
  }
  return [...keys];
}

/**
 * A counter that changes whenever stored values change (in this tab or another one).
 * It starts at 0 on the server and on the first client render, so read storage in an effect keyed on it.
 */
export function useStoreVersion(): number {
  const [version, setVersion] = useState(0);
  useEffect(() => {
    const bump = () => setVersion((v) => v + 1);
    bump();
    window.addEventListener(CHANGE_EVENT, bump);
    window.addEventListener('storage', bump);
    return () => {
      window.removeEventListener(CHANGE_EVENT, bump);
      window.removeEventListener('storage', bump);
    };
  }, []);
  return version;
}

/** The reader's ChatGPT address; `custom` is false while the default is in use. */
export function readChatgptUrl(): { url: string; custom: boolean } {
  const url = normalizeChatgptUrl(readJSON(CHATGPT_URL_KEY));
  return { url, custom: url !== DEFAULT_CHATGPT_URL };
}

/** Opens the reader's ChatGPT address. Call synchronously inside the click so the popup is not blocked. */
export function openChatgpt(): void {
  window.open(readChatgptUrl().url, '_blank', 'noopener,noreferrer');
}

export function copiedStatus(custom: boolean): string {
  return custom
    ? '已复制，粘贴到打开的对话里'
    : '已复制。粘贴到你的学习对话里（可以在追问面板的设置里填你的 ChatGPT Project 地址）';
}
