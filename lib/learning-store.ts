// Reader-side learning data on question-path pages: localStorage keys, the ChatGPT address and timestamps.
// Pure functions with no imports, so they can be unit tested with node --test.
// Nothing here leaves the browser; the reader copies text out through their own clipboard.

export const STORE_PREFIX = 'learning-studio';
export const CHATGPT_URL_KEY = `${STORE_PREFIX}:chatgpt-url`;
export const DEFAULT_CHATGPT_URL = 'https://chatgpt.com/';

export type RecordKind = 'stuck' | 'retell';

/** learning-studio:stuck:<lessonId>:<qid> holds {at}; learning-studio:retell:<lessonId>:<qid> holds {text, at}. */
export function recordKey(kind: RecordKind, lessonId: string, questionId: string): string {
  return `${recordPrefix(kind, lessonId)}${questionId}`;
}

export function recordPrefix(kind: RecordKind, lessonId: string): string {
  return `${STORE_PREFIX}:${kind}:${lessonId}:`;
}

/** Only https://chatgpt.com/ addresses are opened; anything else falls back to the default. */
export function normalizeChatgptUrl(value: unknown): string {
  if (typeof value !== 'string') return DEFAULT_CHATGPT_URL;
  const url = value.trim();
  if (!url.startsWith(DEFAULT_CHATGPT_URL) || /\s/.test(url)) return DEFAULT_CHATGPT_URL;
  try {
    return new URL(url).origin === 'https://chatgpt.com' ? url : DEFAULT_CHATGPT_URL;
  } catch {
    return DEFAULT_CHATGPT_URL;
  }
}

/** ISO 8601 with the local offset, e.g. 2026-12-01T10:05:00-08:00. */
export function isoWithOffset(date: Date, offsetMinutes = -date.getTimezoneOffset()): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  const local = new Date(date.getTime() + offsetMinutes * 60_000);
  const sign = offsetMinutes < 0 ? '-' : '+';
  const abs = Math.abs(offsetMinutes);
  return (
    `${local.getUTCFullYear()}-${pad(local.getUTCMonth() + 1)}-${pad(local.getUTCDate())}` +
    `T${pad(local.getUTCHours())}:${pad(local.getUTCMinutes())}:${pad(local.getUTCSeconds())}` +
    `${sign}${pad(Math.floor(abs / 60))}:${pad(abs % 60)}`
  );
}

/** The HH:MM part of a stored isoWithOffset timestamp, in the time zone it was recorded in. */
export function clockTime(iso: string): string {
  return /T(\d{2}:\d{2})/.exec(iso)?.[1] ?? '';
}
