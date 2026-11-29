// Question-path lesson pages (frontmatter `page_format: question-path`): the question list and its build checks.
// Pure functions with no imports, so they can be unit tested with node --test.

export const QUESTION_PATH = 'question-path';
export const FIXED_SECTIONS = ['hands-on', 'validation', 'where-next'] as const;
export const QUESTION_ID = /^q-[a-z0-9-]+$/;

export type QuestionLevel = 'core' | 'optional';

export interface QuestionMeta {
  id: string;
  part: string;
  level: QuestionLevel;
  minutes: number;
}

export interface TocEntry {
  url: string;
  depth: number;
}

export interface NumberedQuestion extends QuestionMeta {
  /** 1, 2, 3 across the page for core questions; undefined for optional ones */
  number?: number;
}

export interface QuestionGroup {
  part: string;
  questions: NumberedQuestion[];
  /** next core number after this group, shown as a stop point; undefined after the last core question */
  resumeAt?: number;
}

/** Consecutive questions with the same part form one group; core questions are numbered across groups. */
export function groupQuestions(questions: readonly QuestionMeta[]): QuestionGroup[] {
  const groups: QuestionGroup[] = [];
  let core = 0;
  for (const q of questions) {
    const numbered = { ...q, number: q.level === 'core' ? ++core : undefined };
    const last = groups.at(-1);
    if (last && last.part === q.part) last.questions.push(numbered);
    else groups.push({ part: q.part, questions: [numbered] });
  }
  const totalCore = core;
  let seen = 0;
  for (const [i, group] of groups.entries()) {
    seen += group.questions.filter((q) => q.level === 'core').length;
    if (i < groups.length - 1 && seen < totalCore) group.resumeAt = seen + 1;
  }
  return groups;
}

export function validateQuestions(questions: unknown): string[] {
  if (!Array.isArray(questions) || questions.length === 0) return ['questions must be a non-empty list'];
  const problems: string[] = [];
  const seen = new Set<string>();
  for (const [i, q] of questions.entries()) {
    const where = `questions[${i}]`;
    if (typeof q !== 'object' || q === null) {
      problems.push(`${where} must be an object`);
      continue;
    }
    const { id, part, level, minutes } = q as Record<string, unknown>;
    if (typeof id !== 'string' || !QUESTION_ID.test(id)) problems.push(`${where}.id must match ${QUESTION_ID}, got ${JSON.stringify(id)}`);
    else if (seen.has(id)) problems.push(`duplicate question id "${id}"`);
    else seen.add(id);
    if (typeof part !== 'string' || !part.trim()) problems.push(`${where}.part must be a non-empty string`);
    if (level !== 'core' && level !== 'optional') problems.push(`${where}.level must be core or optional`);
    if (!Number.isInteger(minutes) || (minutes as number) <= 0) problems.push(`${where}.minutes must be a positive integer`);
  }
  return problems;
}

export const trimSlash = (url: string) => url.replace(/\/+$/, '');

export interface QuestionPathPageInput {
  path: string;
  lessonId?: string;
  questions?: unknown;
  appendix?: string;
  toc: readonly TocEntry[];
}

/** `appendixPage` is the page found at the frontmatter `appendix` URL, if any. */
export function validateQuestionPathPage(page: QuestionPathPageInput, appendixPage?: { appendix_of?: string }): string[] {
  const problems = validateQuestions(page.questions).map((p) => `${page.path}: ${p}`);
  if (!page.lessonId) problems.push(`${page.path}: page_format ${QUESTION_PATH} needs lesson_id`);
  if (Array.isArray(page.questions)) {
    const expected = page.questions.map((q) => (q as { id?: unknown }).id);
    const headings = page.toc.filter((t) => t.depth === 2 && t.url.startsWith('#q-')).map((t) => t.url.slice(1));
    if (JSON.stringify(headings) !== JSON.stringify(expected))
      problems.push(`${page.path}: the "## ... [#q-...]" headings [${headings.join(', ')}] must equal the questions ids [${expected.join(', ')}], in order`);
  }
  for (const id of FIXED_SECTIONS)
    if (!page.toc.some((t) => t.depth === 2 && t.url === `#${id}`)) problems.push(`${page.path}: missing "## ... [#${id}]" heading`);
  if (!page.appendix) problems.push(`${page.path}: page_format ${QUESTION_PATH} needs appendix`);
  else if (!appendixPage) problems.push(`${page.path}: appendix ${page.appendix} is not a page`);
  else if (appendixPage.appendix_of !== page.lessonId)
    problems.push(`${page.path}: appendix ${page.appendix} must set appendix_of: ${page.lessonId}`);
  return problems;
}

export function validateAppendixPage(page: { path: string; appendix_of: string; lessonId?: string }, lessonIds: ReadonlySet<string>): string[] {
  const problems: string[] = [];
  if (!lessonIds.has(page.appendix_of)) problems.push(`${page.path}: appendix_of "${page.appendix_of}" is not a lesson in curriculum/lessons.yaml`);
  if (page.lessonId) problems.push(`${page.path}: an appendix page must not set lesson_id`);
  return problems;
}
