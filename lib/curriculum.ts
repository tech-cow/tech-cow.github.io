import 'server-only';
import fs from 'node:fs';
import path from 'node:path';
import { parse } from 'yaml';

// Build-time access to curriculum/lessons.yaml and data/learning-log.json.
// Both files are read with fs during static generation; nothing here runs in the browser.

export type Layer = 'L1' | 'L2' | 'L3';

export interface Stage {
  id: string;
  order: number;
  title: string;
  title_zh: string;
  hours: number;
  layers?: Layer[];
  lessons?: string[];
}

export interface Video {
  youtube_id: string;
  title: string;
  author: string;
  start: number;
}

export interface Mapping {
  target: string;
  why: string;
}

export interface Lesson {
  id: string;
  stage: string;
  order: number;
  title: string;
  title_zh: string;
  goal: string;
  depth: Layer;
  duration_min: number;
  video: Video;
  mappings: Mapping[];
}

export interface Concept {
  title: string;
  stage: string;
  anchor: string;
}

export interface Curriculum {
  version: number;
  stages: Stage[];
  concepts: Record<string, Concept>;
  lessons: Lesson[];
}

export interface LearningLogEntry {
  lesson_id: string;
  status: 'passed';
  passed_at: string;
}

export interface LearningLog {
  version: number;
  entries: LearningLogEntry[];
}

const root = process.cwd();
export const CURRICULUM_PATH = path.join(root, 'curriculum', 'lessons.yaml');
export const LEARNING_LOG_PATH = path.join(root, 'data', 'learning-log.json');

export const STAGE_NAMES_ZH = ['阶段零', '阶段一', '阶段二', '阶段三', '阶段四', '阶段五', '阶段六'];

class CurriculumError extends Error {
  constructor(file: string, problems: string[]) {
    super(`${path.relative(root, file)} is invalid:\n  - ${problems.join('\n  - ')}`);
    this.name = 'CurriculumError';
  }
}

const ID_RE = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;
const YOUTUBE_ID_RE = /^[A-Za-z0-9_-]{11}$/;
const LAYERS = new Set(['L1', 'L2', 'L3']);

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);
const isText = (v: unknown) => typeof v === 'string' && v.trim().length > 0;
const isCount = (v: unknown, min = 0) => Number.isInteger(v) && (v as number) >= min;

/** A real calendar date in YYYY-MM-DD form (rejects 2026-02-30). */
export function isIsoDate(v: unknown): boolean {
  if (typeof v !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(v)) return false;
  const d = new Date(`${v}T00:00:00Z`);
  return !Number.isNaN(d.getTime()) && d.toISOString().slice(0, 10) === v;
}

export function validateCurriculum(data: unknown): string[] {
  if (!isObject(data)) return ['top level must be a mapping'];
  const problems: string[] = [];
  if (data.version !== 1) problems.push('version must be 1');
  if (!Array.isArray(data.stages) || !Array.isArray(data.lessons) || !isObject(data.concepts)) {
    return [...problems, 'stages and lessons must be lists and concepts a mapping'];
  }
  const stages = data.stages as Stage[];
  const lessons = data.lessons as Lesson[];
  const concepts = data.concepts as Record<string, Concept>;
  const stageIds = new Set<string>();
  const stageOrders = new Set<number>();
  for (const stage of stages) {
    if (!isObject(stage) || !ID_RE.test(String(stage.id))) {
      problems.push(`stage id "${isObject(stage) ? stage.id : stage}" must be lowercase-hyphenated`);
      continue;
    }
    if (stageIds.has(stage.id)) problems.push(`duplicate stage id "${stage.id}"`);
    stageIds.add(stage.id);
    if (!isCount(stage.order) || stage.order >= STAGE_NAMES_ZH.length || stageOrders.has(stage.order))
      problems.push(`stage "${stage.id}" needs a unique order from 0 to ${STAGE_NAMES_ZH.length - 1}`);
    stageOrders.add(stage.order);
    if (!isText(stage.title) || !isText(stage.title_zh)) problems.push(`stage "${stage.id}" needs title and title_zh`);
    if (!isCount(stage.hours, 1)) problems.push(`stage "${stage.id}" needs positive integer hours`);
    if (stage.layers !== undefined && (!Array.isArray(stage.layers) || !stage.layers.every((l) => LAYERS.has(l))))
      problems.push(`stage "${stage.id}" layers must be a list of L1, L2, L3`);
  }

  const lessonIds = new Set<string>();
  for (const lesson of lessons) {
    if (!isObject(lesson) || !ID_RE.test(String(lesson.id))) {
      problems.push(`lesson id "${isObject(lesson) ? lesson.id : lesson}" must be lowercase-hyphenated`);
      continue;
    }
    const where = `lesson "${lesson.id}"`;
    if (lessonIds.has(lesson.id)) problems.push(`duplicate lesson id "${lesson.id}"`);
    lessonIds.add(lesson.id);
    if (!stageIds.has(lesson.stage)) problems.push(`${where} has unknown stage "${lesson.stage}"`);
    if (!isCount(lesson.order, 1)) problems.push(`${where} needs a positive integer order`);
    for (const key of ['title', 'title_zh', 'goal'] as const)
      if (!isText(lesson[key])) problems.push(`${where} needs ${key}`);
    if (!LAYERS.has(lesson.depth)) problems.push(`${where} depth must be L1, L2 or L3`);
    if (!isCount(lesson.duration_min, 1)) problems.push(`${where} needs positive integer duration_min`);
    const v = lesson.video;
    if (!isObject(v) || !YOUTUBE_ID_RE.test(String(v.youtube_id)) || !isCount(v.start) || !isText(v.title) || !isText(v.author))
      problems.push(`${where} needs video.youtube_id (11 chars), video.start (seconds), video.title and video.author`);
    if (!Array.isArray(lesson.mappings)) problems.push(`${where} mappings must be a list`);
  }
  for (const [id, concept] of Object.entries(concepts)) {
    if (lessonIds.has(id)) problems.push(`concept "${id}" collides with a lesson id`);
    if (!isObject(concept) || !stageIds.has(concept.stage)) problems.push(`concept "${id}" has unknown stage`);
    else if (!ID_RE.test(String(concept.anchor)) || !isText(concept.title)) problems.push(`concept "${id}" needs title and anchor`);
  }
  for (const stage of stages) {
    if (!isObject(stage)) continue;
    const listed = stage.lessons ?? [];
    for (const id of listed) {
      const lesson = lessons.find((l) => l.id === id);
      if (!lesson) problems.push(`stage "${stage.id}" lists unknown lesson "${id}"`);
      else if (lesson.stage !== stage.id) problems.push(`stage "${stage.id}" lists lesson "${id}" of stage "${lesson.stage}"`);
    }
    for (const lesson of lessons)
      if (lesson.stage === stage.id && !listed.includes(lesson.id))
        problems.push(`lesson "${lesson.id}" is not listed in stage "${stage.id}" lessons`);
    const orders = lessons.filter((l) => l.stage === stage.id).map((l) => l.order);
    if (new Set(orders).size !== orders.length) problems.push(`stage "${stage.id}" has duplicate lesson orders`);
  }
  for (const lesson of lessons) {
    if (!Array.isArray(lesson.mappings)) continue;
    for (const m of lesson.mappings) {
      if (!isObject(m) || !isText(m.why)) problems.push(`lesson "${lesson.id}" has a mapping without why`);
      else if (!lessonIds.has(m.target) && !Object.hasOwn(concepts, m.target))
        problems.push(`lesson "${lesson.id}" maps to unknown target "${m.target}"`);
    }
  }
  return problems;
}

const ENTRY_KEYS = new Set(['lesson_id', 'status', 'passed_at']);

// Only lesson, status and date are public: any other field (a score, an answer) fails the build.
export function validateLearningLog(log: unknown, lessonIds: Set<string>): string[] {
  if (!isObject(log)) return ['top level must be an object'];
  const problems: string[] = [];
  if (log.version !== 1) problems.push('"version" must be 1');
  const extraTop = Object.keys(log).filter((k) => k !== 'version' && k !== 'entries');
  if (extraTop.length) problems.push(`unexpected top-level fields: ${extraTop.join(', ')}`);
  if (!Array.isArray(log.entries)) return [...problems, '"entries" must be an array'];
  const seen = new Set<string>();
  for (const entry of log.entries) {
    if (!isObject(entry)) {
      problems.push('every entry must be an object');
      continue;
    }
    const id = String(entry.lesson_id);
    const extra = Object.keys(entry).filter((k) => !ENTRY_KEYS.has(k));
    if (extra.length) problems.push(`entry "${id}" has fields that must not be published: ${extra.join(', ')}`);
    if (!lessonIds.has(id)) problems.push(`entry lesson_id "${id}" is not in curriculum/lessons.yaml`);
    if (seen.has(id)) problems.push(`duplicate entry for "${id}"`);
    seen.add(id);
    if (entry.status !== 'passed') problems.push(`entry "${id}" has status "${entry.status}", expected "passed"`);
    if (!isIsoDate(entry.passed_at)) problems.push(`entry "${id}" has invalid passed_at (expected a real YYYY-MM-DD date)`);
  }
  return problems;
}

function loadCurriculum(): Curriculum {
  const data = parse(fs.readFileSync(CURRICULUM_PATH, 'utf8')) as unknown;
  const problems = validateCurriculum(data);
  if (problems.length) throw new CurriculumError(CURRICULUM_PATH, problems);
  return data as Curriculum;
}

function loadLearningLog(curriculum: Curriculum): LearningLog {
  const log = JSON.parse(fs.readFileSync(LEARNING_LOG_PATH, 'utf8')) as unknown;
  const problems = validateLearningLog(log, new Set(curriculum.lessons.map((l) => l.id)));
  if (problems.length) throw new CurriculumError(LEARNING_LOG_PATH, problems);
  return log as LearningLog;
}

let cache: { curriculum: Curriculum; log: LearningLog } | undefined;

function load() {
  if (!cache) {
    const curriculum = loadCurriculum();
    cache = { curriculum, log: loadLearningLog(curriculum) };
  }
  return cache;
}

export function getCurriculum(): Curriculum {
  return load().curriculum;
}

export function getStages(): Stage[] {
  return [...getCurriculum().stages].sort((a, b) => a.order - b.order);
}

export function getStage(id: string): Stage | undefined {
  return getCurriculum().stages.find((s) => s.id === id);
}

export function getLesson(id: string): Lesson | undefined {
  return getCurriculum().lessons.find((l) => l.id === id);
}

export function getStageLessons(stageId: string): Lesson[] {
  return getCurriculum()
    .lessons.filter((l) => l.stage === stageId)
    .sort((a, b) => a.order - b.order);
}

export function stageUrl(stageId: string): string {
  return `/docs/${stageId}/`;
}

export function lessonUrl(lesson: Pick<Lesson, 'id' | 'stage'>): string {
  return `/docs/${lesson.stage}/${lesson.id}/`;
}

export function stageLabel(stage: Stage): string {
  return STAGE_NAMES_ZH[stage.order] ?? `阶段 ${stage.order}`;
}

export interface ResolvedMapping {
  target: string;
  title: string;
  stageTitle: string;
  href: string;
  why: string;
}

// A mapping target that is a v1 lesson id links to the lesson page;
// otherwise it is a concept and links to its milestone page anchor.
export function resolveMapping(mapping: Mapping): ResolvedMapping {
  const lesson = getLesson(mapping.target);
  if (lesson) {
    return {
      target: mapping.target,
      title: lesson.title,
      stageTitle: getStage(lesson.stage)!.title,
      href: lessonUrl(lesson),
      why: mapping.why,
    };
  }
  const concepts = getCurriculum().concepts;
  if (!Object.hasOwn(concepts, mapping.target)) throw new Error(`unknown mapping target "${mapping.target}"`);
  const concept = concepts[mapping.target];
  return {
    target: mapping.target,
    title: concept.title,
    stageTitle: getStage(concept.stage)!.title,
    href: `${stageUrl(concept.stage)}#${concept.anchor}`,
    why: mapping.why,
  };
}

export function getLearningLog(): LearningLog {
  return load().log;
}

export function getPassedEntry(lessonId: string): LearningLogEntry | undefined {
  return getLearningLog().entries.find((e) => e.lesson_id === lessonId && e.status === 'passed');
}

export function getProgress(): { passed: number; total: number } {
  const total = getCurriculum().lessons.length;
  const passed = getLearningLog().entries.filter((e) => e.status === 'passed').length;
  return { passed, total };
}
