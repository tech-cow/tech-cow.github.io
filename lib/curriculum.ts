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

function loadCurriculum(): Curriculum {
  const data = parse(fs.readFileSync(CURRICULUM_PATH, 'utf8')) as Curriculum;
  const problems: string[] = [];
  const stageIds = new Set(data.stages.map((s) => s.id));
  const lessonIds = new Set<string>();

  for (const lesson of data.lessons) {
    if (lessonIds.has(lesson.id)) problems.push(`duplicate lesson id "${lesson.id}"`);
    lessonIds.add(lesson.id);
    if (!stageIds.has(lesson.stage)) problems.push(`lesson "${lesson.id}" has unknown stage "${lesson.stage}"`);
    if (!lesson.video?.youtube_id) problems.push(`lesson "${lesson.id}" has no video.youtube_id`);
  }
  for (const [id, concept] of Object.entries(data.concepts)) {
    if (lessonIds.has(id)) problems.push(`concept "${id}" collides with a lesson id`);
    if (!stageIds.has(concept.stage)) problems.push(`concept "${id}" has unknown stage "${concept.stage}"`);
  }
  for (const stage of data.stages) {
    for (const id of stage.lessons ?? []) {
      const lesson = data.lessons.find((l) => l.id === id);
      if (!lesson) problems.push(`stage "${stage.id}" lists unknown lesson "${id}"`);
      else if (lesson.stage !== stage.id) problems.push(`stage "${stage.id}" lists lesson "${id}" of stage "${lesson.stage}"`);
    }
  }
  for (const lesson of data.lessons) {
    for (const m of lesson.mappings ?? []) {
      if (!lessonIds.has(m.target) && !(m.target in data.concepts))
        problems.push(`lesson "${lesson.id}" maps to unknown target "${m.target}"`);
    }
  }
  if (problems.length) throw new CurriculumError(CURRICULUM_PATH, problems);
  return data;
}

function loadLearningLog(curriculum: Curriculum): LearningLog {
  const log = JSON.parse(fs.readFileSync(LEARNING_LOG_PATH, 'utf8')) as LearningLog;
  const problems: string[] = [];
  const known = new Set(curriculum.lessons.map((l) => l.id));
  const seen = new Set<string>();
  if (!Array.isArray(log.entries)) problems.push('"entries" must be an array');
  for (const entry of log.entries ?? []) {
    if (!known.has(entry.lesson_id)) problems.push(`entry lesson_id "${entry.lesson_id}" is not in curriculum/lessons.yaml`);
    if (seen.has(entry.lesson_id)) problems.push(`duplicate entry for "${entry.lesson_id}"`);
    seen.add(entry.lesson_id);
    if (entry.status !== 'passed') problems.push(`entry "${entry.lesson_id}" has status "${entry.status}", expected "passed"`);
    if (!/^\d{4}-\d{2}-\d{2}$/.test(entry.passed_at ?? '')) problems.push(`entry "${entry.lesson_id}" has invalid passed_at`);
  }
  if (problems.length) throw new CurriculumError(LEARNING_LOG_PATH, problems);
  return log;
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
  kind: 'lesson' | 'concept';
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
      kind: 'lesson',
    };
  }
  const concept = getCurriculum().concepts[mapping.target]!;
  return {
    target: mapping.target,
    title: concept.title,
    stageTitle: getStage(concept.stage)!.title,
    href: `${stageUrl(concept.stage)}#${concept.anchor}`,
    why: mapping.why,
    kind: 'concept',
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
