import 'server-only';
import fs from 'node:fs';
import path from 'node:path';
import { parse } from 'yaml';
import {
  STAGE_NAMES_ZH,
  validateCurriculum,
  validateLearningLog,
  type Curriculum,
  type LearningLog,
  type LearningLogEntry,
  type Lesson,
  type Mapping,
  type Stage,
} from './curriculum-schema';

export * from './curriculum-schema';

// Build-time access to curriculum/lessons.yaml and data/learning-log.json.
// Both files are read with fs during static generation; nothing here runs in the browser.

const root = process.cwd();
export const CURRICULUM_PATH = path.join(root, 'curriculum', 'lessons.yaml');
export const LEARNING_LOG_PATH = path.join(root, 'data', 'learning-log.json');

class CurriculumError extends Error {
  constructor(file: string, problems: string[]) {
    super(`${path.relative(root, file)} is invalid:\n  - ${problems.join('\n  - ')}`);
    this.name = 'CurriculumError';
  }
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
