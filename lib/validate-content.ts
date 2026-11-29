import 'server-only';
import { getCurriculum, getStages } from './curriculum';
import { ARTICLE, validateArticlePage } from './article';
import { QUESTION_PATH, trimSlash, validateAppendixPage, validateQuestionPathPage } from './question-path';
import { source } from './source';

let validated = false;

// Fails the build when content/docs drifts from curriculum/lessons.yaml:
// every lesson and stage needs its page, and every concept anchor must exist on its milestone page.
export function validateContent(): void {
  if (validated) return;
  const { lessons, concepts } = getCurriculum();
  const problems: string[] = [];

  for (const stage of getStages()) {
    if (!source.getPage([stage.id])) problems.push(`missing milestone page content/docs/${stage.id}/index.mdx`);
  }
  for (const lesson of lessons) {
    const page = source.getPage([lesson.stage, lesson.id]);
    if (!page) problems.push(`missing lesson page content/docs/${lesson.stage}/${lesson.id}.mdx`);
    else if (page.data.lesson_id !== lesson.id)
      problems.push(`content/docs/${lesson.stage}/${lesson.id}.mdx must set lesson_id: ${lesson.id}`);
  }
  const byId = new Map(lessons.map((l) => [l.id, l]));
  for (const page of source.getPages()) {
    const id = page.data.lesson_id;
    if (!id) continue;
    const lesson = byId.get(id);
    if (!lesson) problems.push(`${page.path} has lesson_id "${id}" that is not in curriculum/lessons.yaml`);
    else if (page.path !== `${lesson.stage}/${lesson.id}.mdx`)
      problems.push(`${page.path} claims lesson_id "${id}", which belongs to ${lesson.stage}/${lesson.id}.mdx`);
    if (!page.data.status) problems.push(`${page.path} must set status (planned, draft, needs-author or published)`);
  }
  // Question-path and article pages, and their appendix pages.
  const lessonIds = new Set(lessons.map((l) => l.id));
  for (const page of source.getPages()) {
    const { data } = page;
    const appendix = data.appendix
      ? source.getPages().find((p) => trimSlash(p.url) === trimSlash(data.appendix!))
      : undefined;
    if (data.page_format === ARTICLE)
      problems.push(...validateArticlePage({ path: page.path, lessonId: data.lesson_id, appendix: data.appendix }, appendix?.data));
    if (data.page_format === QUESTION_PATH) {
      problems.push(
        ...validateQuestionPathPage(
          { path: page.path, lessonId: data.lesson_id, questions: data.questions, appendix: data.appendix, toc: data.toc },
          appendix?.data,
        ),
      );
    }
    if (data.appendix_of !== undefined)
      problems.push(...validateAppendixPage({ path: page.path, appendix_of: data.appendix_of, lessonId: data.lesson_id }, lessonIds));
  }
  for (const [id, concept] of Object.entries(concepts)) {
    const page = source.getPage([concept.stage]);
    const toc = page?.data.toc ?? [];
    if (!toc.some((item) => item.url === `#${concept.anchor}`))
      problems.push(`concept "${id}" needs a heading with id "${concept.anchor}" on content/docs/${concept.stage}/index.mdx`);
  }
  if (problems.length) throw new Error(`content/docs does not match the curriculum:\n  - ${problems.join('\n  - ')}`);
  validated = true;
}
