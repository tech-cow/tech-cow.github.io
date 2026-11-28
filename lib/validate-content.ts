import 'server-only';
import { getCurriculum, getStages } from './curriculum';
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
  const lessonIds = new Set(lessons.map((l) => l.id));
  for (const page of source.getPages()) {
    const id = page.data.lesson_id;
    if (id && !lessonIds.has(id)) problems.push(`${page.path} has lesson_id "${id}" that is not in curriculum/lessons.yaml`);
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
