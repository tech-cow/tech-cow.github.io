'use client';
import { useEffect, useState } from 'react';
import { buildLearningRecord, type RecordQuestion } from '@/lib/learning-record';
import { isoWithOffset, recordPrefix, type RecordKind } from '@/lib/learning-store';
import { keysWithPrefix, readJSON, useStoreVersion } from './browser-store';
import { ManualCopy, useCopy } from './clipboard';
import { secondaryButton } from './question-path-ui';

export interface LearningRecordClientProps {
  lessonId: string;
  lessonTitle: string;
  questions: RecordQuestion[];
}

function readRecords(kind: RecordKind, lessonId: string): Record<string, unknown> {
  const prefix = recordPrefix(kind, lessonId);
  return Object.fromEntries(keysWithPrefix(prefix).map((key) => [key.slice(prefix.length), readJSON(key)]));
}

export function LearningRecordClient({ lessonId, lessonTitle, questions }: LearningRecordClientProps) {
  const version = useStoreVersion();
  const [hasRecords, setHasRecords] = useState(false);
  const { state, manualText, copy, reset } = useCopy();

  const build = () =>
    buildLearningRecord({
      lessonTitle,
      questions,
      stuck: readRecords('stuck', lessonId),
      retell: readRecords('retell', lessonId),
      exportedAt: isoWithOffset(new Date()),
    });

  // Storage is read only after mount; the button starts disabled on the server and the first render.
  useEffect(() => {
    setHasRecords(build() !== null);
    reset();
    // build reads storage; version changes whenever a mark or retell is saved or removed
  }, [version, lessonId]);

  return (
    <div className="not-prose my-4 flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          className={secondaryButton}
          disabled={!hasRecords}
          onClick={() => {
            const text = build();
            if (text) copy(text);
          }}
        >
          复制我的学习记录
        </button>
        {!hasRecords && <span className="text-sm text-fd-muted-foreground">还没有记录；记录只保存在你的浏览器里</span>}
        {state === 'copied' && (
          <span role="status" className="text-sm text-emerald-700 dark:text-emerald-300">
            已复制学习记录
          </span>
        )}
      </div>
      {state === 'manual' && (
        <ManualCopy text={manualText} hint="自动复制失败，请全选下面的内容，手动复制：" label="学习记录" />
      )}
    </div>
  );
}
