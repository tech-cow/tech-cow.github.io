import fs from 'node:fs';
import path from 'node:path';
import type { ReactNode } from 'react';
import { CodeBlock, Pre } from 'fumadocs-ui/components/codeblock';

export interface OutputBlockProps {
  /** repo-relative path to a real run output, e.g. examples/self-attention/output.txt */
  src?: string;
  title?: string;
  children?: ReactNode;
}

// Reads the printout at build time so it is never copied by hand. A missing file fails the build.
function readOutput(src: string): string {
  const root = process.cwd();
  const file = path.resolve(root, src);
  if (!file.startsWith(path.join(root, 'examples') + path.sep))
    throw new Error(`OutputBlock: src must point inside examples/, got "${src}"`);
  if (!fs.existsSync(file)) throw new Error(`OutputBlock: ${src} does not exist`);
  return fs.readFileSync(file, 'utf8').replace(/\s+$/, '');
}

export function OutputBlock({ src, title = 'Output', children }: OutputBlockProps) {
  const text = src ? readOutput(src) : undefined;
  return (
    <CodeBlock title={title} data-output-src={src}>
      <Pre>
        <code>{text ?? children}</code>
      </Pre>
    </CodeBlock>
  );
}
