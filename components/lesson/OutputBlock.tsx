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

const MAX_OUTPUT_BYTES = 256 * 1024;

// Reads the printout at build time so it is never copied by hand. A missing file fails the build.
// Symlinks are resolved first so a link inside examples/ cannot publish a file from elsewhere.
function readOutput(src: string): string {
  const root = process.cwd();
  const examples = fs.realpathSync(path.join(root, 'examples'));
  const requested = path.resolve(root, src);
  if (!fs.existsSync(requested)) throw new Error(`OutputBlock: ${src} does not exist`);
  const file = fs.realpathSync(requested);
  if (!file.startsWith(examples + path.sep)) throw new Error(`OutputBlock: src must point inside examples/, got "${src}"`);
  const stat = fs.statSync(file);
  if (!stat.isFile() || stat.size > MAX_OUTPUT_BYTES)
    throw new Error(`OutputBlock: ${src} must be a regular file under ${MAX_OUTPUT_BYTES} bytes`);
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
