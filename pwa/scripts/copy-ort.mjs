import { cpSync, existsSync, mkdirSync, readdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const rootDir = resolve(__dirname, '..');
const srcDir = join(rootDir, 'node_modules', 'onnxruntime-web', 'dist');
const destDir = join(rootDir, 'public', 'ort');

if (!existsSync(srcDir)) {
  console.warn('[copy-ort] onnxruntime-web/dist not found yet — skipping.');
  process.exit(0);
}

mkdirSync(destDir, { recursive: true });

const files = readdirSync(srcDir).filter(
  (name) => name.endsWith('.wasm') || name.endsWith('.mjs'),
);

if (files.length === 0) {
  console.warn('[copy-ort] No .wasm or .mjs files found in', srcDir);
  process.exit(0);
}

for (const file of files) {
  cpSync(join(srcDir, file), join(destDir, file));
}

console.log(`[copy-ort] Copied ${files.length} runtime file(s) to public/ort/.`);
