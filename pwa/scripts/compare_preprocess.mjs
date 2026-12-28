/**
 * Node runner for comparing TypeScript preprocessing (`preprocessFundusPixels`) against Python.
 * Usage: node pwa/scripts/compare_preprocess.mjs <manifest.json> <out_dir>
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { build } from '../node_modules/esbuild/lib/main.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const pwaRoot = path.resolve(__dirname, '..');

const [, , manifestPath, outDir] = process.argv;
if (!manifestPath || !outDir) {
  console.error('Usage: node compare_preprocess.mjs <manifest.json> <out_dir>');
  process.exit(1);
}

// Bundle src/ml/preprocess.ts to a temp ESM file so Node can import it directly
const tmpBundle = path.join(outDir, '_ts_preprocess_bundle.mjs');
await build({
  entryPoints: [path.join(pwaRoot, 'src/ml/preprocess.ts')],
  bundle: true,
  platform: 'node',
  format: 'esm',
  outfile: tmpBundle,
});

const { preprocessFundusPixels } = await import(pathToFileURL(tmpBundle).href);
const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf-8'));

for (const item of manifest) {
  const rgbaBuf = fs.readFileSync(item.rgba_path);
  const rgba = new Uint8ClampedArray(rgbaBuf.buffer, rgbaBuf.byteOffset, rgbaBuf.byteLength);
  const { tensor, enhancedRgba } = preprocessFundusPixels(rgba, item.width, item.height);
  fs.writeFileSync(item.ts_rgb_path, Buffer.from(enhancedRgba.buffer, enhancedRgba.byteOffset, enhancedRgba.byteLength));
  fs.writeFileSync(item.ts_tensor_path, Buffer.from(tensor.buffer, tensor.byteOffset, tensor.byteLength));
}

fs.unlinkSync(tmpBundle);
console.log(`Processed ${manifest.length} images with TypeScript preprocessFundusPixels.`);
