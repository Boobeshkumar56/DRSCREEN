#!/usr/bin/env node
/**
 * Real-Chrome HTML5 Canvas Quality-Gate bridge.
 * Bundles pwa/src/ml/qualityGate.ts via esbuild and executes the exported
 * `runQualityGate(blob)` inside headless Google Chrome over HTTP so Canvas
 * decoding (`createImageBitmap` + `imageSmoothingQuality='high'` + `drawImage`)
 * matches browser production behavior bit-for-bit.
 *
 * Usage:
 *   node canvas_quality_gate_bridge.mjs <manifest.json> <output.json>
 * where <manifest.json> is a JSON array of { "id": string, "path": string }.
 */
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '../../..');
const pwaRoot = path.join(repoRoot, 'pwa');

const requirePwa = createRequire(path.join(pwaRoot, 'package.json'));
const { build } = requirePwa('esbuild');
const requirePw = createRequire('/tmp/pw_runner/package.json');
const { chromium } = requirePw('playwright-core');

const [, , manifestPath, outputPath] = process.argv;
if (!manifestPath || !outputPath) {
  console.error('Usage: node canvas_quality_gate_bridge.mjs <manifest.json> <output.json>');
  process.exit(1);
}

const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf-8'));

// Bundle pwa/src/ml/qualityGate.ts for browser execution
const bundled = await build({
  entryPoints: [path.join(pwaRoot, 'src/ml/qualityGate.ts')],
  bundle: true,
  write: false,
  format: 'iife',
  globalName: 'DRQualityGate',
  platform: 'browser',
});
const qgCode = bundled.outputFiles[0].text;

// Minimal local HTTP server serving harness page, bundled TS module, and manifest images
const idToPath = new Map(manifest.map((item) => [item.id, item.path]));
const server = http.createServer((req, res) => {
  const reqUrl = new URL(req.url, 'http://127.0.0.1');
  if (reqUrl.pathname === '/') {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end('<!doctype html><html><body><script src="/qg.js"></script></body></html>');
    return;
  }
  if (reqUrl.pathname === '/qg.js') {
    res.writeHead(200, { 'Content-Type': 'application/javascript; charset=utf-8' });
    res.end(qgCode);
    return;
  }
  if (reqUrl.pathname === '/img') {
    const id = reqUrl.searchParams.get('id');
    const filePath = idToPath.get(id);
    if (!filePath || !fs.existsSync(filePath)) {
      res.writeHead(404);
      res.end('Not found');
      return;
    }
    const ext = path.extname(filePath).toLowerCase();
    const mime =
      ext === '.png' ? 'image/png' : ext === '.webp' ? 'image/webp' : 'image/jpeg';
    res.writeHead(200, { 'Content-Type': mime });
    fs.createReadStream(filePath).pipe(res);
    return;
  }
  res.writeHead(404);
  res.end('Not found');
});

await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
const { port } = server.address();
const baseUrl = `http://127.0.0.1:${port}`;

const chromePath = fs.existsSync('/usr/bin/google-chrome')
  ? '/usr/bin/google-chrome'
  : undefined;

const browser = await chromium.launch({
  executablePath: chromePath,
  headless: true,
  args: ['--no-sandbox', '--disable-dev-shm-usage'],
});

const results = [];
try {
  const page = await browser.newPage();
  await page.goto(baseUrl, { waitUntil: 'load' });

  // Process in batches so Chrome memory stays bounded and fast
  const batchSize = 100;
  for (let start = 0; start < manifest.length; start += batchSize) {
    const batch = manifest.slice(start, start + batchSize);
    const batchOut = await page.evaluate(async (items) => {
      const out = [];
      for (const item of items) {
        try {
          const resp = await fetch(`/img?id=${encodeURIComponent(item.id)}`);
          if (!resp.ok) {
            out.push({ id: item.id, error: `HTTP ${resp.status}` });
            continue;
          }
          const blob = await resp.blob();
          const url = URL.createObjectURL(blob);
          const img = new Image();
          img.src = url;
          await img.decode();
          const res = await window.DRQualityGate.runQualityGate(img);
          URL.revokeObjectURL(url);
          out.push({ id: item.id, ...res });
        } catch (err) {
          out.push({ id: item.id, error: String(err) });
        }
      }
      return out;
    }, batch);
    results.push(...batchOut);
    if (manifest.length >= 200) {
      console.error(`Chrome Canvas progress: ${Math.min(start + batchSize, manifest.length)}/${manifest.length}`);
    }
  }
} finally {
  await browser.close();
  server.close();
}

fs.writeFileSync(outputPath, JSON.stringify(results, null, 2));
console.log(`Saved ${results.length} Chrome Canvas quality-gate results to ${outputPath}`);
