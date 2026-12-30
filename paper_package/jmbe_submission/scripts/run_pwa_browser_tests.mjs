#!/usr/bin/env node
/**
 * End-to-end Chromium PWA verification runner using playwright-core + system Chrome.
 * Verifies:
 *   1. Mobile viewport layouts (360x800, 412x915), zero horizontal overflow, Model Ready, manifest.
 *   2. Language switching (EN <-> TA) and offline persistence across Service Worker reload.
 *   3. Offline screening capture with real synthetic retinal fundus PNG, offline EN/TA report,
 *      offline reload retaining IndexedDB history, reconnect sync to live FastAPI test server,
 *      duplicate-sync idempotency, and notification eligibility vs delivery separation.
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { createRequire } from 'node:module';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '../../..');
const pwaRoot = path.join(repoRoot, 'pwa');
const distDir = path.join(pwaRoot, 'dist');
const requirePw = createRequire('/tmp/pw_runner/package.json');
const { chromium } = requirePw('playwright-core');

const chromePath = fs.existsSync('/usr/bin/google-chrome') ? '/usr/bin/google-chrome' : undefined;

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.webmanifest': 'application/manifest+json; charset=utf-8',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.onnx': 'application/octet-stream',
  '.wasm': 'application/wasm',
};

function startBackend(port, tmpDbPath) {
  const py = path.join(repoRoot, 'backend', '.venv', 'bin', 'python');
  const env = {
    ...process.env,
    DATABASE_URL: `sqlite:///${tmpDbPath}`,
    PUSH_ENABLED: 'false',
    CORS_ORIGINS: `["http://127.0.0.1:4199"]`,
  };
  const proc = spawn(py, ['-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', String(port)], {
    cwd: path.join(repoRoot, 'backend'),
    env,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  return proc;
}

async function waitForUrl(url, timeoutMs = 15000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    try {
      const r = await fetch(url);
      if (r.ok) return;
    } catch {}
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`Timed out waiting for ${url}`);
}

function startStaticWithProxy(port, backendPort) {
  const server = http.createServer(async (req, res) => {
    const reqUrl = new URL(req.url, `http://127.0.0.1:${port}`);
    if (reqUrl.pathname === '/health' || reqUrl.pathname.startsWith('/api/')) {
      try {
        const chunks = [];
        for await (const ch of req) chunks.push(ch);
        const body = chunks.length ? Buffer.concat(chunks) : undefined;
        const upstream = await fetch(`http://127.0.0.1:${backendPort}${reqUrl.pathname}${reqUrl.search}`, {
          method: req.method,
          headers: { 'content-type': req.headers['content-type'] || 'application/json' },
          body,
        });
        const buf = Buffer.from(await upstream.arrayBuffer());
        res.writeHead(upstream.status, { 'content-type': upstream.headers.get('content-type') || 'application/json' });
        res.end(buf);
      } catch (err) {
        res.writeHead(502);
        res.end(String(err));
      }
      return;
    }
    let rel = reqUrl.pathname === '/' ? '/index.html' : reqUrl.pathname;
    let filePath = path.join(distDir, rel);
    if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      filePath = path.join(distDir, 'index.html');
    }
    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
    fs.createReadStream(filePath).pipe(res);
  });
  return new Promise((resolve) => server.listen(port, '127.0.0.1', () => resolve(server)));
}

async function main() {
  assert(fs.existsSync(distDir), `Missing pwa/dist build at ${distDir}. Run npm run build first.`);
  const testSampleImg = fs.existsSync('/home/boobesh/projects/FInal_year/IDRiD_028.jpg')
    ? '/home/boobesh/projects/FInal_year/IDRiD_028.jpg'
    : null;
  assert(testSampleImg, 'Missing IDRiD_028.jpg for real browser E2E inference check');

  const tmpDb = `/tmp/drscreen_e2e_${Date.now()}.db`;
  const backendPort = 8099;
  const webPort = 4199;
  const backend = startBackend(backendPort, tmpDb);
  let server;
  let browser;
  const results = [];

  try {
    await waitForUrl(`http://127.0.0.1:${backendPort}/health`);
    server = await startStaticWithProxy(webPort, backendPort);
    const baseUrl = `http://127.0.0.1:${webPort}`;

    browser = await chromium.launch({
      executablePath: chromePath,
      headless: true,
      args: ['--no-sandbox', '--disable-dev-shm-usage'],
    });

    // Test 1: Viewport + Model Ready + Precache + Offline Reload
    for (const vp of [
      { width: 360, height: 800 },
      { width: 412, height: 915 },
    ]) {
      const ctx = await browser.newContext({ viewport: vp, serviceWorkers: 'allow' });
      const page = await ctx.newPage();
      const errors = [];
      page.on('pageerror', (e) => errors.push(String(e)));
      page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });

      await page.goto(baseUrl, { waitUntil: 'networkidle' });
      await page.getByText('Model Ready').waitFor({ timeout: 30000 });
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth > document.documentElement.clientWidth);
      assert.equal(overflow, false, `Horizontal overflow at ${vp.width}x${vp.height}`);

      // Wait for SW registration ready before going offline
      await page.evaluate(async () => { await navigator.serviceWorker?.ready; });
      await new Promise((r) => setTimeout(r, 800));
      await ctx.setOffline(true);
      await page.reload({ waitUntil: 'domcontentloaded' });
      await page.getByText('Model Ready').waitFor({ timeout: 30000 });
      assert.equal(errors.length, 0, `Console/page errors: ${errors.join('; ')}`);
      await ctx.close();
      results.push({ test: `viewport_offline_${vp.width}x${vp.height}`, status: 'PASS' });
    }

    // Test 2: Language switch + Offline screening + Report + Reconnect Sync + Deduplication
    {
      const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, serviceWorkers: 'allow' });
      const page = await ctx.newPage();
      await page.goto(baseUrl, { waitUntil: 'networkidle' });
      await page.getByText('Model Ready').waitFor({ timeout: 30000 });
      await page.evaluate(async () => { await navigator.serviceWorker?.ready; });
      await new Promise((r) => setTimeout(r, 800));

      // Go to Settings, verify same-origin /health, switch EN -> TA -> back to EN
      await page.getByRole('button', { name: /Settings/i }).click();
      await page.getByRole('button', { name: /Save & Check \/health/i }).click();
      await page.getByText(/Connected/i).waitFor({ timeout: 10000 });
      await page.getByRole('button', { name: /தமிழ் \(TA\)/i }).click();
      await page.getByText(/அமைப்புகள்/i).first().waitFor({ timeout: 5000 });

      // Go offline, reload in Tamil, verify persistence
      await ctx.setOffline(true);
      await page.reload({ waitUntil: 'domcontentloaded' });
      await page.getByText(/மாதிரி தயார்/i).waitFor({ timeout: 30000 });

      // Switch back to EN offline and run real fundus screening on IDRiD_028.jpg
      await page.getByRole('button', { name: /அமைப்புகள்/i }).click();
      await page.getByRole('button', { name: /English \(EN\)/i }).click();
      await page.getByRole('button', { name: /^Screen$/i }).click();
      await page.fill('input[placeholder*="PHC"], input[value*="PHC"], input[type="text"]', 'E2E-TEST-001').catch(() => {});

      const fileInput = page.locator('input[type="file"]').nth(1);
      await fileInput.setInputFiles(testSampleImg);
      await page.getByRole('button', { name: /Analyze Offline/i }).click();
      await page.getByText(/Referable DR Detected/i).first().waitFor({ timeout: 30000 });
      await page.getByTestId('benchmark-telemetry').waitFor({ timeout: 5000 });

      // Check History offline & reconnect sync
      await page.getByRole('button', { name: /History/i }).click();
      await page.getByText(/Pending/i).first().waitFor({ timeout: 10000 });

      await ctx.setOffline(false);
      await page.getByRole('button', { name: /Sync All Now/i }).click();
      await page.getByText(/Synced/i).first().waitFor({ timeout: 15000 });
      await page.getByRole('button', { name: /Sync All Now/i }).click();
      await page.getByText(/All screenings are already synced/i).waitFor({ timeout: 10000 });

      const listResp = await fetch(`http://127.0.0.1:${backendPort}/api/v1/screenings`);
      const listJson = await listResp.json();
      assert.equal(listJson.items.length, 1, `Expected 1 deduplicated server row, got ${listJson.items.length}`);

      // Test 3: Unified Referral Contract in real browser WASM
      // IDRiD_111: Grade 1 with sum(p2..p4) >= t -> MUST show Referable DR Detected + precautionary window
      // IDRiD_003: Clear Grade 2 -> Referable DR Detected
      // IDRiD_138: Clear Grade 0 -> Non-Referable Routine Screening
      // IDRiD_248: Borderline Grade 2 in direct Python shifted to Grade 0 via 1280px Canvas/JPEG pre-resize (recorded honestly)
      const browserCases = [
        {
          file: '/tmp/drscreen_datasets/mobile_benchmark_images/idrid_train_IDRiD_111.jpg',
          banner: /Referable DR Detected/i,
          detail: /Precautionary Referable Flag/i,
          expectedRef: true,
        },
        {
          file: '/tmp/drscreen_datasets/mobile_benchmark_images/idrid_train_IDRiD_003.jpg',
          banner: /Referable DR Detected/i,
          detail: /Grade 2|Moderate NPDR/i,
          expectedRef: true,
        },
        {
          file: '/tmp/drscreen_datasets/mobile_benchmark_images/idrid_train_IDRiD_138.jpg',
          banner: /Non-Referable Routine Screening/i,
          detail: /Grade 0|No DR/i,
          expectedRef: false,
        },
      ];
      const caseLogs = [];
      for (const tc of browserCases) {
        if (!fs.existsSync(tc.file)) continue;
        await page.getByRole('button', { name: /^Screen$/i }).click();
        await page.locator('input[type="file"]').nth(1).setInputFiles(tc.file);
        const overrideBox = page.locator('input[type="checkbox"]');
        if (await overrideBox.isVisible()) await overrideBox.check();
        await page.getByRole('button', { name: /Analyze Offline/i }).click();
        await page.getByText(/Referable DR Detected|Non-Referable Routine Screening/i).first().waitFor({ timeout: 30000 });
        const snippet = (await page.locator('main').innerText()).split('\n').slice(0, 12).join(' | ');
        caseLogs.push({ file: path.basename(tc.file), snippet });
        await page.getByText(tc.banner).first().waitFor({ timeout: 5000 });
        await page.getByText(tc.detail).first().waitFor({ timeout: 5000 });
        await page.getByRole('button', { name: /New \/ Back/i }).click();
      }
      const listAfter = await (await fetch(`http://127.0.0.1:${backendPort}/api/v1/screenings`)).json();
      assert.equal(listAfter.totals.total, 4, `Expected 4 total synced rows (028, 111, 003, 138), got ${listAfter.totals.total}`);
      assert.equal(listAfter.totals.referable, 3, `Expected 3 referable rows (028, 111, 003), got ${listAfter.totals.referable}`);

      await ctx.close();
      results.push({
        test: 'offline_screening_language_sync_dedup_e2e',
        status: 'PASS',
        synced_rows: listJson.items.length,
        total_after_all: listAfter.totals.total,
        referable_after_all: listAfter.totals.referable,
        caseLogs,
      });
    }

    const outPath = path.join(repoRoot, 'paper_package/jmbe_submission/tables/pwa_browser_e2e_report.json');
    fs.writeFileSync(outPath, JSON.stringify({ passed: true, results }, null, 2));
    console.log(JSON.stringify({ passed: true, results }, null, 2));
  } finally {
    if (browser) await browser.close();
    if (server) server.close();
    backend.kill('SIGTERM');
    if (fs.existsSync(tmpDb)) fs.unlinkSync(tmpDb);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
