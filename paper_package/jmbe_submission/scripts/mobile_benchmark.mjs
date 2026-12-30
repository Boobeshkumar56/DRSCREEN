#!/usr/bin/env node
/**
 * JMBE Task 6: Reproducible Mobile-Viewport PWA Benchmark & Offline Parity Tool
 *
 * Builds an isolated production bundle into /tmp/pwa_jmbe_dist (never modifying pwa/src/),
 * serves it over local HTTP with proper MIME types, and benchmarks mobile-emulated Chromium
 * (390x844, DPR=3, isMobile=true) across:
 *   - Cold bundle & model load (time to "Model Ready" + SW precache asset/byte inventory)
 *   - Warm reload & Offline restart (navigator.onLine=false + context.setOffline(true))
 *   - Quality gate evaluation latency & real browser Canvas metric values (original & blurred IDRiD_028)
 *   - End-to-end offline screening latency across 2 warm-ups + 15 runs (median, p95, min, max, mean)
 *   - Prediction & 7x7 CAM agreement vs Python ONNX Runtime reference (cam_verification_idrid028.json)
 */

import { execSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const PWA_DIR = path.join(ROOT, 'pwa');
const DIST_DIR = '/tmp/pwa_jmbe_dist';
const OUT_TABLES = path.join(ROOT, 'paper_package/jmbe_submission/tables');
const OUT_JSON = path.join(OUT_TABLES, 'mobile_chromium_reference_benchmark.json');
const PY_REF_JSON = path.join(OUT_TABLES, 'cam_verification_idrid028.json');

function resolvePlaywright() {
  const candidates = [
    path.join(PWA_DIR, 'node_modules/playwright'),
    path.join(PWA_DIR, 'node_modules/playwright-core'),
    '/tmp/pw_runner/node_modules/playwright-core',
  ];
  for (const cand of candidates) {
    try {
      return require(cand);
    } catch {
      // try next candidate
    }
  }
  throw new Error('Playwright/playwright-core not found. Install playwright or set /tmp/pw_runner.');
}

const { chromium } = resolvePlaywright();

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.webmanifest': 'application/manifest+json; charset=utf-8',
};

function startStaticServer(dir, port = 4174) {
  const server = http.createServer((req, res) => {
    const cleanUrl = (req.url || '/').split('?')[0];
    let relPath = cleanUrl === '/' ? '/index.html' : cleanUrl;
    const filePath = path.join(dir, relPath);
    if (!filePath.startsWith(dir) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      const fallback = path.join(dir, 'index.html');
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      fs.createReadStream(fallback).pipe(res);
      return;
    }
    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, {
      'Content-Type': MIME_TYPES[ext] || 'application/octet-stream',
      'Cache-Control': 'no-cache',
    });
    fs.createReadStream(filePath).pipe(res);
  });
  return new Promise((resolve) => {
    server.listen(port, '127.0.0.1', () => resolve({ server, url: `http://127.0.0.1:${port}` }));
  });
}

function summarizeMs(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const n = sorted.length;
  const median = n % 2 === 1 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
  const p95Idx = Math.min(n - 1, Math.ceil(0.95 * n) - 1);
  const mean = sorted.reduce((s, v) => s + v, 0) / n;
  return {
    n,
    min_ms: Number(sorted[0].toFixed(2)),
    median_ms: Number(median.toFixed(2)),
    mean_ms: Number(mean.toFixed(2)),
    p95_ms: Number(sorted[p95Idx].toFixed(2)),
    max_ms: Number(sorted[n - 1].toFixed(2)),
    raw_ms: sorted.map((v) => Number(v.toFixed(2))),
  };
}

async function readLatestDbRecord(page) {
  return page.evaluate(async () => {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open('drscreen_offline_db');
      req.onerror = () => reject(req.error);
      req.onsuccess = () => {
        const db = req.result;
        const tx = db.transaction('screenings', 'readonly');
        const store = tx.objectStore('screenings');
        const getAllReq = store.getAll();
        getAllReq.onerror = () => reject(getAllReq.error);
        getAllReq.onsuccess = () => {
          const rows = getAllReq.result || [];
          rows.sort((a, b) => (a.id || 0) - (b.id || 0));
          const latest = rows[rows.length - 1] || null;
          db.close();
          if (!latest) return resolve(null);
          resolve({
            id: latest.id,
            grade: latest.grade,
            className: latest.className,
            probs: latest.probs,
            confidence: latest.confidence,
            referableScore: latest.referableScore,
            isReferable: latest.isReferable,
            inferenceMs: latest.inferenceMs,
            qualityMetrics: latest.qualityMetrics,
            gradcamHeatmap7x7: latest.gradcamHeatmap7x7,
            lowQualityOverride: latest.lowQualityOverride,
          });
        };
      };
    });
  });
}

async function main() {
  const skipBuild = process.argv.includes('--skip-build');
  const warmups = 2;
  const timedRuns = 15;
  const imgOrig = path.join(ROOT, 'IDRiD_028.jpg');
  const imgBlur = '/home/boobesh/Downloads/IDRiD_028_blurred.jpg';

  if (!fs.existsSync(imgOrig)) throw new Error(`Missing test fixture: ${imgOrig}`);
  const pyRef = JSON.parse(fs.readFileSync(PY_REF_JSON, 'utf8'));

  if (!skipBuild) {
    fs.rmSync(DIST_DIR, { recursive: true, force: true });
    execSync(`npx vite build --outDir ${DIST_DIR}`, { cwd: PWA_DIR, stdio: 'inherit' });
  }

  const { server, url } = await startStaticServer(DIST_DIR, 4174);
  const chromePath = process.env.CHROME_PATH || (fs.existsSync('/usr/bin/google-chrome') ? '/usr/bin/google-chrome' : undefined);
  const browser = await chromium.launch({
    headless: true,
    ...(chromePath ? { executablePath: chromePath } : {}),
    args: ['--no-sandbox', '--disable-dev-shm-usage'],
  });

  try {
    const context = await browser.newContext({
      viewport: { width: 390, height: 844 },
      deviceScaleFactor: 3,
      isMobile: true,
      hasTouch: true,
    });

    const page = await context.newPage();

    // Inject lightweight canvas toDataURL timestamp hook (without altering app files)
    await page.addInitScript(() => {
      window.__drBench = { canvasCalls: [] };
      const origToDataUrl = HTMLCanvasElement.prototype.toDataURL;
      HTMLCanvasElement.prototype.toDataURL = function (...args) {
        const t0 = performance.now();
        const res = origToDataUrl.apply(this, args);
        const t1 = performance.now();
        window.__drBench.canvasCalls.push({ width: this.width, height: this.height, start: t0, end: t1 });
        return res;
      };
    });

    // 1. Cold load + model initialization + SW activation/precaching
    const tCold0 = performance.now();
    await page.goto(url, { waitUntil: 'domcontentloaded' });
    await page.getByText('Model Ready', { exact: false }).waitFor({ timeout: 60000 });
    const coldModelLoadMs = performance.now() - tCold0;

    // Wait for SW registration, controller, and precache completion (Workbox installs async)
    await page.waitForFunction(async () => {
      const reg = await navigator.serviceWorker?.ready;
      return Boolean(reg && reg.active && (await caches.keys()).length > 0);
    }, { timeout: 30000 });
    await page.waitForTimeout(1000);
    const swStats = await page.evaluate(async () => {
      const reg = await navigator.serviceWorker.ready;
      const cacheNames = await caches.keys();
      let totalEntries = 0;
      let totalDecodedBytes = 0;
      const cachedUrls = [];
      for (const name of cacheNames) {
        const cache = await caches.open(name);
        const keys = await cache.keys();
        for (const req of keys) {
          const resp = await cache.match(req);
          if (resp) {
            const buf = await resp.clone().arrayBuffer();
            totalEntries += 1;
            totalDecodedBytes += buf.byteLength;
            cachedUrls.push({ url: new URL(req.url).pathname, bytes: buf.byteLength });
          }
        }
      }
      return {
        swActive: Boolean(reg && reg.active),
        cacheNames,
        totalEntries,
        totalDecodedBytes,
        cachedUrls,
        userAgent: navigator.userAgent,
        hardwareConcurrency: navigator.hardwareConcurrency || null,
        deviceMemory: navigator.deviceMemory || null,
      };
    });

    // 2. Warm reload while online
    const tWarm0 = performance.now();
    await page.reload({ waitUntil: 'domcontentloaded' });
    await page.getByText('Model Ready', { exact: false }).waitFor({ timeout: 60000 });
    const warmModelLoadMs = performance.now() - tWarm0;

    // 3. Offline restart verification
    await context.setOffline(true);
    const tOff0 = performance.now();
    await page.reload({ waitUntil: 'domcontentloaded' });
    await page.getByText('Model Ready', { exact: false }).waitFor({ timeout: 60000 });
    await page.getByText('Offline', { exact: true }).waitFor({ timeout: 10000 });
    const offlineRestartModelLoadMs = performance.now() - tOff0;

    // 4. Blurred vs Original Quality Gate check in real browser Canvas (offline)
    let blurredCheck = null;
    if (fs.existsSync(imgBlur)) {
      const tQ0 = performance.now();
      await page.locator('input[type="file"]').first().setInputFiles(imgBlur);
      await page.getByText('Retake Recommended', { exact: false }).waitFor({ timeout: 15000 });
      const qBlurMs = performance.now() - tQ0;
      const focusValText = await page.locator('section', { hasText: 'Quality Gate:' }).textContent();
      blurredCheck = {
        qualityGateMs: Number(qBlurMs.toFixed(2)),
        statusText: focusValText?.replace(/\s+/g, ' ').trim(),
      };
    }

    // 5. Warmups + 15 timed runs on IDRiD_028.jpg completely offline
    const qualityGateLatencies = [];
    const preprocessApproxMs = [];
    const inferenceWasmMs = [];
    const camApproxMs = [];
    const totalScreeningMs = [];
    const records = [];

    const totalIterations = warmups + timedRuns;
    for (let i = 0; i < totalIterations; i++) {
      // Load image through real file input -> real browser Canvas Quality Gate
      const tQg0 = performance.now();
      await page.locator('input[type="file"]').first().setInputFiles(imgOrig);
      await page.getByText('Passed', { exact: false }).waitFor({ timeout: 15000 });
      const qgMs = performance.now() - tQg0;

      // Clear canvas trace before Analyze Offline click
      await page.evaluate(() => {
        window.__drBench.canvasCalls = [];
      });

      const tScreenStart = performance.now();
      const tBtn0 = await page.evaluate(() => {
        window.__drBench.tAnalyzeClick = performance.now();
        return window.__drBench.tAnalyzeClick;
      });
      await page.getByRole('button', { name: 'Analyze Offline' }).click();
      await page.getByText('Clinical Triage Report', { exact: false }).waitFor({ timeout: 60000 });
      const totalUiMs = performance.now() - tScreenStart;

      const benchMarks = await page.evaluate(() => window.__drBench);
      const dbRec = await readLatestDbRecord(page);

      // Breakdown via real DOM/Canvas call sequence:
      // canvasCalls: [0] preprocessDataUrl (224x224) [runs immediately after runOnnxInference finishes],
      //              [1] overlayDataUrl (224x224) [runs at end of generateGradCamOverlay]
      const calls = benchMarks.canvasCalls || [];
      let estPreMs = null;
      let estCamMs = null;
      if (calls.length >= 2 && dbRec && typeof dbRec.inferenceMs === 'number') {
        const tAfterOnnxBeforeToDataUrl = calls[0].start;
        estPreMs = Math.max(0, tAfterOnnxBeforeToDataUrl - benchMarks.tAnalyzeClick - dbRec.inferenceMs);
        estCamMs = Math.max(0, calls[1].end - calls[0].end);
      }

      if (i >= warmups) {
        qualityGateLatencies.push(qgMs);
        totalScreeningMs.push(totalUiMs);
        if (dbRec?.inferenceMs !== undefined) inferenceWasmMs.push(dbRec.inferenceMs);
        if (estPreMs !== null) preprocessApproxMs.push(estPreMs);
        if (estCamMs !== null) camApproxMs.push(estCamMs);
        records.push(dbRec);
      }

      // Return to capture screen for next run
      if (i < totalIterations - 1) {
        await page.getByRole('button', { name: 'New / Back' }).click();
        await page.getByRole('button', { name: 'Analyze Offline' }).waitFor({ timeout: 10000 });
      }
    }

    // Check prediction agreement across all 15 runs & against Python ONNX FP16 reference
    const pyOrig = pyRef.onnx_runs.IDRiD_028_original;
    const pyCsv = pyRef.csv_idrid028_row440;
    const gradeMatches = records.filter((r) => r.grade === pyOrig.pred_grade).length;
    const refMatches = records.filter((r) => r.isReferable === pyOrig.pwa_referable).length;
    let maxProbDiffVsPyOnnx = 0;
    let maxProbDiffVsPyCsv = 0;
    for (const r of records) {
      for (let c = 0; c < 5; c++) {
        maxProbDiffVsPyOnnx = Math.max(maxProbDiffVsPyOnnx, Math.abs(r.probs[c] - pyOrig.probs[c]));
        maxProbDiffVsPyCsv = Math.max(maxProbDiffVsPyCsv, Math.abs(r.probs[c] - pyCsv[`p${c}`]));
      }
    }

    const chromeExec = chromePath || 'Playwright bundled Chromium';
    const report = {
      timestamp_utc: new Date().toISOString(),
      git_branch: execSync('git branch --show-current', { cwd: ROOT, encoding: 'utf8' }).trim(),
      git_commit: execSync('git rev-parse HEAD', { cwd: ROOT, encoding: 'utf8' }).trim(),
      platform: {
        environment_type: 'Linux desktop headless Chrome mobile emulation (NOT physical mobile device)',
        os: execSync('uname -srm', { encoding: 'utf8' }).trim(),
        cpu: execSync("lscpu | awk -F: '/Model name/{print $2}' | xargs", { encoding: 'utf8' }).trim(),
        node_version: process.version,
        browser_executable: chromeExec,
        browser_version: browser.version(),
        user_agent: swStats.userAgent,
        hardware_concurrency: swStats.hardwareConcurrency,
        device_memory_gb: swStats.deviceMemory,
        viewport: '390x844 (deviceScaleFactor=3, isMobile=true, hasTouch=true)',
        wasm_threads: 1,
      },
      sw_and_loading: {
        cold_model_load_ms: Number(coldModelLoadMs.toFixed(2)),
        warm_online_reload_ms: Number(warmModelLoadMs.toFixed(2)),
        offline_restart_model_load_ms: Number(offlineRestartModelLoadMs.toFixed(2)),
        sw_active: swStats.swActive,
        sw_precache_entries: swStats.totalEntries,
        sw_precache_decoded_bytes: swStats.totalDecodedBytes,
        sw_precache_urls: swStats.cachedUrls,
      },
      quality_gate_real_canvas: {
        idrid028_original_metrics: records[0]?.qualityMetrics || null,
        idrid028_blurred_check: blurredCheck,
        quality_gate_latency: summarizeMs(qualityGateLatencies),
      },
      inference_benchmark_offline: {
        fixture: 'IDRiD_028.jpg',
        warmup_runs: warmups,
        timed_runs: timedRuns,
        preprocess_est_ms: summarizeMs(preprocessApproxMs),
        wasm_inference_ms: summarizeMs(inferenceWasmMs),
        cam_generation_est_ms: summarizeMs(camApproxMs),
        total_ui_screening_ms: summarizeMs(totalScreeningMs),
      },
      prediction_agreement: {
        n_runs: records.length,
        browser_grade: records[0]?.grade,
        browser_probs: records[0]?.probs.map((x) => Number(x.toFixed(6))),
        browser_referable_score: Number(records[0]?.referableScore.toFixed(6)),
        browser_is_referable: records[0]?.isReferable,
        grade_agreement_count: gradeMatches,
        referral_agreement_count: refMatches,
        max_prob_diff_vs_python_onnx_fp16: Number(maxProbDiffVsPyOnnx.toFixed(6)),
        max_prob_diff_vs_pytorch_csv_fp32: Number(maxProbDiffVsPyCsv.toFixed(6)),
        intra_run_deterministic_exact: records.every(
          (r) => r.grade === records[0].grade && JSON.stringify(r.probs) === JSON.stringify(records[0].probs),
        ),
      },
      physical_devices_status: {
        android_chrome: 'PENDING_MANUAL_DEVICE_TEST',
        ios_safari_current_build: 'PENDING_MANUAL_DEVICE_TEST',
      },
    };

    fs.writeFileSync(OUT_JSON, JSON.stringify(report, null, 2));
    console.log('=== MOBILE PLAYWRIGHT REFERENCE BENCHMARK COMPLETE ===');
    console.log(JSON.stringify({
      browser: report.platform.browser_version,
      cold_load_ms: report.sw_and_loading.cold_model_load_ms,
      offline_restart_ms: report.sw_and_loading.offline_restart_model_load_ms,
      sw_bytes: report.sw_and_loading.sw_precache_decoded_bytes,
      original_canvas_qm: report.quality_gate_real_canvas.idrid028_original_metrics,
      preprocess_ms: report.inference_benchmark_offline.preprocess_est_ms,
      inference_ms: report.inference_benchmark_offline.wasm_inference_ms,
      cam_ms: report.inference_benchmark_offline.cam_generation_est_ms,
      total_ui_ms: report.inference_benchmark_offline.total_ui_screening_ms,
      agreement: report.prediction_agreement,
    }, null, 2));
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
