// Run from pwa with two distinct production builds. Optional third directory
// is the pre-prompt release. Only fresh, ephemeral loopback origins are used.
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join } from 'node:path';
import { chromium, webkit } from '@playwright/test';

const [previous, latest, legacy] = process.argv.slice(2);
assert(previous && latest, 'Usage: node scripts/test-upgrade.mjs previous latest [legacy]');
const types = {
  '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript',
  '.css': 'text/css', '.wasm': 'application/wasm', '.png': 'image/png',
  '.json': 'application/json', '.webmanifest': 'application/manifest+json',
};

async function run(engine, initial, isLegacy) {
  let root = initial;
  let rejectBundle = false;
  const server = createServer(async (req, res) => {
    const path = new URL(req.url, 'http://localhost').pathname.slice(1) || 'index.html';
    if (!/^[\w./-]+$/.test(path) || path.includes('..') || path.startsWith('api/')) {
      return res.writeHead(404).end();
    }
    try {
      if (rejectBundle && /^assets\/index-.*\.js$/.test(path)) {
        return res.writeHead(200, { 'Content-Type': 'text/html' }).end('<html>warning</html>');
      }
      const data = await readFile(join(root, path));
      res.writeHead(200, { 'Content-Type': types[extname(path)] || 'application/octet-stream' }).end(data);
    } catch {
      res.writeHead(404).end();
    }
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const origin = 'http://127.0.0.1:' + server.address().port;
  const browser = await engine.launch();
  try {
    const context = await browser.newContext({ viewport: { width: 390, height: 844 } });
    let page = await context.newPage();
    const version = () => page.getByTestId('build-version').innerText();
    const records = (seed = false) => page.evaluate(seed => new Promise((resolve, reject) => {
      const req = indexedDB.open('drscreen_offline_db');
      req.onerror = () => reject(req.error);
      req.onsuccess = () => {
        const db = req.result;
        const tx = db.transaction('screenings', seed ? 'readwrite' : 'readonly');
        const store = tx.objectStore('screenings');
        if (seed) {
          for (const syncStatus of ['pending', 'synced']) {
            store.add({ clientId: syncStatus, patientCode: 'TEST-' + syncStatus,
              grade: 0, confidence: 1, eye: 'OD', createdAt: new Date().toISOString(), syncStatus });
          }
        }
        const all = store.getAll();
        tx.oncomplete = () => { db.close(); resolve(all.result); };
        tx.onabort = () => reject(tx.error);
      };
    }), seed);

    await page.goto(origin);
    await page.waitForFunction(() => !!navigator.serviceWorker.controller);
    await page.getByText('Model Ready', { exact: true }).waitFor();
    await page.getByText('Settings', { exact: true }).click();
    const before = isLegacy ? null : await version();
    await page.getByText('தமிழ் (TA)').click();
    const prefs = () => page.evaluate(() => localStorage.getItem('drscreen_prefs_v1'));
    const saved = await prefs();
    assert.equal(JSON.parse(saved).language, 'ta');
    const expected = await records(true);
    root = latest;
    if (isLegacy) {
      // The old page has no update UI. Exercise the normal browser update
      // check, then close its last controlled window for natural activation.
      await page.evaluate(async () => { await (await navigator.serviceWorker.ready).update(); });
      await page.waitForFunction(async () => !!(await navigator.serviceWorker.ready).waiting);
      await page.close();
      page = await context.newPage();
      await page.goto(origin);
    } else {
      rejectBundle = true;
      await page.evaluate(async () => {
        const reg = await navigator.serviceWorker.ready;
        await new Promise(resolve => {
          reg.addEventListener('updatefound', () => {
            const worker = reg.installing;
            worker.addEventListener('statechange', () => {
              if (worker.state === 'redundant') resolve();
            });
          }, { once: true });
          window.dispatchEvent(new Event('pageshow'));
        });
      });
      assert.equal(await version(), before);
      assert.equal(await page.evaluate(async () => !!(await navigator.serviceWorker.ready).waiting), false);
      rejectBundle = false;
      await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
      await page.getByText('புதிய பதிப்பு கிடைக்கிறது').waitFor();
      assert.equal(await version(), before);
      await page.getByText('English (EN)').click();
      await page.getByText('Update Available').waitFor();
      await page.getByText('தமிழ் (TA)').click();
      await Promise.all([
        page.waitForEvent('load'),
        page.getByRole('button', { name: 'இப்போது புதுப்பிக்கவும்' }).click(),
      ]);
    }
    await page.getByText('அமைப்புகள்', { exact: true }).click();
    const after = await version();
    assert.notEqual(after, before);
    const html = await readFile(join(latest, 'index.html'), 'utf8');
    assert(html.includes(await page.locator('script[type=module]').getAttribute('src')));
    assert.equal(await prefs(), saved);
    assert.deepEqual(await records(), expected);
    await context.setOffline(true);
    await page.reload();
    await page.getByText('மாதிரி தயார்', { exact: true }).waitFor();
    await page.getByText('வரலாறு', { exact: true }).click();
    for (const row of expected) await page.getByText(row.patientCode, { exact: true }).waitFor();
    assert.deepEqual(await records(), expected);
    assert.equal(await prefs(), saved);
    console.log(engine.name(), before ?? 'legacy', '->', after, 'passed');
  } finally {
    await browser.close();
    server.close();
  }
}

for (const engine of [chromium, webkit]) {
  if (legacy) await run(engine, legacy, true);
  await run(engine, previous, false);
}
