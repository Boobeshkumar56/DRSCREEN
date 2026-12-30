# Verification transcript

Source base `f37e9b971019bb756633e116baca1d2439ae5aca` plus existing local PWA changes. All five requested checks completed successfully. This run used an isolated build and a fresh profile. It did not redeploy, change the live demo, train a model or evaluate any patient images. Test-only paths are relative to the repository root. Machine-specific absolute prefixes were shortened to `<repo>` and `<venv>`. Terminal colors and stream redirection are omitted. The backend emits one deprecation warning. Playwright emits a color-setting warning.

## Environment

Node.js 24.10.0, npm 11.6.1 and Python 3.12.10. The installed backend packages reported by `importlib.metadata.version` follow. The requirement ranges are in `backend/requirements.txt:1–12`.

```text
fastapi 0.170.2 | uvicorn 0.58.0 | sqlalchemy 2.1.10 | aiosqlite 0.22.1
pydantic-settings 2.16.4 | openai 1.109.1 | reportlab 4.5.1
pywebpush 2.5.0 | python-multipart 0.0.37 | pytest 8.4.2 | httpx 0.29.0
```

PowerShell set `$work` to the absolute path of `pwa/node_modules/.cache/paper-verification-1798609404069`. TEMP, TMP and the npm cache were directed there, Python bytecode writing was disabled, UTF-8 enabled, and NO_COLOR set. `$py` denotes the installed backend Python executable. The test module redirects the database to a temporary SQLite file and disables live providers (`backend/tests/test_api.py:1–23`).

## Frontend unit tests · pwa/

```text
npm.cmd test
> drscreen-pwa@1.0.0 test
> vitest run


 RUN  v2.1.9 <repo>/pwa

 ✓ src/services/pushClient.test.ts (3 tests) 8ms
 ✓ src/ml/ml.test.ts (10 tests) 2372ms
   ✓ preprocess > outputs exact NCHW Float32Array(150528) and normalized values 1440ms
   ✓ gradcam > computes ReLU max-normalized 7x7 CAM and upscales into [0, 1] 902ms

 Test Files  2 passed (2)
      Tests  13 passed (13)
   Start at  11:13:29
   Duration  8.35s (transform 220ms, setup 0ms, collect 304ms, tests 2.38s, environment 5.82s, prepare 4.38s)
Exit code 0
```

## Backend integration · backend/

```text
& $py -m pytest -q -p no:cacheprovider --tb=short
.....                                                                    [100%]
============================== warnings summary ===============================
<venv>/Lib/site-packages/fastapi/testclient.py:1
  <venv>/Lib/site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
    from starlette.testclient import TestClient as TestClient  # noqa

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
5 passed, 1 warning in 2.68s
Exit code 0
```

The push test intercepts HTTP transport after signing and encryption. It cannot establish live delivery. The screening fixtures are isolated synthetic data.

## TypeScript · pwa/

```text
npm.cmd run typecheck
> drscreen-pwa@1.0.0 typecheck
> tsc --noEmit
Exit code 0
```

## Production build · pwa/

```text
npm.cmd run build -- --outDir "$work/build"
> drscreen-pwa@1.0.0 build
> node scripts/copy-ort.mjs && tsc -b && vite build --outDir <repo>\pwa\node_modules\.cache\paper-verification-1798609404069/build

[copy-ort] Copied 26 runtime file(s) to public/ort/.
vite v6.4.6 building for production...
transforming...
✓ 1593 modules transformed.
rendering chunks...
computing gzip size...
node_modules/.cache/paper-verification-1798609404069/build/manifest.webmanifest         0.70 kB
node_modules/.cache/paper-verification-1798609404069/build/index.html                   0.85 kB │ gzip:   0.47 kB
node_modules/.cache/paper-verification-1798609404069/build/assets/index-BepBknxs.css   21.67 kB │ gzip:   4.75 kB
node_modules/.cache/paper-verification-1798609404069/build/assets/index-DFf1SGH3.js   405.64 kB │ gzip: 125.84 kB
✓ built in 6.44s

PWA v0.21.2
Building src/sw.ts service worker ("es" format)...
vite v6.4.6 building for production...
transforming...
✓ 79 modules transformed.
rendering chunks...
computing gzip size...
node_modules/.cache/paper-verification-1798609404069/build/sw.mjs  18.85 kB │ gzip: 6.33 kB
✓ built in 3.31s

PWA v0.21.2
mode      injectManifest
format:   es
precache  11 entries (20915.54 KiB)
files generated
  node_modules/.cache/paper-verification-1798609404069/build/sw.js
Exit code 0
```

## Chromium mobile and offline · pwa/

```text
node "$work/verify.mjs"
Running 3 tests using 1 worker

(node:15348) Warning: The 'NO_COLOR' env is ignored due to the 'FORCE_COLOR' env being set.
(Use `node --trace-warnings ...` to show where the warning was created)
  ok 1 tests\mobile-e2e.spec.ts:12:5 › Mobile viewport 360x800 › layout, touch targets, manifest icons, and model ready (1.4s)
  ok 2 tests\mobile-e2e.spec.ts:12:5 › Mobile viewport 412x915 › layout, touch targets, manifest icons, and model ready (1.2s)
  ok 3 tests\mobile-e2e.spec.ts:51:1 › offline cold-start reload and service worker caching (1.5s)

  3 passed (5.9s)
Playwright exit 0
Chromium 161.0.8219.4
Build 20261230T054348Z
Cache bodies (URL path and decoded bytes) [
  [ '/index.html', 851 ],
  [ '/ort/ort-wasm-simd-threaded.wasm', 14848852 ],
  [ '/ort/ort-wasm-simd-threaded.mjs', 24738 ],
  [ '/models/model_metadata.json', 604 ],
  [ '/models/head_weights.json', 107019 ],
  [ '/models/drscreen_student_fp16.onnx', 5991308 ],
  [ '/icons/icon-512.png', 12764 ],
  [ '/icons/icon-192.png', 4064 ],
  [ '/assets/index-DFf1SGH3.js', 405635 ],
  [ '/assets/index-BepBknxs.css', 21673 ],
  [ '/manifest.webmanifest', 699 ]
]
Exit code 0
```

The local wrapper started Vite preview on loopback port 4197 using the isolated build, with no clinical API requests. It ran the existing `pwa/tests/mobile-e2e.spec.ts:1–68` via the Playwright CLI with one worker and a local configuration, captured blank-state screenshots, reported actual Cache Storage response body lengths and closed the browser and server. The two layout cases use phone-sized viewports. The offline case waits for a controller, disables networking and reloads, then checks Model Ready. No new physical phone test was run.

For reproduction, the wrapper and configuration used are included below. Save both in a fresh subdirectory of `pwa/node_modules/.cache`, set `$work` to its absolute path, create a separate output location for screenshots, and use the build command above. The Tamil Settings screenshot in this package was recaptured from the same build after 900 ms to allow the color transition to finish.

```js
import {preview} from 'vite';
import {chromium} from '@playwright/test';
import {spawn} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {join} from 'node:path';
const root=fileURLToPath(new URL('.',import.meta.url));
const url='http://127.0.0.1:4197';
const server=await preview({build:{outDir:join(root,'build')},preview:{host:'127.0.0.1',port:4197,strictPort:true,proxy:{}}});
try {
 const exit=await new Promise(resolve=>spawn(process.execPath,['node_modules/@playwright/test/cli.js','test','--config='+join(root,'mobile.cjs'),'--reporter=list','--output='+join(root,'playwright-results'),'--workers=1'],{stdio:'inherit'}).on('exit',resolve));
 console.log('Playwright exit',exit);
 process.exitCode=exit;
 const b=await chromium.launch();
 try {
 console.log('Chromium',b.version());
 const ctx=await b.newContext({viewport:{width:390,height:844},deviceScaleFactor:2,isMobile:true,hasTouch:true});
 const p=await ctx.newPage();await p.goto(url);
 await p.getByText('Model Ready',{exact:true}).waitFor();
 await p.waitForFunction(()=>!!navigator.serviceWorker.controller);
 const take=async name=>{await p.evaluate(()=>document.fonts.ready);await p.screenshot({path:'../paper_package/screenshots/'+name+'.png'});};
 for (const input of await p.locator('main input:not([type=file])').all()) if(await input.isEditable()) await input.fill('');
 await p.locator('h1').click();await take('01-intake');
 const nav=p.locator('nav button');
 await nav.last().click();console.log('Build',await p.getByTestId('build-version').innerText());await take('02-settings-en');
 await p.getByText(/\(TA\)/).click();await p.locator('html[lang=ta]').waitFor();await take('03-settings-ta');
 await ctx.setOffline(true);await p.reload();await p.waitForFunction(()=>document.documentElement.lang==='ta'); await nav.nth(1).click();await p.waitForTimeout(900);await take('04-history-offline-ta');
 console.log('Cache bodies (URL path and decoded bytes)',await p.evaluate(async()=>{const a=[];for(const k of await caches.keys()){const cache=await caches.open(k);for(const r of await cache.keys()){a.push([new URL(r.url).pathname,(await (await cache.match(r)).arrayBuffer()).byteLength])}}return a}));
 }finally{await b.close()}
}finally{server.httpServer.close()}
```

`mobile.cjs`

```js
module.exports={testDir:require('path').resolve('tests'),testMatch:/mobile-e2e\.spec\.ts$/,timeout:60000,use:{baseURL:'http://127.0.0.1:4197',browserName:'chromium',headless:true}};
```

## Additional mobile offline check · pwa/

The repository's offline test is separate from the two mobile viewport tests. To verify both conditions in one profile, the following module was also run from PowerShell against the same build. It uses mobile touch emulation, waits for control by a service worker and verifies that networking remains disabled after reload.

```powershell
@'
import {preview} from 'vite';
import {chromium} from 'playwright';
import assert from 'node:assert/strict';
const server=await preview({build:{outDir:process.env.TEMP+'/build'},preview:{host:'127.0.0.1',port:4197,strictPort:true}});
const b=await chromium.launch();
try {
 const c=await b.newContext({viewport:{width:390,height:844},isMobile:true,hasTouch:true});
 const p=await c.newPage();
 await p.goto('http://127.0.0.1:4197/');
 const ready=()=>p.getByText('Model Ready',{exact:true}).waitFor({timeout:30000});
 await ready();
 await p.waitForFunction(()=>!!navigator.serviceWorker.controller);
 console.log('390x844 mobile, touch, online Model Ready, worker controls page');
 await c.setOffline(true);
 await p.reload({waitUntil:'domcontentloaded'});
 await ready();
 assert.equal(await p.evaluate(()=>navigator.onLine),false);
 console.log('Offline reload passed, navigator.onLine=false, Model Ready');
} finally {await b.close();server.httpServer.close();}
'@ | node --input-type=module
```

```text
390x844 mobile, touch, online Model Ready, worker controls page
Offline reload passed, navigator.onLine=false, Model Ready
Exit code 0
```
