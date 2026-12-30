# DRScreen mobile validation and physical device checklist

Gallery uploads test software functionality only. Camera performance and clinical validity remain unverified. Keep identifiers, individual results, images, subscriptions and credentials out of this document.

## Phase 2 checkpoint

**Physical iPhone results reported by the tester**

| Check | Result |
| --- | --- |
| Home Screen installation, model readiness and online inference | Passed |
| Airplane Mode inference, Grad-CAM and local screening history | Passed |
| Synchronization after reconnecting and PDF download | Passed |
| English to Tamil switching in Chrome through HTTPS | Passed |
| Installed Home Screen app | Passed. Tamil persisted after closing and reopening the installed PWA offline. |
| Web Push permission and subscription | Passed on the physical iPhone. |
| Test notification delivery and tap behavior | Passed on the physical iPhone. The tester received the test notification and confirmed tap behavior. |

## Settings build visibility fix — `20261230T052743Z`

**Physical iPhone observation** — the tester could not see the build version in the installed PWA. The exact installed version and cache state were unavailable for inspection.

**Reproduction and fix** — on build `20261230T052139Z` the version existed in Settings, but the bottom tabs shared the document scroll position. After scrolling to the bottom of Screen and tapping Settings in Tamil at 375 × 667, the version started 143.5 CSS pixels above the viewport in WebKit and 159.5 above it in Chromium. Tapping Settings again did not return to the top. A stale bundle was unnecessary to reproduce the issue. Settings now returns to the top on every tap and highlights the running build directly below the heading in both languages.

**Verified on desktop and through HTTPS**

- TypeScript passed, Vitest passed 13/13, and the production build generated 11 precache entries. Playwright passed 8/8, including English and Tamil version visibility after scrolling, repeated Settings taps and an offline reload. The test checks that the sticky header does not cover the version.
- Four isolated upgrades passed from `20261229T183706Z` and `20261230T052139Z` to `20261230T052743Z` in Chromium and WebKit. Invalid downloads were rejected. Both synthetic screening records (pending and synced) and Tamil preferences survived activation and offline reload.
- A fresh WebKit session on the existing HTTPS origin showed both languages' update controls on `20261230T052139Z`. Tapping the Tamil update button activated `20261230T052743Z`. The version was visible after tapping Settings again and the app reopened offline in Tamil with the model ready. Public HTML, JS, CSS, manifest and worker matched the local release. The server reported push enabled. The public push key and model assets were unchanged.

**Physical iPhone retest pending** — follow the procedure below with target version `20261230T052743Z`. On older builds, swipe down within Settings to return to the top manually. On the corrected build, scroll to the bottom, tap Settings again, and check the highlighted version in English and Tamil. Restore your preferred language. Verify history, pending or newly synced records, offline reopening and TEST delivery without registering again. A desktop profile cannot verify the phone's subscription.

## Earlier version-only update test

The physical results above precede this deployment. The following version pair describes the earlier test, not the current target.

- Previous build `20261229T183706Z` → new build `20261230T052139Z`. The JavaScript matched after substituting the version. The public push key, manifest, model files and runtime assets were unchanged. The existing HTTPS origin and service worker registration path were retained.
- Isolated Chromium and WebKit upgrade tests passed. A deliberately invalid download left the old build active. A valid retry displayed the update prompt. Both synthetic records (pending and synced) and the saved Tamil preference matched before and after activation and offline reload.
- A fresh WebKit session loaded the previous build through the live tunnel before deployment. A simulated foreground event triggered the Tamil prompt. The English prompt and button were also visible. The Tamil update button activated the new build, which reopened offline in Tamil with the model ready. This session did not use the iPhone subscription.

## Test on the installed iPhone PWA

1. Finish active work. Open the existing Home Screen icon, preferably offline first. Note the version under **Settings → Build version** or **அமைப்புகள் → செயலி பதிப்பு**, the language, history count, and pending count. Keep identifiers private.
2. If still on the old build, keep the app open and reconnect. If already online, briefly switch apps and return without swiping DRScreen away. Wait for **Update Available** or **புதிய பதிப்பு கிடைக்கிறது**. Reconnection may also sync pending records. Verify they remain in history.
3. Confirm the previous version is still visible before tapping **Update Now** or **இப்போது புதுப்பிக்கவும்** once. After reload, verify the new version and **Model Ready**. If the new version was already active, note automatic activation and leave the manual prompt test unverified. A waiting worker can activate after all windows close.
4. Verify language and history. While online, use **Send Test Notification** or **சோதனை அறிவிப்பை அனுப்பவும்** without enabling push again. Confirm receipt and tap behavior. Record any missing button or permission prompt before troubleshooting. This test creates no screening.
5. Enable Airplane Mode with Wi-Fi off, close and reopen the installed app, then verify the new build, Tamil, history and model readiness. Restore connectivity. Never uninstall or clear storage to force an update.

**Automated and desktop verification**

- Build `20261229T183706Z` passed TypeScript and the production build. Workbox precached 11 entries (20,915.12 KiB). The public HTML, JavaScript and worker matched the local build. FastAPI on port 8000, the preview on 4174 and the existing HTTPS proxy reported healthy with `push_enabled: true`.
- Vitest passed 13/13, pytest passed 5/5 and Playwright passed 6/6. Tests covered language persistence, mobile layout, offline reload, synthetic alerts, sync, reports and PDF export. A fresh public WebKit session reached model readiness in Tamil offline.
- Four earlier Chromium and WebKit upgrade scenarios passed. The prior release activated after the last window closed. The new prompt handled a failed download and a subsequent successful update. Synthetic pending and synced history and Tamil settings survived offline reload.
- Explicitly synthetic grades 0 and 1 produced no alerts. Grades 2–4 produced one clinic alert per new sync, with no duplicates on repeat sync. The isolated database test checked subscription storage, device matching and rate limiting. Provider HTTP responses were simulated for this suite.
- A disposable Chrome profile registered with an isolated FastAPI database. The live provider accepted the fixed TEST message and a minimal worker received it. Separately, the production worker handled an injected TEST push and Chrome resolved `showNotification` without creating any screening. A persistent desktop Chrome profile failed to cache the full app during the live test. The subsequent physical iPhone delivery result is recorded above.

## Initial iPhone setup and regression checklist

1. With internet access, open the existing DRScreen Home Screen icon on iOS 16.4 or later. Keep the same HTTPS origin. Do not uninstall, clear storage, reset caches or clear the local database.
2. Finish any active screening. Tap **Update Now** if offered. For the legacy release, close all DRScreen windows after the download and reopen the installed app. Check **Settings → Build version** against the checkpoint above or the latest deployed build.
3. Select **தமிழ் (TA)** inside the installed app. Check **அமைப்புகள்**, **வரலாறு** and **பரிசோதனை**. Verify existing history, saved report text and pending status. In Airplane Mode reopen the app and verify the model loads and Tamil persists. Reconnect and confirm pending items sync without duplicates. Switch to English for the following labels if needed.
4. In Settings leave **Backend Base URL** blank for the same-origin proxy. Confirm the intended clinic ID, tap **Save & Check /health**, and verify **Push: enabled**. This checks server configuration only.
5. Tap **Enable Web Push Notifications** inside the installed app and select **Allow**. Wait for confirmation of clinic registration. If denied, allow notifications for DRScreen in iPhone Settings → Notifications, then retry. Check Focus settings if alerts are hidden.
6. Tap **Send Test Notification** once. Look for **DRScreen — TEST** in Notification Center. Provider acceptance and visible delivery are separate observations. Tap the notification to return to DRScreen. Verify history is unchanged. No sample screening is required. Wait at least 30 seconds between tests.
7. Record device and iOS version, app build, permission outcome, subscription confirmation, provider acceptance, observed delivery and tap behavior separately. Do not paste subscription URLs, credentials or patient information.

**Remaining work** includes the physical version-only update check, Android validation, image parity and memory measurements below. Review clinic authorization before use with real data. The test endpoint targets one subscription and replaces the earlier unrestricted manual notification route.

## Earlier language verification

The physical iPhone tester confirmed online inference, Airplane Mode inference, backend synchronization, PDF download and Home Screen installation. Selecting Tamil left the UI in English on that build. The preference was saved and used for reports, but the screens rendered fixed English text. Both UI languages now ship in the cached application bundle and use the existing preference.

| Final local check | Verified result |
| --- | --- |
| TypeScript and Vitest | `npm run typecheck` passed and `npm test` passed 10/10 |
| Production build | `npm run build` passed, 12 precache entries (20,917.88 KiB) |
| Language switching at 360 × 800 | Chromium and WebKit passed 2/2. Settings changed immediately, History and capture displayed Tamil, Tamil persisted through online and offline reloads, and English persisted after switching back offline. No page-width overflow on the three tested Tamil screens. |
| Chromium mobile regression | 3/3 passed, covering 360 × 800 and 412 × 915 layouts, model readiness, manifest, touch targets and offline reload |

The usual Playwright preview startup timed out. All five browser tests passed in 7.1 seconds using a dedicated local Vite production preview with fresh browser contexts. No existing device data was used.

**Physical follow-up** — the tester subsequently confirmed Tamil persistence offline and notification delivery. Separate review of report wording and switching back to English offline remains pending.

## 0. Earlier Automated Pre-Flight Verification (Desktop / Build)

| Check | Result | Details |
| :--- | :--- | :--- |
| **TypeScript (`tsc --noEmit`)** | **Passed** | 0 errors |
| **Vitest (`vitest run`)** | **Passed** | 10/10 tests passed (`src/ml/ml.test.ts`) |
| **Production Build (`vite build`)** | **Passed** | `dist/sw.js` precached **12 unique entries (20,900.83 KiB)**, **0 duplicates** (was 51 entries, 134.24 MiB) |
| **Backend `pytest`** | **Stopped / Pending** | Two stale `pytest` processes (started `18:54:25`) were stopped; backend not deployed |
| **Playwright Mobile E2E (Chromium)** | **Passed (3/3)** | `360x800`, `412x915` layout/touch/manifest/model-ready + offline reload (`8.1s`) |
| **Chromium Fresh-Context Checks** | **Passed** | Localhost `1,976 ms` (`offline 516 ms`); ngrok HTTPS `11,529 ms` to Model Ready (`offline 393 ms`); error+Retry passed; 0 console/page errors; 0 `text/html` asset fallbacks |
| **WebKit Fresh-Context Checks** | **Passed** | Localhost `1,889 ms` (`offline 1,195 ms`); ngrok HTTPS `15,760 ms` to Model Ready (`offline 1,021 ms`); error+Retry passed; 0 console/page errors; 0 `text/html` asset fallbacks |
| **Real-Image Inference & Parity** | **Untested** | No raw retinal fundus test images in workspace (`ml/results/` contains plot figures only); inference parity not claimed |
| **1280px Downscaling Parity** | **Untested** | Original APTOS fold 0 images unavailable in workspace; parity not claimed |

### 0.1 Root Causes & Fixes Applied (2026-12-29)

**Root causes identified:**
1. **Service Worker precache bloat & duplicates:** `includeAssets: ['icons/*.png', 'models/*', 'ort/*']` in `pwa/vite.config.ts` bypassed `globIgnores` and duplicated assets already matched by `globPatterns` / manifest icons. Real browser loads over ngrok saturated the tunnel downloading unused `asyncify.wasm` (27.42 MiB), `jsep.wasm` (28.15 MiB), `jspi.wasm` (17.09 MiB), and extra ORT JS bundles (`ort.all*.mjs`, `ort.webgl*.mjs`, `ort.mjs`, etc.), taking **63.9 s – 138.8 s** per large WASM file.
2. **Misleading banner while loading:** `pwa/src/pages/ScreenCapture.tsx` rendered `"Phase 1 ONNX Model Bundle Missing"` whenever `!modelStatus.ready`, even while `modelStatus.loading` was `true`. `pwa/src/pages/Settings.tsx` likewise displayed `Missing Bundle` while loading.
3. **ngrok free-tier browser-warning interstitial (`ERR_NGROK_6024`):** First-time browser visits without ngrok's same-origin cookie or `ngrok-skip-browser-warning` header receive HTTP `200`, `2,792` bytes `text/html` for every path (including `.onnx`, `.json`, `.wasm`, `.mjs`). After clicking **Visit Site**, ngrok sets its same-origin cookie and all subsequent asset and Service Worker (`credentials: 'same-origin'`) requests receive the real binary/JSON assets.
4. **Redundant background processes:** A duplicate `vite preview --port 4174 --host` process (PIDs `27292`/`30424`) and two stale `pytest` processes (PIDs `5660`/`24560`) were running alongside the active preview server (`127.0.0.1:4174`, PIDs `27932`/`6276`) and ngrok tunnel (`PID 6264`, forwarding to `http://localhost:4174`).

**Fixes applied:**
- Removed `includeAssets` and set `includeManifestIcons: false` in `pwa/vite.config.ts`; tightened `globIgnores` to exclude unused ORT bundles while retaining `ort-wasm-simd-threaded.{mjs,wasm}` and all three model bundle files (`drscreen_student_fp16.onnx`, `head_weights.json`, `model_metadata.json`).
- Updated `pwa/src/pages/ScreenCapture.tsx` to show a `"Loading Offline Model…"` status card while `modelStatus.loading && !modelStatus.ready` and reserve `"Phase 1 ONNX Model Bundle Missing"` strictly for actual failures (`!modelStatus.ready && !modelStatus.loading`). Updated `pwa/src/pages/Settings.tsx` status pill to show `Loading…` during load. Existing error details and Retry buttons remain intact.
- Stopped the duplicate `vite preview` and stale `pytest` processes. Kept the single `vite preview --host 127.0.0.1 --port 4174 --strictPort` server and existing ngrok tunnel (`<HTTPS_ORIGIN>`) running.

**Measured precache manifest (Before vs. After):**

| Metric | Before | After | Change |
| :--- | ---: | ---: | ---: |
| Total `sw.js` precache entries | 51 | **12** | −39 (−76.5%) |
| Unique entries | 38 | **12** | −26 (−68.4%) |
| Duplicate entries | 13 | **0** | −13 (−100%) |
| Total precached bytes (incl. duplicates) | 140,758,988 B (134.24 MiB) | **21,403,147 B (20.41 MiB)** | −119,355,841 B (−84.8%) |
| Unique precached bytes | 115,538,583 B (110.19 MiB) | **21,403,147 B (20.41 MiB)** | −94,135,436 B (−81.5%) |

**Retained precache entries (12 unique, 0 duplicates):**
`index.html`, `manifest.webmanifest`, `assets/index-*.js`, `assets/index-*.css`, `assets/workbox-window.prod.es5-*.js`, `icons/icon-192.png`, `icons/icon-512.png`, `models/drscreen_student_fp16.onnx` (5.71 MiB), `models/head_weights.json` (0.10 MiB), `models/model_metadata.json`, `ort/ort-wasm-simd-threaded.mjs`, `ort/ort-wasm-simd-threaded.wasm` (14.16 MiB).

**Public HTTPS testing note (iPhone / Android):**
When opening `<HTTPS_ORIGIN>` for the first time in Safari/Chrome (or Incognito/Private), tap **Visit Site** on the ngrok warning page once. Verified in both Chromium and WebKit that after clicking **Visit Site**, all model, JSON, MJS, WASM, and Service Worker precache requests receive HTTP `200` real assets with zero `text/html` responses and reach **Model Ready**.



### 0.2 Mobile Backend Synchronization Fix & Verification (2026-12-29)

**Physical iPhone results recorded so far:**
- **Model Ready via ngrok HTTPS (`<HTTPS_ORIGIN>`):** Passed (user-reported)
- **Online inference** passed (user-reported).
- **Airplane Mode offline inference** passed (user-reported).
- **Grad-CAM & local history storage:** Working (user-reported)
- **Mobile backend synchronization, PDF download and Home Screen installation:** Passed (user-reported)

**Root causes why both records stayed `Pending`:**
1. **No FastAPI backend running:** `http://127.0.0.1:8000/health` returned `curl: (7) Failed to connect to 127.0.0.1:8000`.
2. **Wrong mobile default API URL:** `pwa/src/services/platform.ts` defaulted `apiBaseUrl` to `http://localhost:8000` when `VITE_API_BASE_URL` was unset. On an iPhone visiting an `https://` ngrok origin, `http://localhost:8000` points at the phone itself and is blocked as insecure mixed content.
3. **No same-origin API proxy:** Requests to `/health` and `/api/...` on `127.0.0.1:4174` and `<HTTPS_ORIGIN>` returned SPA `index.html` (`200 text/html`) because `vite.config.ts` had no `preview.proxy` (or `server.proxy`).
4. **CORS defaults missing port `4174`:** `backend/app/config.py` only listed ports `5173` and `4173`.
5. **Concurrent sync race edge case:** Triggering automatic `online` sync and tapping **Sync All Now** together could fire overlapping `POST /api/v1/screenings/sync` requests with the same `client_id`.

**Fixes applied (preserving existing public HTTPS URL & iPhone IndexedDB records):**
- Configured same-origin proxies in `pwa/vite.config.ts` (`server.proxy` and `preview.proxy`) forwarding `/api` and `/health` → `http://127.0.0.1:8000` (`changeOrigin: true`). FastAPI remains bound to `127.0.0.1:8000` (not directly exposed publicly).
- Updated `pwa/src/sw.ts` with explicit `NetworkOnly` routes for `/api/*` (`GET` & `POST`) and `/health` (`GET`), and added `/^\/health$/` to the `NavigationRoute` denylist. Precache manifest remains **12 unique entries (20.41 MiB), 0 duplicates**.
- Updated `pwa/src/services/platform.ts` to default `VITE_API_BASE_URL` to `''` (same-origin) and automatically normalize legacy saved `http://localhost:8000` / `http://127.0.0.1:8000` values to `''` on `https:` origins — **without clearing `localStorage` or IndexedDB**.
- Added an in-flight guard (`syncAllInFlight`) in `pwa/src/services/syncClient.ts` and `IntegrityError` rollback/refetch handling in `backend/app/routers/screenings.py` (unique `client_id` upsert prevents duplicates on sequential or concurrent retries).
- Updated `pwa/src/pages/Settings.tsx` input placeholder to `Same-origin proxy (default)` and added port `4174` origins to `backend/app/config.py`.
- Started FastAPI (`uvicorn app.main:app --host 127.0.0.1 --port 8000`) and restarted the single `vite preview --host 127.0.0.1 --port 4174 --strictPort` server; kept the existing ngrok tunnel untouched.

**Automated verification results (synthetic demo records only):**

| Check | Result | Details |
| :--- | :--- | :--- |
| **TypeScript / Vitest / Build** | **Passed** | 0 TS errors; `10/10` unit tests; `dist/sw.js` 12 unique entries (`20,901.05 KiB`), 0 duplicates |
| **Health Endpoint** | **Passed** | `200 application/json` (`rag_provider: template_fallback`, `push_enabled: false`) on `:8000`, `:4174`, and `<HTTPS_ORIGIN>/health` |
| **Sync Idempotency & Concurrency** | **Passed** | Initial + sequential repeat + 2 concurrent POSTs for same `client_id` all returned `200` with identical `screening_id`; strictly **1** DB row |
| **PDF Report Export** | **Passed** | `GET /api/v1/reports/{id}/pdf` returned `200 application/pdf` (`3,733` B, `%PDF` header) |
| **Chromium (ngrok HTTPS, fresh ctx)** | **Passed** | Legacy `localhost:8000` migrated to `""`; `/health` connected; synthetic IndexedDB record synced (`1 pending → 0 pending`); repeat sync showed `"All screenings are already synced."`; 1 DB row; 12 SW cache entries, 0 `/api/` or `/health` cached; offline reload preserved `Synced`; 0 console/page errors |
| **WebKit (ngrok HTTPS, fresh ctx)** | **Passed** | Same full flow passed in `16s`; 1 DB row; 12 SW cache entries, 0 `/api/` or `/health` cached; offline reload preserved `Synced`; 0 console/page errors |
| **Physical iPhone Sync** | **Passed** | Confirmed by the physical iPhone tester |

> [!WARNING]
> **Do NOT clear Safari site data / browser storage on your iPhone.** That would delete your existing local IndexedDB records.

**Physical iPhone synchronization test instructions:**
1. Confirm your iPhone is online (Wi-Fi or mobile data enabled).
2. Open the existing DRScreen tab/PWA at `<HTTPS_ORIGIN>` and **refresh the page once** (do **not** clear site data). If Safari shows the ngrok interstitial, tap **Visit Site**.
3. Wait a few seconds so the updated Service Worker activates and the header shows **Model Ready** and **Online**.
4. Open the **Settings** tab and tap **Save & Check /health**. Confirm the **Backend Base URL** field is blank (same-origin proxy) and the badge reports:
   `Connected` with push enabled on the current build.
5. Open the **History** tab and confirm both existing records are still present.
6. Tap **Sync All Now**. Expected: both records change from **Pending** to **Synced** (`0 pending sync`).
7. Tap **Sync All Now** a second time. Expected: message shows **`All screenings are already synced.`** with no duplicates.
8. *(Optional)* Tap **PDF** on a synced record to verify report download over HTTPS.
9. Turn **Airplane Mode** ON, close & reopen the PWA, and verify both records remain in **History** as **Synced** and the app reaches **Model Ready** offline.



## 1. Device & Environment Information

| Field | Recorded Value |
| :--- | :--- |
| **Phone Model** | |
| **Android / iOS Version** | |
| **Browser Version** | |
| **HTTPS Preview URL** | `<HTTPS_ORIGIN>` (forwards to `http://localhost:4174`) |
| **Backend Sync URL** | Same origin via the preview proxy |
| **Test Date** | |



## 2. First Load, Installation & Offline Readiness

### Instructions
1. Open Chrome on your Android phone.
2. Use a separate empty test profile for cold-cache timing. Preserve existing app data.
3. Navigate to the HTTPS preview URL and measure the **first load time** until the app is interactive.
4. Tap Chrome's **Install app** / **Add to Home screen** prompt to install the PWA.
5. Open the installed PWA from the home screen.

### Results

| Check | Expected | Actual / Recorded | Status (Pass/Fail) |
| :--- | :--- | :--- | :--- |
| **First Load Time (cold cache)** | App loads & becomes interactive | ___ s | |
| **PWA Installation via Chrome** | Installs cleanly to home screen | | |
| **Model & WASM Asset Load** | FP16 ONNX model loads without errors | | |



## 3. Gallery Upload & 10-Image Test Pack Validation

### Instructions
1. Ensure your private test pack (10 APTOS fold 0 test images across Grades 0–4) is saved to your phone's Gallery/Downloads.
2. In the installed DRScreen PWA, tap **Upload / Gallery** and run inference on each of the 10 test images.
3. Record the predicted grade, confidence, referral flag, and mobile inference time (ms), then compare against `expected_results.csv` (Python reference).

### Results

| # | Image ID | Ground Truth | Python Pred | Mobile Pred | Python Conf | Mobile Conf | Python Referral | Mobile Referral | Mobile Time (ms) | Match? |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | | | | | | | | | | |
| 2 | | | | | | | | | | |
| 3 | | | | | | | | | | |
| 4 | | | | | | | | | | |
| 5 | | | | | | | | | | |
| 6 | | | | | | | | | | |
| 7 | | | | | | | | | | |
| 8 | | | | | | | | | | |
| 9 | | | | | | | | | | |
| 10 | | | | | | | | | | |



## 4. Separate Near-Tie Image Validation

### Instructions
1. Upload the private near-tie sample from your phone's Gallery.
2. Record the predicted grade, class probabilities (if shown), confidence, referral flag, and inference time.
3. Compare against the Python reference in `expected_results.csv`.

### Results

| Image ID | Python Pred | Mobile Pred | Python Conf | Mobile Conf | Python Referral | Mobile Referral | Mobile Time (ms) | Notes |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| the private near-tie sample | | | | | | | | |



## 5. Offline Inference Test (Airplane Mode)

### Instructions
1. Enable **Airplane Mode** on your Android phone (verify Wi-Fi and Mobile Data are both off).
2. **Fully close** the DRScreen PWA (swipe away from recent apps).
3. **Reopen** the DRScreen PWA from the home screen.
4. Run inference on **3 images** from your Gallery.

### Results

| # | Image ID | App Reopened Offline? | Inference Succeeded? | Mobile Pred | Mobile Time (ms) | Notes |
| :-: | :--- | :-: | :-: | :-: | :-: | :--- |
| 1 | | | | | | |
| 2 | | | | | | |
| 3 | | | | | | |



## 6. Feature Verification (Grad-CAM, Reports, History, Sync)

### Instructions
1. **Grad-CAM Heatmap:** Toggle/view the Grad-CAM overlay on a positive/referable image and verify it renders over the retinal image.
2. **English & Tamil Reports:** Switch language / generate both English and Tamil screening reports and verify text rendering and completeness.
3. **Saved Screening History:** Navigate to History and confirm the completed screenings are persisted locally (IndexedDB/Dexie) after closing and reopening the app.
4. **Backend Synchronization:** If an HTTPS FastAPI backend is deployed later, reconnect to the internet and verify sync. *(Currently unavailable — FastAPI is not deployed.)*

### Results

| Feature | Expected Behavior | Actual / Recorded | Status (Pass/Fail) |
| :--- | :--- | :--- | :--- |
| **Grad-CAM Heatmap** | Renders accurately over fundus image | | |
| **English Report** | Displays complete English report | | |
| **Tamil Report** | Displays complete Tamil report (no garbled text) | | |
| **Saved Screening History** | Persists across app restarts | | |
| **Backend Synchronization** | *N/A — FastAPI backend not deployed* | N/A | N/A |



## 7. Memory Usage & Performance (`chrome://inspect`)

### Instructions
1. Enable **USB Debugging** on your Android phone and connect it to your PC.
2. Open `chrome://inspect/#devices` on your PC Chrome browser.
3. Inspect the DRScreen PWA tab, open **Performance / Memory** (or DevTools Memory tab), and record heap/memory usage during idle and during ONNX inference.

### Results

| State | JS Heap / Memory Usage | Notes |
| :--- | :--- | :--- |
| **Idle (after load)** | ___ MB | |
| **During ONNX Inference** | ___ MB | |
| **After 10+ Inferences** | ___ MB | |



## 8. Errors, Failures, Limitations & Observations

Record any console errors, UI glitches, slowdowns, or unexpected behavior observed during testing:
