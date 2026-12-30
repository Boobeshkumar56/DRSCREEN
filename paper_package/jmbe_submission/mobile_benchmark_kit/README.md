# DRScreen Physical-Device Mobile Benchmarking Kit (Android Chrome & iOS Safari)

> **Policy Notice:** Physical smartphone results (Android Chrome and iOS Safari) are strictly separated from desktop Chromium mobile-emulation benchmarks. **Never substitute desktop DevTools emulation or synthetic estimates for physical device measurements.**

## 1. Kit Contents
- **`benchmark_collector.html`**: Offline-capable single-file recorder that collects device/build metadata, startup & offline restart timings, Track A (10 repeated runs -> auto-computed median & p95), Track B (independent fixed diverse public retinal image pack -> prediction agreement, referral agreement, median & p95), offline report & sync checks, and exports `drscreen_mobile_benchmark_<device>.json`.
- **`mobile_benchmark_reference_pack.json`**: *(Generated from DeepDRiD CC-BY-SA-4.0 and IDRiD CC-BY-4.0 public images)* Fixed reference manifest containing image IDs, license attributions, SHA-256 hashes, expected Quality-Gate outcomes, and Python FP16 ONNX reference predictions (`drscreen_student_fp16.onnx`, `ca00c12c5b235f89...`).

## 2. Metrics Recorded
1. **Device & Build Environment:** Exact smartphone model, processor/SoC, RAM (GB), OS version, exact Chrome/Safari version, launch mode (`installed_pwa` vs `browser_tab`), application build identifier (shown in DRScreen **Settings**), and deployed ONNX model SHA-256 prefix (`ca00c12c5b235f89`).
2. **Cold Model Loading Time (`ms`):** Clean Incognito/Private or fresh profile cold load time from navigation start until **Model Ready** (`drscreen_student_fp16.onnx` + ORT WASM initialized).
3. **Offline Restart Time (`ms`):** Time from cold launch of the installed PWA with **Airplane Mode ON** (Wi-Fi and cellular disabled) until **Model Ready**.
4. **Stage Latencies & Median / p95 (`ms`):**
   - Quality-gate processing time
   - Preprocessing + FP16 ONNX inference latency
   - Zero-backprop CAM generation latency
   - Total end-to-end screening latency
5. **Diagnostic & Triage Agreement:** Quality-gate pass/fail agreement, 5-grade Top-1 prediction agreement, and unified referral agreement against the Python FP16 reference.
6. **Offline Report & Sync Verification:** Deterministic English & Tamil report generation offline, local IndexedDB persistence across cold restart, reconnect upload to FastAPI `/api/v1/screenings/sync`, and duplicate-sync suppression.

## 3. Experimental Protocol (Two Strictly Separated Tracks)
- **Track A — Repeated Timing Runs (Latency Precision):** Select 1 fixed reference fundus image (`IDRiD_028.jpg` or first gradable pack image). After warm model initialization, execute **10 consecutive screenings** without clearing caches. Track A yields **median** and **p95** latency stability.
- **Track B — Independent Fixed Diverse Image Pack (Agreement & Real-World Latency):** Transfer all images in `mobile_benchmark_reference_pack.json` (covering Grades 0–4, borderline near-threshold cases, plus blurry/underexposed/glare/low-FOV quality failures) to the phone's gallery/Files. Evaluate each image **once cleanly**. Report agreement rates and independent-set latency separately from Track A.

## 4. Platform-Specific Step-by-Step Instructions
### A. Android Chrome (with Optional USB Debugging Timing)
1. Deploy DRScreen PWA over HTTPS (`npm run build && npm run preview` via HTTPS proxy/LAN TLS or deployed origin) and confirm **Settings -> Backend Base URL** and **Build Version**.
2. Open a fresh Incognito tab (or secondary Chrome profile without clearing your main clinical history). Open DevTools on desktop via `chrome://inspect/#devices` -> Network/Console/Performance, navigate to the HTTPS origin, and record **Cold Model Loading Time** (until header shows **Model Ready**).
3. Close Incognito, return to normal Chrome, tap **Install app** / **Add to Home screen**, and wait until offline precache finishes (check `Settings -> Model Ready`).
4. Turn on **Airplane Mode** (Wi-Fi & Mobile Data OFF). Swipe DRScreen completely away from Android Recents. Reopen the installed icon and time until **Model Ready** (**Offline Restart Time**).
5. Run **Track A** (10 consecutive gallery uploads of the fixed timing image) and **Track B** (1 run per image across the fixed diverse public image pack). Enter timings/outputs into `benchmark_collector.html` (or use in-app telemetry export if enabled).
6. Verify **CAM Heatmap** toggle, **English** & **Tamil** offline report rendering (`Offline Report Render Time`), and kill/reopen to confirm local Dexie/IndexedDB retention.
7. Turn **Airplane Mode OFF**, return to History, tap **Sync All Now**, record initial sync completion (`Pending -> Synced`), then tap **Sync All Now** a second time and confirm `"All screenings are already synced."` with zero duplicate server rows. *(Optional: test PDF download and Web Push delivery.)*

### B. iOS Safari / Installed Home Screen PWA (iOS 16.4+)
1. Open the HTTPS origin in a fresh **Private Browsing** Safari tab (to time **Cold Model Loading Time** cleanly from navigation until **Model Ready**, without erasing existing Home Screen PWA IndexedDB records).
2. In standard Safari, tap **Share -> Add to Home Screen** to install DRScreen (do not uninstall/clear storage if an existing Home Screen icon is already installed).
3. Enable **Airplane Mode** (confirm Wi-Fi is OFF, not merely disconnected in Control Center), force-close DRScreen from the iOS App Switcher, reopen from the Home Screen icon, and record **Offline Restart Time** until **Model Ready**.
4. *(If a macOS host with Safari Web Inspector is available, connect via USB and open Develop -> [iPhone] -> DRScreen to inspect exact console/performance timestamps; otherwise use on-screen elapsed screening times / in-app telemetry export.)*
5. Run **Track A** (10 repeated runs) and **Track B** (1 run per independent image pack item), plus EN/TA offline report verification and reconnect sync + duplicate-sync verification.
6. Export results from `benchmark_collector.html` (`Download Benchmark JSON`) and share the resulting `.json` file for integration into the manuscript tables.
