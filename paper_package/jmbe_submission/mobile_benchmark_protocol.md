# Physical Mobile & Browser Benchmarking Protocol (JMBE Final)

- **Physical Device Recorder & Reference Pack:** [`mobile_benchmark_kit/README.md`](mobile_benchmark_kit/README.md), [`mobile_benchmark_kit/benchmark_collector.html`](mobile_benchmark_kit/benchmark_collector.html), [`mobile_benchmark_kit/mobile_benchmark_reference_pack.json`](mobile_benchmark_kit/mobile_benchmark_reference_pack.json) (`13` CC-BY public retinal images covering G0--G4, borderline score-only `IDRiD_111`, discordant `IDRiD_248`, DeepDRiD clear/blur/underexposed/FRR/FAR).
- **In-App PWA Telemetry:** With user approval (A3), `ResultView.tsx` and `Settings.tsx` now expose non-invasive stage timings (`qualityGateMs`, `preprocessMs`, `inferenceMs`, `camMs`, `offlineReportMs`, `endToEndMs`, `modelLoadMs`, `startupToReadyMs`), build version (`__BUILD_VERSION__`), and one-tap **Download Run JSON** / **Export Benchmark Runs JSON** directly on physical Android Chrome and iOS Safari.
- **Strict Separation Rule:** Headless desktop Chrome timings ([`tables/mobile_chromium_reference_benchmark.json`](tables/mobile_chromium_reference_benchmark.json)) verify software reproducibility **only** and **must never** be substituted for physical Android Chrome / iOS Safari measurements, which remain `[PENDING PHYSICAL DEVICE BENCHMARK]` until executed manually.

---

## 1. Track A vs Track B Physical-Device Execution Workflow

1. Serve the freshly built production PWA (`pwa/dist/`) over HTTPS or USB `adb reverse` (`npm run build && npx vite preview --host 127.0.0.1 --port 4173`).
2. Record exact hardware & software metadata (`Device Model`, `Processor/SoC`, `System RAM`, `OS Version`, `Browser & Exact Version`, `App Build ID` from `Settings -> Diagnostics`, and deployed FP16 ONNX SHA-256 prefix `ca00c12c5b235f89`).
3. Measure **Cold Model Loading Time** (fresh browser profile / Incognito -> `Boot-Ready` ms in `Settings`) and **Offline Restart Time** (install PWA to Home Screen, enable **Airplane Mode**, force-close & reopen -> `Boot-Ready` ms).
4. **Track A — Repeated Timing Runs (Latency Precision Only):** Upload `IDRiD_028.jpg` (`1` fixed image) after warm startup and run **10 consecutive offline analyses**. Export via `Settings -> Export Benchmark Runs JSON` and import into `benchmark_collector.html` to compute **median** and **p95** for Quality Gate, Preprocessing, WASM Inference, Grad-CAM, and End-to-End latencies.
5. **Track B — Independent Public Retinal Images (Agreement & Generalization):** Clear queue or tag runs `TB-01..TB-13` and run all `13` public images in `/tmp/drscreen_datasets/mobile_benchmark_images/` (copied from [`mobile_benchmark_kit/mobile_benchmark_reference_pack.csv`](mobile_benchmark_kit/mobile_benchmark_reference_pack.csv)), then verify English/Tamil offline report generation, online sync (`/api/v1/screenings/sync`), duplicate-sync idempotency, and notification eligibility / delivery behavior.

---

## 2. Desktop Headless Chrome Reference Timings (`NOT Physical Mobile`)

Measured on `Linux 7.0.0-44-generic x86_64`, `AMD Ryzen 3 3250U`, Chrome `159.0.8154.112` (`390x844` mobile emulation, single-threaded WASM) on `IDRiD_028.jpg` (15 offline runs):
- **Cold Load:** `2,763.5 ms` | **Offline Restart:** `1,879.1 ms` | **Workbox Precache:** `11` entries (`20,924.21 KiB` in current post-fix build)
- **Stage Median / p95:** JS Preprocessing `370.4 / 874.7 ms` (`67.4%` of median runtime), WASM FP16 Inference `103.9 / 160.1 ms`, CAM `16.7 / 35.7 ms`, End-to-End UI `549.8 / 1,149.1 ms`, `15/15` Grade 2 agreement (`max_prob_diff = 0.0072` vs Python FP16).

---

## 3. Physical Smartphone Status (`[PENDING PHYSICAL DEVICE BENCHMARK]`)

| Target Platform | Status | Output File Destination |
|---|---|---|
| Physical Android Chrome | **`PENDING`** | Save JSON from `benchmark_collector.html` to `paper_package/jmbe_submission/mobile_benchmark_kit/results_android_chrome.json` |
| Physical iOS Safari (Home Screen PWA) | **`PENDING`** | Save JSON from `benchmark_collector.html` to `paper_package/jmbe_submission/mobile_benchmark_kit/results_ios_safari.json` |
