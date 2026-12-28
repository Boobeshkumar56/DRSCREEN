# DRScreen Android Phone On-Device Verification Checklist

Test the deployed PWA (`pwa/dist/`) on an Android smartphone using Chrome (or installed PWA). **Do not pre-fill values; record observed measurements on the device.**

## Device & Build Info
- **Phone model:** __________________________
- **Android version:** __________________________
- **Chrome / WebView version:** __________________________
- **Model file tested (`drscreen_student_fp16.onnx` / `int8` / `fp32`):** __________________________
- **URL / Build commit:** __________________________

## 1. Cold Load & Model Initialization
- [ ] Open the app over Wi-Fi/mobile data with browser DevTools / clean cache.
- **Page + ONNX WASM + model load time (ms / s):** __________________________
- **Model bundle status (`Ready` / `Error`):** __________________________

## 2. First Inference (Warmup)
- [ ] Capture or upload a fundus image (pass quality gate).
- **Preprocess time (ms):** __________________________
- **First inference latency (`inferenceMs`):** __________________________
- **Grad-CAM overlay rendered cleanly?** [ ] Yes  [ ] No
- **Predicted grade, confidence, and referral flag displayed?** [ ] Yes  [ ] No

## 3. Repeat Inference (Steady State, 5 Runs)
- [ ] Run 5 consecutive inferences on the same or different images.
- **Run 1 (`inferenceMs`):** __________
- **Run 2 (`inferenceMs`):** __________
- **Run 3 (`inferenceMs`):** __________
- **Run 4 (`inferenceMs`):** __________
- **Run 5 (`inferenceMs`):** __________
- **Mean / Median latency (ms):** __________________________

## 4. Memory & Stability
- [ ] Check Chrome Task Manager / `chrome://inspect` Memory tab (or Android Developer Options running services) after 5 inferences.
- **Peak JS / WASM heap / tab memory (MB):** __________________________
- **Any tab crash, freeze, or OOM warning?** [ ] No  [ ] Yes (describe): __________________________

## 5. Offline / Airplane Mode
- [ ] Install/cache the PWA (Service Worker active), then enable **Airplane Mode** (Wi-Fi and mobile data OFF).
- [ ] Reload the app completely from the home screen / browser tab.
- **App loads offline without network errors?** [ ] Yes  [ ] No
- **ONNX model initializes offline?** [ ] Yes  [ ] No
- **Inference + Grad-CAM + local Dexie history save succeed offline?** [ ] Yes  [ ] No
- **Inference latency offline (`inferenceMs`):** __________________________
