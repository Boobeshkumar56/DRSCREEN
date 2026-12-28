import React from 'react';
import ReactDOM from 'react-dom/client';
import { registerSW } from 'virtual:pwa-register';
import App from './App';
import './index.css';
import { preprocessFundusImage } from './ml/preprocess';
import { getLoadedMetadata, initModelSession, runOnnxInference } from './ml/onnxRunner';

(window as unknown as Record<string, unknown>).__DRSCREEN_ML__ = {
  preprocessFundusImage,
  runOnnxInference,
  initModelSession,
  getLoadedMetadata,
};

// Register Workbox injectManifest Service Worker for offline caching & Web Push.
if ('serviceWorker' in navigator) {
  registerSW({ immediate: true });
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
