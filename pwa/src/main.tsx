import React from 'react';
import ReactDOM from 'react-dom/client';
import { startUpdates } from './services/updates';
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

if ('serviceWorker' in navigator) {
  startUpdates();
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
