import React from 'react';
import ReactDOM from 'react-dom/client';
import { startUpdates } from './services/updates';
import App from './App';
import './index.css';

if ('serviceWorker' in navigator) {
  startUpdates();
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
