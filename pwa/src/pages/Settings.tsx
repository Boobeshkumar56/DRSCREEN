import React, { useEffect, useState } from 'react';
import { Bell, Globe, RefreshCw, Server, Trash2 } from 'lucide-react';
import { db, type ReportLanguage } from '../db/dexie';
import type { ModelBundleStatus } from '../ml/onnxRunner';
import type { AppPreferences } from '../services/platform';
import { getCurrentPushStatus, subscribeToWebPush } from '../services/pushClient';
import { checkBackendHealth, type BackendHealth } from '../services/syncClient';

interface SettingsProps {
  prefs: AppPreferences;
  modelStatus: ModelBundleStatus;
  onPrefsChange: (prefs: AppPreferences) => void;
  onQueueChanged: () => void;
  onRetryModelLoad: () => void;
}

export const Settings: React.FC<SettingsProps> = ({
  prefs,
  modelStatus,
  onPrefsChange,
  onQueueChanged,
  onRetryModelLoad,
}) => {
  const [apiDraft, setApiDraft] = useState(prefs.apiBaseUrl);
  const [clinicDraft, setClinicDraft] = useState(prefs.clinicId);
  const [health, setHealth] = useState<BackendHealth | null>(null);
  const [checkingHealth, setCheckingHealth] = useState(false);

  const [pushPermission, setPushPermission] = useState<string>('default');
  const [pushMessage, setPushMessage] = useState<string | null>(null);
  const [cacheMessage, setCacheMessage] = useState<string | null>(null);

  useEffect(() => {
    void getCurrentPushStatus().then(setPushPermission);
  }, []);

  const handleCheckHealth = async () => {
    setCheckingHealth(true);
    const cleaned = apiDraft.trim().replace(/\/+$/, '');
    const updated = { ...prefs, apiBaseUrl: cleaned, clinicId: clinicDraft.trim() || 'PHC-DEFAULT' };
    onPrefsChange(updated);
    const res = await checkBackendHealth(cleaned);
    setHealth(res);
    setCheckingHealth(false);
  };

  const handleLanguage = (language: ReportLanguage) => {
    onPrefsChange({ ...prefs, language });
  };

  const handleEnablePush = async () => {
    setPushMessage(null);
    const res = await subscribeToWebPush(prefs.apiBaseUrl, prefs.clinicId);
    setPushMessage(res.message);
    setPushPermission(await getCurrentPushStatus());
  };

  const handleResetCache = async () => {
    setCacheMessage(null);
    try {
      if ('caches' in window) {
        const names = await caches.keys();
        await Promise.all(names.map((n) => caches.delete(n)));
      }
      if ('serviceWorker' in navigator) {
        const regs = await navigator.serviceWorker.getRegistrations();
        await Promise.all(regs.map((r) => r.unregister()));
      }
      setCacheMessage('Service Worker & asset cache cleared. Reloading ensures fresh offline bundle.');
    } catch (err) {
      setCacheMessage(err instanceof Error ? err.message : 'Cache reset failed.');
    }
  };

  const handleClearQueue = async () => {
    await db.screenings.clear();
    onQueueChanged();
    setCacheMessage('Local IndexedDB screening queue cleared.');
  };

  return (
    <div className="space-y-4">
      <h2 className="text-base font-bold text-slate-900">Settings &amp; Diagnostics</h2>

      {/* Language Toggle */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="mb-2.5 flex items-center gap-2">
          <Globe className="h-4 w-4 text-teal-700" aria-hidden="true" />
          <h3 className="text-sm font-semibold text-slate-900">Clinical Report Language</h3>
        </div>
        <div className="grid grid-cols-2 gap-2 rounded-xl bg-slate-100 p-1">
          {([
            ['en', 'English (EN)'],
            ['ta', 'தமிழ் (TA)'],
          ] as Array<[ReportLanguage, string]>).map(([code, label]) => (
            <button
              key={code}
              type="button"
              onClick={() => handleLanguage(code)}
              className={`min-h-[42px] rounded-lg text-xs font-semibold transition ${
                prefs.language === code
                  ? 'bg-teal-700 text-white shadow-sm'
                  : 'text-slate-600'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </section>

      {/* Push Notifications */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="mb-2 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Bell className="h-4 w-4 text-teal-700" aria-hidden="true" />
            <h3 className="text-sm font-semibold text-slate-900">Web Push Alerts</h3>
          </div>
          <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-semibold uppercase text-slate-700">
            {pushPermission}
          </span>
        </div>
        <p className="mb-3 text-xs leading-relaxed text-slate-600">
          Receive clinic alerts for Referable DR (Grade ≥ 2) detections alongside instant offline local notifications.
        </p>
        <button
          type="button"
          onClick={handleEnablePush}
          className="inline-flex min-h-[42px] w-full items-center justify-center gap-2 rounded-xl bg-teal-700 px-4 py-2 text-xs font-semibold text-white"
        >
          <Bell className="h-4 w-4" aria-hidden="true" />
          Enable Web Push Notifications
        </button>
        {pushMessage && (
          <p className="mt-2.5 rounded-lg bg-slate-100 px-2.5 py-2 text-xs text-slate-700">
            {pushMessage}
          </p>
        )}
      </section>

      {/* Backend URL & Health */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="mb-2.5 flex items-center gap-2">
          <Server className="h-4 w-4 text-teal-700" aria-hidden="true" />
          <h3 className="text-sm font-semibold text-slate-900">FastAPI Sync Backend</h3>
        </div>
        <div className="space-y-2.5">
          <label className="block">
            <span className="mb-1 block text-xs font-medium text-slate-700">Backend Base URL</span>
            <input
              type="url"
              value={apiDraft}
              onChange={(e) => setApiDraft(e.target.value)}
              className="w-full rounded-xl border border-slate-300 px-3 py-2 text-xs focus:border-teal-600 focus:outline-none"
            />
          </label>
          <label className="block">
            <span className="mb-1 block text-xs font-medium text-slate-700">Clinic / PHC ID</span>
            <input
              type="text"
              value={clinicDraft}
              onChange={(e) => setClinicDraft(e.target.value)}
              className="w-full rounded-xl border border-slate-300 px-3 py-2 text-xs focus:border-teal-600 focus:outline-none"
            />
          </label>
          <button
            type="button"
            onClick={handleCheckHealth}
            disabled={checkingHealth}
            className="inline-flex min-h-[42px] w-full items-center justify-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-800"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${checkingHealth ? 'animate-spin' : ''}`} />
            Save &amp; Check /health
          </button>

          {health && (
            <div
              className={`rounded-lg px-3 py-2 text-xs ${
                health.ok ? 'bg-emerald-50 text-emerald-900' : 'bg-red-50 text-red-900'
              }`}
            >
              {health.ok
                ? `Connected — RAG: ${health.ragProvider ?? 'unknown'} · Push: ${health.pushEnabled ? 'enabled' : 'disabled'}`
                : `Unreachable (${health.error ?? 'offline'})`}
            </div>
          )}
        </div>
      </section>

      {/* Edge AI Model Status */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="mb-2 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-900">Edge ONNX Model Status</h3>
          <span
            className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
              modelStatus.ready ? 'bg-emerald-100 text-emerald-800' : 'bg-amber-100 text-amber-800'
            }`}
          >
            {modelStatus.ready ? 'Ready' : 'Missing Bundle'}
          </span>
        </div>
        <p className="font-mono text-[11px] text-slate-600">{modelStatus.modelFile}</p>
        <p className="mt-1 text-[11px] text-slate-500">
          Metadata: {modelStatus.metadataLoaded ? 'loaded' : 'defaults'} · Grad-CAM weights:{' '}
          {modelStatus.headWeightsLoaded ? 'loaded' : 'missing'}
        </p>
        {modelStatus.error && (
          <p className="mt-2 rounded-lg bg-amber-50 px-2.5 py-2 text-xs text-amber-900">
            {modelStatus.error}
          </p>
        )}
        <button
          type="button"
          onClick={onRetryModelLoad}
          className="mt-3 inline-flex min-h-[40px] items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800"
        >
          <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
          Retry Model Load
        </button>
      </section>

      {/* Cache & Local Data */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <h3 className="mb-2.5 text-sm font-semibold text-slate-900">Offline Storage &amp; Reset</h3>
        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            onClick={handleResetCache}
            className="inline-flex min-h-[42px] items-center justify-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-800"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            Reset SW Cache
          </button>
          <button
            type="button"
            onClick={handleClearQueue}
            className="inline-flex min-h-[42px] items-center justify-center gap-1.5 rounded-xl border border-red-200 bg-red-50 px-3 py-2 text-xs font-semibold text-red-800"
          >
            <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
            Clear Local DB
          </button>
        </div>
        {cacheMessage && (
          <p className="mt-2.5 rounded-lg bg-slate-100 px-2.5 py-2 text-xs text-slate-700">
            {cacheMessage}
          </p>
        )}
      </section>
    </div>
  );
};
