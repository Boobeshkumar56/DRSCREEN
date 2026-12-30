import { messages } from '../messages';
import React, { useEffect, useState } from 'react';
import { Bell, Download, Globe, RefreshCw, Server, Trash2 } from 'lucide-react';
import { db, type ReportLanguage } from '../db/dexie';
import type { ModelBundleStatus } from '../ml/onnxRunner';
import type { AppPreferences } from '../services/platform';
import { getCurrentPushStatus, subscribeToWebPush, testWebPush } from '../services/pushClient';
import { checkBackendHealth, type BackendHealth } from '../services/syncClient';

interface SettingsProps {
  prefs: AppPreferences;
  modelStatus: ModelBundleStatus;
  startupToReadyMs?: number;
  onPrefsChange: (prefs: AppPreferences) => void;
  onQueueChanged: () => void;
  onRetryModelLoad: () => void;
}

export const Settings: React.FC<SettingsProps> = ({
  prefs,
  modelStatus,
  startupToReadyMs,
  onPrefsChange,
  onQueueChanged,
  onRetryModelLoad,
}) => {
  const t = messages[prefs.language];
  const [apiDraft, setApiDraft] = useState(prefs.apiBaseUrl);
  const [clinicDraft, setClinicDraft] = useState(prefs.clinicId);
  const [health, setHealth] = useState<BackendHealth | null>(null);
  const [checkingHealth, setCheckingHealth] = useState(false);

  const [pushPermission, setPushPermission] = useState<string>('default');
  const [pushMessage, setPushMessage] = useState<string | null>(null);
  const [pushBusy, setPushBusy] = useState(false);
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
    setPushMessage(null);
    setCacheMessage(null);
    onPrefsChange({ ...prefs, language });
  };

  const handlePush = async (test: boolean) => {
    setPushBusy(true);
    setPushMessage(null);
    try {
      setPushMessage(test
        ? await testWebPush(prefs.apiBaseUrl, prefs.language)
        : (await subscribeToWebPush(prefs.apiBaseUrl, prefs.clinicId, undefined, prefs.language)).message);
      setPushPermission(await getCurrentPushStatus());
    } finally {
      setPushBusy(false);
    }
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
      setCacheMessage(t.resetDone);
    } catch (err) {
      setCacheMessage(err instanceof Error ? err.message : t.resetFailed);
    }
  };

  const handleClearQueue = async () => {
    await db.screenings.clear();
    onQueueChanged();
    setCacheMessage(t.cleared);
  };

  return (
    <div className="space-y-4">
      <h2 className="text-base font-bold text-slate-900">{t.diagnostics}</h2>
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 rounded-xl border border-teal-200 bg-teal-50 px-4 py-3 text-teal-950">
        <span className="text-sm font-semibold">{t.version}</span>
        <code dir="ltr" data-testid="build-version" className="break-all text-base font-bold">
          {__BUILD_VERSION__}
        </code>
      </div>

      {/* Language Toggle */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="mb-2.5 flex items-center gap-2">
          <Globe className="h-4 w-4 text-teal-700" aria-hidden="true" />
          <h3 className="text-sm font-semibold text-slate-900">{t.language}</h3>
        </div>
        <div className="grid grid-cols-2 gap-2 rounded-xl bg-slate-100 p-1">
          {([
            ['en', 'English (EN)'],
            ['ta', 'தமிழ் (TA)'],
          ] as Array<[ReportLanguage, string]>).map(([code, label]) => (
            <button
              key={code}
              type="button"
              lang={code}
              aria-pressed={prefs.language === code}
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
            <h3 className="text-sm font-semibold text-slate-900">{t.push}</h3>
          </div>
          <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-semibold uppercase text-slate-700">
            {prefs.language === 'en' ? pushPermission : ({
              granted: 'அனுமதி உண்டு', denied: 'மறுக்கப்பட்டது', default: 'இயல்புநிலை', unsupported: 'ஆதரவு இல்லை',
            }[pushPermission] ?? pushPermission)}
          </span>
        </div>
        <p className="mb-3 text-xs leading-relaxed text-slate-600">
          {t.pushInfo}
        </p>
        <button
          type="button"
          disabled={pushBusy}
          onClick={() => void handlePush(false)}
          className="inline-flex min-h-[42px] w-full items-center justify-center gap-2 rounded-xl bg-teal-700 px-4 py-2 text-xs font-semibold text-white"
        >
          <Bell className="h-4 w-4" aria-hidden="true" />
          {t.enablePush}
        </button>
        {pushPermission === 'granted' && (
          <button type="button" disabled={pushBusy} onClick={() => void handlePush(true)}
            className="mt-2 min-h-[44px] w-full rounded-xl border border-teal-700 px-3 text-xs font-semibold text-teal-800">
            {prefs.language === 'ta' ? 'சோதனை அறிவிப்பை அனுப்பவும்' : 'Send Test Notification'}
          </button>
        )}
        {pushMessage && (
          <p role="status" className="mt-2.5 rounded-lg bg-slate-100 px-2.5 py-2 text-xs text-slate-700">
            {pushMessage}
          </p>
        )}
      </section>

      {/* Backend URL & Health */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="mb-2.5 flex items-center gap-2">
          <Server className="h-4 w-4 text-teal-700" aria-hidden="true" />
          <h3 className="text-sm font-semibold text-slate-900">{t.backend}</h3>
        </div>
        <div className="space-y-2.5">
          <label className="block">
            <span className="mb-1 block text-xs font-medium text-slate-700">{t.url}</span>
            <input
              type="url"
              value={apiDraft}
              onChange={(e) => setApiDraft(e.target.value)}
              placeholder={t.proxy}
              className="w-full rounded-xl border border-slate-300 px-3 py-2 text-xs focus:border-teal-600 focus:outline-none"
            />
          </label>
          <label className="block">
            <span className="mb-1 block text-xs font-medium text-slate-700">{t.clinic}</span>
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
            {t.save}
          </button>

          {health && (
            <div
              className={`rounded-lg px-3 py-2 text-xs ${
                health.ok ? 'bg-emerald-50 text-emerald-900' : 'bg-red-50 text-red-900'
              }`}
            >
              {health.ok
                ? `${prefs.language === 'ta' ? 'இணைக்கப்பட்டது' : 'Connected'} — ${prefs.language === 'ta' ? 'அறிக்கை' : 'Report Engine'}: ${health.ragProvider ?? t.unknown} · ${prefs.language === 'ta' ? 'அறிவிப்புகள்' : 'Push'}: ${health.pushEnabled ? t.enabled : t.disabled}`
                : `${prefs.language === 'ta' ? 'இணைக்க முடியவில்லை' : 'Unreachable'} (${health.error ?? t.disconnected})`}
            </div>
          )}
        </div>
      </section>

      {/* Edge AI Model Status */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="mb-2 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-900">{t.model}</h3>
          <span
            className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
              modelStatus.ready
                ? 'bg-emerald-100 text-emerald-800'
                : modelStatus.loading
                  ? 'bg-slate-100 text-slate-600'
                  : 'bg-amber-100 text-amber-800'
            }`}
          >
            {modelStatus.ready ? t.available : modelStatus.loading ? t.loading : t.missing}
          </span>
        </div>
        <p className="font-mono text-[11px] text-slate-600">{modelStatus.modelFile}</p>
        <p className="mt-1 text-[11px] text-slate-500">
          {t.metadata} {modelStatus.metadataLoaded ? t.loaded : t.defaults} · {t.weights}{' '}
          {modelStatus.headWeightsLoaded ? t.loaded : t.unavailable}
        </p>
        <p className="mt-1 font-mono text-[11px] text-slate-500">
          Load: {modelStatus.loadMs ?? '—'} ms · Boot-Ready: {startupToReadyMs ?? '—'} ms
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
          {t.retryModel}
        </button>
      </section>

      {/* Cache & Local Data */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <h3 className="mb-2.5 text-sm font-semibold text-slate-900">{t.storage}</h3>
        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            onClick={handleResetCache}
            className="inline-flex min-h-[42px] items-center justify-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-800"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            {t.reset}
          </button>
          <button
            type="button"
            onClick={handleClearQueue}
            className="inline-flex min-h-[42px] items-center justify-center gap-1.5 rounded-xl border border-red-200 bg-red-50 px-3 py-2 text-xs font-semibold text-red-800"
          >
            <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
            {t.clear}
          </button>
        </div>
        <button
          type="button"
          onClick={async () => {
            const runs = await db.screenings.orderBy('createdAt').toArray();
            const exportObj = {
              exportedAt: new Date().toISOString(),
              buildVersion: typeof __BUILD_VERSION__ !== 'undefined' ? __BUILD_VERSION__ : 'dev',
              userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : '',
              online: typeof navigator !== 'undefined' ? navigator.onLine : null,
              modelFile: modelStatus.modelFile,
              modelLoadMs: modelStatus.loadMs ?? null,
              startupToReadyMs: startupToReadyMs ?? null,
              runCount: runs.length,
              runs: runs.map((r) => ({
                clientId: r.clientId,
                patientCode: r.patientCode,
                createdAt: r.createdAt,
                grade: r.grade,
                probs: r.probs,
                confidence: r.confidence,
                referableScore: r.referableScore,
                isReferable: r.isReferable,
                lowQualityOverride: r.lowQualityOverride,
                qualityMetrics: r.qualityMetrics,
                syncStatus: r.syncStatus,
                notificationEligible: r.notificationEligible ?? null,
                pushDeliveryEnabled: r.pushDeliveryEnabled ?? null,
                stageTimings: r.stageTimings ?? { inferenceMs: r.inferenceMs },
              })),
            };
            const blob = new Blob([JSON.stringify(exportObj, null, 2)], { type: 'application/json' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `drscreen_benchmark_history_${Date.now()}.json`;
            a.click();
            URL.revokeObjectURL(url);
            setCacheMessage(
              prefs.language === 'ta'
                ? `${runs.length} பதிவுகள் JSON ஆக பதிவிறக்கப்பட்டன.`
                : `Exported ${runs.length} benchmark runs as JSON.`,
            );
          }}
          className="mt-2 inline-flex min-h-[40px] w-full items-center justify-center gap-1.5 rounded-xl border border-teal-300 bg-teal-50 px-3 py-2 text-xs font-semibold text-teal-900"
        >
          <Download className="h-3.5 w-3.5" aria-hidden="true" />
          {prefs.language === 'ta' ? 'அளவீட்டு வரலாறு JSON பதிவிறக்கம்' : 'Export Benchmark Runs JSON'}
        </button>
        {cacheMessage && (
          <p className="mt-2.5 rounded-lg bg-slate-100 px-2.5 py-2 text-xs text-slate-700">
            {cacheMessage}
          </p>
        )}
      </section>
    </div>
  );
};
