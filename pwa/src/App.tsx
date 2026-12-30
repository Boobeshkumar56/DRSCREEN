import { messages } from './messages';
import React, { useCallback, useEffect, useState } from 'react';
import {
  Camera,
  Cpu,
  History,
  Settings as SettingsIcon,
  ShieldAlert,
  Wifi,
  WifiOff,
} from 'lucide-react';
import { countPendingScreenings, type ScreeningRecord } from './db/dexie';
import { initModelSession, type ModelBundleStatus } from './ml/onnxRunner';
import { HistoryQueue } from './pages/HistoryQueue';
import { ResultView } from './pages/ResultView';
import { ScreenCapture } from './pages/ScreenCapture';
import { Settings } from './pages/Settings';
import { loadPreferences, savePreferences, type AppPreferences } from './services/platform';
import { syncAllPendingScreenings } from './services/syncClient';
import { applyUpdate, useUpdateStatus } from './services/updates';

type Tab = 'capture' | 'history' | 'settings';

const APP_BOOT_T0 = typeof performance !== 'undefined' ? performance.now() : 0;

export const App: React.FC = () => {
  const [tab, setTab] = useState<Tab>('capture');
  const [activeResult, setActiveResult] = useState<ScreeningRecord | null>(null);
  const [online, setOnline] = useState<boolean>(
    typeof navigator !== 'undefined' ? navigator.onLine : true,
  );
  const [prefs, setPrefs] = useState<AppPreferences>(() => loadPreferences());
  const t = messages[prefs.language];
  const updateStatus = useUpdateStatus();
  const [analyzing, setAnalyzing] = useState(false);
  useEffect(() => {
    document.documentElement.lang = prefs.language;
    document.title = 'DRScreen — ' + t.subtitle;
  }, [prefs.language, t]);
  const [pendingCount, setPendingCount] = useState(0);
  const [refreshSignal, setRefreshSignal] = useState(0);
  const [startupToReadyMs, setStartupToReadyMs] = useState<number | undefined>(undefined);
  const [modelStatus, setModelStatus] = useState<ModelBundleStatus>({
    ready: false,
    loading: true,
    modelFile: '/models/drscreen_student_fp16.onnx',
    metadataLoaded: false,
    headWeightsLoaded: false,
    error: null,
  });

  const refreshQueueCount = useCallback(async () => {
    try {
      setPendingCount(await countPendingScreenings());
      setRefreshSignal((s) => s + 1);
    } catch {
      // Ignore if IndexedDB blocked
    }
  }, []);

  const loadModel = useCallback(async () => {
    setModelStatus((prev) => ({ ...prev, loading: true, error: null }));
    const status = await initModelSession();
    if (status.ready) {
      setStartupToReadyMs((prev) =>
        prev ?? Math.max(0, Math.round((performance.now() - APP_BOOT_T0) * 10) / 10),
      );
    }
    setModelStatus(status);
  }, []);

  useEffect(() => {
    void loadModel();
    void refreshQueueCount();
  }, [loadModel, refreshQueueCount]);

  useEffect(() => {
    const handleOnline = async () => {
      setOnline(true);
      await syncAllPendingScreenings(prefs.apiBaseUrl, prefs.language);
      await refreshQueueCount();
    };
    const handleOffline = () => setOnline(false);

    window.addEventListener('online', handleOnline);
    window.addEventListener('offline', handleOffline);
    return () => {
      window.removeEventListener('online', handleOnline);
      window.removeEventListener('offline', handleOffline);
    };
  }, [prefs.apiBaseUrl, prefs.language, refreshQueueCount]);

  const handlePrefsChange = (next: AppPreferences) => {
    setPrefs(next);
    savePreferences(next);
  };

  const handleOpenResult = (record: ScreeningRecord) => {
    setActiveResult(record);
  };

  return (
    <div className="min-h-dvh bg-slate-50 text-slate-900">
      {/* Persistent Clinical Safety Banner + App Header */}
      <div className="sticky top-0 z-30">
        <div className="border-b border-teal-900/10 bg-teal-900 px-3 py-1.5 text-center text-[11px] font-medium text-teal-50">
          <span className="inline-flex items-center justify-center gap-1.5">
            <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-teal-200" aria-hidden="true" />
            {t.safety}
          </span>
        </div>

        <header className="border-b border-slate-200 bg-white/95 px-4 py-2.5 backdrop-blur">
        <div className="mx-auto flex max-w-lg items-center justify-between gap-2">
          <div>
            <h1 className="text-base font-extrabold tracking-tight text-slate-900">DRScreen</h1>
            <p className="text-[10px] font-medium uppercase tracking-wider text-teal-700">
              {t.subtitle}
            </p>
          </div>

          <div className="flex items-center gap-1.5">
            <span
              className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-semibold ${
                modelStatus.ready
                  ? 'bg-emerald-100 text-emerald-800'
                  : modelStatus.loading
                    ? 'bg-slate-100 text-slate-600'
                    : 'bg-amber-100 text-amber-800'
              }`}
              title={modelStatus.error ?? modelStatus.modelFile}
            >
              <Cpu className="h-3 w-3" aria-hidden="true" />
              {modelStatus.ready
                ? t.ready
                : modelStatus.loading
                  ? t.loading
                  : t.absent}
            </span>

            <span
              className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-semibold ${
                online ? 'bg-teal-100 text-teal-900' : 'bg-slate-200 text-slate-800'
              }`}
            >
              {online ? (
                <Wifi className="h-3 w-3" aria-hidden="true" />
              ) : (
                <WifiOff className="h-3 w-3" aria-hidden="true" />
              )}
              {online ? t.online : t.offline}
            </span>
          </div>
        </div>
      </header>
      {updateStatus !== 'idle' && (
        <div role="status" className="border-b border-teal-200 bg-teal-50 px-4 py-2 text-teal-900">
          <div className="mx-auto flex max-w-lg items-center justify-between gap-3">
            <div className="text-xs">
              <strong>{t.update}</strong>
              <p>{t.updateHint}</p>
            </div>
            <button
              type="button"
              className="min-h-[44px] rounded-lg bg-teal-700 px-3 text-xs font-semibold text-white disabled:opacity-50"
              disabled={analyzing || updateStatus === 'applying'}
              onClick={applyUpdate}
            >
              {updateStatus === 'applying' ? t.loading : t.updateNow}
            </button>
          </div>
        </div>
      )}
      </div>

      {modelStatus.error && !modelStatus.loading && (
        <div
          role="alert"
          className="mx-auto mt-3 flex max-w-lg items-center justify-between gap-3 rounded-xl border border-amber-300 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-900 shadow-sm"
        >
          <span className="font-medium">
            {t.loadError} {modelStatus.error}
          </span>
          <button
            type="button"
            onClick={() => void loadModel()}
            className="min-h-[36px] shrink-0 rounded-lg bg-amber-700 px-3 py-1.5 font-semibold text-white hover:bg-amber-800"
          >
            {t.retry}
          </button>
        </div>
      )}

      {/* Main Content */}
      <main className="mx-auto max-w-lg px-4 pb-24 pt-4">
        {activeResult ? (
          <ResultView
            record={activeResult}
            language={prefs.language}
            apiBaseUrl={prefs.apiBaseUrl}
            modelStatus={modelStatus}
            startupToReadyMs={startupToReadyMs}
            onBack={() => setActiveResult(null)}
            onRecordUpdated={(updated) => {
              setActiveResult(updated);
              void refreshQueueCount();
            }}
          />
        ) : tab === 'capture' ? (
          <ScreenCapture
            onAnalyzingChange={setAnalyzing}
            language={prefs.language}
            apiBaseUrl={prefs.apiBaseUrl}
            modelStatus={modelStatus}
            startupToReadyMs={startupToReadyMs}
            onResultReady={handleOpenResult}
            onQueueChanged={() => void refreshQueueCount()}
          />
        ) : tab === 'history' ? (
          <HistoryQueue
            apiBaseUrl={prefs.apiBaseUrl}
            language={prefs.language}
            refreshSignal={refreshSignal}
            onSelectRecord={handleOpenResult}
            onQueueChanged={() => void refreshQueueCount()}
          />
        ) : (
          <Settings
            prefs={prefs}
            modelStatus={modelStatus}
            startupToReadyMs={startupToReadyMs}
            onPrefsChange={handlePrefsChange}
            onQueueChanged={() => void refreshQueueCount()}
            onRetryModelLoad={() => void loadModel()}
          />
        )}
      </main>

      {/* Mobile Bottom Navigation */}
      <nav
        aria-label={t.nav}
        className="safe-bottom fixed inset-x-0 bottom-0 z-30 border-t border-slate-200 bg-white/95 backdrop-blur"
      >
        <div className="mx-auto grid max-w-lg grid-cols-3">
          <NavButton
            active={tab === 'capture' && !activeResult}
            icon={<Camera className="h-5 w-5" aria-hidden="true" />}
            label={t.screen}
            onClick={() => {
              setActiveResult(null);
              setTab('capture');
            }}
          />
          <NavButton
            active={tab === 'history' && !activeResult}
            icon={<History className="h-5 w-5" aria-hidden="true" />}
            label={t.history}
            badge={pendingCount > 0 ? pendingCount : undefined}
            onClick={() => {
              setActiveResult(null);
              setTab('history');
            }}
          />
          <NavButton
            active={tab === 'settings' && !activeResult}
            icon={<SettingsIcon className="h-5 w-5" aria-hidden="true" />}
            label={t.settings}
            onClick={() => {
              setActiveResult(null);
              setTab('settings');
              // Tabs share the document scroll position, including on a repeat tap.
              window.scrollTo(0, 0);
            }}
          />
        </div>
      </nav>
    </div>
  );
};

interface NavButtonProps {
  active: boolean;
  icon: React.ReactNode;
  label: string;
  badge?: number;
  onClick: () => void;
}

const NavButton: React.FC<NavButtonProps> = ({ active, icon, label, badge, onClick }) => (
  <button
    type="button"
    onClick={onClick}
    className={`relative flex min-h-[56px] flex-col items-center justify-center gap-0.5 text-[11px] font-semibold transition ${
      active ? 'text-teal-700' : 'text-slate-500 hover:text-slate-800'
    }`}
  >
    <span className="relative">
      {icon}
      {badge !== undefined && (
        <span className="absolute -right-2.5 -top-1.5 inline-flex h-4 min-w-[16px] items-center justify-center rounded-full bg-amber-500 px-1 text-[10px] font-bold text-white">
          {badge}
        </span>
      )}
    </span>
    <span>{label}</span>
  </button>
);

export default App;
