import { messages, tamilGrades } from '../messages';
import React, { useEffect, useState } from 'react';
import {
  AlertOctagon,
  ArrowLeft,
  CheckCircle2,
  CloudUpload,
  Download,
  FileText,
  Loader2,
  RefreshCw,
} from 'lucide-react';
import {
  updateScreeningRecord,
  type ReportLanguage,
  type ScreeningRecord,
} from '../db/dexie';
import { GRADE_META, generateOfflineReport } from '../db/offlineReport';
import { blendHeatmapOnImageData, imageDataToDataUrl, upscaleHeatmapBilinear } from '../ml/gradcam';
import type { ModelBundleStatus } from '../ml/onnxRunner';
import { CONV_SPATIAL, MODEL_INPUT_SIZE } from '../ml/types';
import { loadImageElement } from '../services/platform';
import {
  getPdfDownloadUrl,
  requestRagReport,
  syncScreeningRecord,
} from '../services/syncClient';

interface ResultViewProps {
  record: ScreeningRecord;
  language: ReportLanguage;
  apiBaseUrl: string;
  modelStatus?: ModelBundleStatus;
  startupToReadyMs?: number;
  onBack: () => void;
  onRecordUpdated: (updated: ScreeningRecord) => void;
}

export const ResultView: React.FC<ResultViewProps> = ({
  record,
  language,
  apiBaseUrl,
  modelStatus,
  startupToReadyMs,
  onBack,
  onRecordUpdated,
}) => {
  const t = messages[language];
  const [alphaPct, setAlphaPct] = useState(45);
  const [blendedUrl, setBlendedUrl] = useState(record.gradcamImageDataUrl);
  const [syncing, setSyncing] = useState(false);
  const [upgrading, setUpgrading] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  const gradeName = language === 'ta' ? tamilGrades[record.grade] : record.className;
  const meta = GRADE_META[record.grade] ?? GRADE_META[0];
  const displayReport =
    record.ragReport && record.ragReport.language === language
      ? record.ragReport
      : record.offlineReport.language === language
        ? record.offlineReport
        : generateOfflineReport(
            record.grade,
            language,
            record.isReferable && record.grade < 2,
          );

  // Dynamically re-blend Grad-CAM opacity slider when 7x7 CAM is stored.
  useEffect(() => {
    let cancelled = false;
    if (!record.gradcamHeatmap7x7 || record.gradcamHeatmap7x7.length !== CONV_SPATIAL * CONV_SPATIAL) {
      setBlendedUrl(record.gradcamImageDataUrl);
      return;
    }

    (async () => {
      try {
        const img = await loadImageElement(record.preprocessedImageDataUrl);
        const canvas = document.createElement('canvas');
        canvas.width = MODEL_INPUT_SIZE;
        canvas.height = MODEL_INPUT_SIZE;
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        if (!ctx) return;
        ctx.drawImage(img, 0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
        const baseData = ctx.getImageData(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
        const heat224 = upscaleHeatmapBilinear(
          new Float32Array(record.gradcamHeatmap7x7!),
          CONV_SPATIAL,
          MODEL_INPUT_SIZE,
        );
        const blended = blendHeatmapOnImageData(baseData, heat224, alphaPct / 100);
        if (!cancelled) setBlendedUrl(imageDataToDataUrl(blended));
      } catch {
        if (!cancelled) setBlendedUrl(record.gradcamImageDataUrl);
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [alphaPct, record.gradcamHeatmap7x7, record.gradcamImageDataUrl, record.preprocessedImageDataUrl]);

  const handleSync = async () => {
    setSyncing(true);
    setToast(null);
    const res = await syncScreeningRecord(record, apiBaseUrl, language);
    if (res.ok) {
      const updated: ScreeningRecord = {
        ...record,
        syncStatus: 'synced',
        serverScreeningId: res.serverScreeningId,
        ragReport: res.ragReport,
        notificationEligible: res.notificationEligible,
        pushDeliveryEnabled: res.pushDeliveryEnabled,
        lastSyncError: undefined,
      };
      onRecordUpdated(updated);
      setToast(t.updated);
    } else {
      setToast(language === 'ta' && !navigator.onLine ? t.queued : res.error || t.syncError);
    }
    setSyncing(false);
  };

  const handleRefreshRagReport = async () => {
    if (!record.serverScreeningId) {
      await handleSync();
      return;
    }
    setUpgrading(true);
    setToast(null);
    try {
      const report = await requestRagReport(record.serverScreeningId, language, apiBaseUrl);
      if (report) {
        await updateScreeningRecord(record.clientId, { ragReport: report });
        onRecordUpdated({ ...record, ragReport: report });
        setToast(language === 'ta'
          ? `${report.source === 'groq_rag' ? 'AI மருத்துவ' : t.fallback} அறிக்கை ஏற்றப்பட்டது.`
          : `Loaded ${report.source === 'groq_rag' ? 'AI Clinical Report' : 'grounded fallback'} report.`);
      } else {
        setToast(t.endpoint);
      }
    } catch {
      setToast(t.refreshError);
    } finally {
      setUpgrading(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <button
          type="button"
          onClick={onBack}
          className="inline-flex min-h-[40px] items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700"
        >
          <ArrowLeft className="h-4 w-4" aria-hidden="true" />
          {t.back}
        </button>
        <div className="text-right">
          <p className="text-xs font-bold uppercase tracking-wide text-slate-900">
            {record.patientCode}
          </p>
          <p className="text-[11px] text-slate-500">
            {record.eye} · {language === 'ta'
              ? `வயது ${record.age} · நீரிழிவு ${record.diabetesYears} ஆண்டுகள்`
              : `${record.age}y · DM ${record.diabetesYears}y`} · {record.inferenceMs} ms
          </p>
        </div>
      </div>

      {/* Referable DR Alert Banner */}
      {record.isReferable ? (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-2xl border-2 border-red-400 bg-red-50 p-3.5 text-red-950"
        >
          <AlertOctagon className="mt-0.5 h-5 w-5 shrink-0 text-red-700" aria-hidden="true" />
          <div>
            <p className="text-sm font-bold">
              {t.detected} {(record.referableScore * 100).toFixed(1)}%)
            </p>
            <p className="mt-0.5 text-xs leading-relaxed text-red-900">
              {displayReport.referralWindow}
            </p>
          </div>
        </div>
      ) : (
        <div className="flex items-start gap-3 rounded-2xl border border-emerald-300 bg-emerald-50 p-3.5 text-emerald-950">
          <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-emerald-700" aria-hidden="true" />
          <div>
            <p className="text-sm font-bold">{t.routine}</p>
            <p className="mt-0.5 text-xs text-emerald-900">{displayReport.referralWindow}</p>
          </div>
        </div>
      )}

      {/* Primary Grade Card */}
      <section className={`rounded-2xl border-2 bg-white p-4 shadow-sm ${meta.borderClass}`}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <span className={`inline-flex rounded-full border px-2.5 py-0.5 text-xs font-bold ${meta.badgeClass}`}>
              {language === 'ta' ? `நிலை ${record.grade}` : meta.shortLabel}
            </span>
            <h2 className="mt-1.5 text-xl font-extrabold text-slate-900">{gradeName}</h2>
          </div>
          <div className="text-right">
            <p className="text-[11px] font-medium uppercase text-slate-500">{t.confidence}</p>
            <p className="text-2xl font-extrabold text-slate-900">
              {(record.confidence * 100).toFixed(1)}%
            </p>
          </div>
        </div>

        {record.lowQualityOverride && (
          <p className="mt-2.5 rounded-lg bg-amber-100 px-2.5 py-1.5 text-[11px] font-medium text-amber-900">
            {t.flag}
          </p>
        )}
      </section>

      {/* Interactive Grad-CAM Card */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="mb-2.5 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-900">{t.cam}</h3>
          <span className="text-xs font-semibold text-teal-800">{alphaPct}% overlay</span>
        </div>

        <div className="overflow-hidden rounded-xl border border-slate-200 bg-black">
          <img
            src={blendedUrl}
            alt={language === 'ta' ? `${gradeName} Grad-CAM கவன வரைபடம்` : `Grad-CAM attention overlay for ${gradeName}`}
            className="mx-auto aspect-square w-full max-w-[300px] object-contain"
          />
        </div>

        <div className="mt-3">
          <input
            type="range"
            min={0}
            max={100}
            value={alphaPct}
            onChange={(e) => setAlphaPct(Number(e.target.value))}
            aria-label={t.opacity}
            className="cam-slider"
          />
          <div className="mt-1 flex justify-between text-[11px] text-slate-500">
            <span>{t.retina}</span>
            <span>{t.map}</span>
          </div>
        </div>
      </section>

      {/* Class Probability Bars */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <h3 className="mb-3 text-sm font-semibold text-slate-900">{t.probs}</h3>
        <div className="space-y-2.5">
          {record.probs.map((p, idx) => {
            const gm = GRADE_META[idx] ?? GRADE_META[0];
            const pct = Math.min(100, Math.max(0, p * 100));
            return (
              <div key={idx}>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <span className={idx === record.grade ? 'font-bold text-slate-900' : 'text-slate-600'}>
                    G{idx} — {language === 'ta' ? tamilGrades[idx] : gm.label}
                  </span>
                  <span className="font-mono font-semibold text-slate-800">{pct.toFixed(1)}%</span>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                  <div
                    className={`h-full rounded-full transition-all ${gm.barClass}`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Clinical Report Card */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <FileText className="h-4 w-4 text-teal-700" aria-hidden="true" />
            <h3 className="text-sm font-semibold text-slate-900">{t.report}</h3>
          </div>
          <span
            className={`rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${
              displayReport.source === 'groq_rag'
                ? 'bg-violet-100 text-violet-800'
                : 'bg-slate-100 text-slate-700'
            }`}
          >
            {displayReport.source === 'groq_rag'
              ? 'AI Clinical Report'
              : displayReport.source === 'template_fallback'
                ? t.fallback
                : t.template}
          </span>
        </div>

        <p className="text-sm font-medium leading-relaxed text-slate-900">{displayReport.summary}</p>
        <p className="mt-2 text-xs leading-relaxed text-slate-600">
          {displayReport.severityExplanation}
        </p>

        <ul className="mt-3 space-y-1.5 border-t border-slate-100 pt-3 text-xs text-slate-700">
          {displayReport.precautions.map((item, i) => (
            <li key={i} className="flex items-start gap-2">
              <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-teal-600" aria-hidden="true" />
              <span>{item}</span>
            </li>
          ))}
        </ul>

        <div className="mt-4 flex flex-wrap gap-2">
          {record.syncStatus === 'pending' && (
            <button
              type="button"
              onClick={handleSync}
              disabled={syncing}
              className="inline-flex min-h-[42px] flex-1 items-center justify-center gap-1.5 rounded-xl bg-teal-700 px-3 py-2 text-xs font-semibold text-white disabled:opacity-60"
            >
              {syncing ? <Loader2 className="h-4 w-4 animate-spin" /> : <CloudUpload className="h-4 w-4" />}
              {t.generate}
            </button>
          )}

          {record.serverScreeningId && (
            <>
              <button
                type="button"
                onClick={handleRefreshRagReport}
                disabled={upgrading}
                className="inline-flex min-h-[42px] flex-1 items-center justify-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-800 disabled:opacity-60"
              >
                {upgrading ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <RefreshCw className="h-4 w-4" />
                )}
                {t.refresh}{language.toUpperCase()})
              </button>

              <a
                href={getPdfDownloadUrl(record.serverScreeningId, apiBaseUrl)}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex min-h-[42px] flex-1 items-center justify-center gap-1.5 rounded-xl bg-slate-900 px-3 py-2 text-xs font-semibold text-white"
              >
                <Download className="h-4 w-4" aria-hidden="true" />
                {t.download}
              </a>
            </>
          )}
        </div>

        {toast && (
          <p className="mt-2.5 rounded-lg bg-slate-100 px-2.5 py-1.5 text-xs text-slate-700">
            {toast}
          </p>
        )}
      </section>

      {/* Non-invasive Stage Timing & Benchmark Telemetry Export */}
      <details
        data-testid="benchmark-telemetry"
        className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm"
      >
        <summary className="cursor-pointer text-xs font-semibold text-slate-700">
          {language === 'ta'
            ? 'சாதன செயல்திறன் & அளவீட்டு JSON'
            : 'Device Stage Timing & Benchmark Export'}
        </summary>
        <div className="mt-3 space-y-2 text-[11px] text-slate-600">
          <div className="grid grid-cols-2 gap-1.5 font-mono">
            <span>Build: {record.stageTimings?.buildVersion ?? (typeof __BUILD_VERSION__ !== 'undefined' ? __BUILD_VERSION__ : 'dev')}</span>
            <span>Model: {modelStatus?.modelFile ?? '/models/drscreen_student_fp16.onnx'}</span>
            <span>Model Load: {record.stageTimings?.modelLoadMs ?? modelStatus?.loadMs ?? '—'} ms</span>
            <span>Boot Ready: {record.stageTimings?.startupToReadyMs ?? startupToReadyMs ?? '—'} ms</span>
            <span>Quality Gate: {record.stageTimings?.qualityGateMs ?? '—'} ms</span>
            <span>Preprocess: {record.stageTimings?.preprocessMs ?? '—'} ms</span>
            <span>Inference: {record.stageTimings?.inferenceMs ?? record.inferenceMs} ms</span>
            <span>Grad-CAM: {record.stageTimings?.camMs ?? '—'} ms</span>
            <span>Offline Report: {record.stageTimings?.offlineReportMs ?? '—'} ms</span>
            <span>End-to-End: {record.stageTimings?.endToEndMs ?? '—'} ms</span>
            <span>Grade / Ref: G{record.grade} / {String(record.isReferable)}</span>
            <span>Ref Score: {record.referableScore.toFixed(6)}</span>
          </div>
          <div className="flex flex-wrap gap-2 pt-1">
            <button
              type="button"
              onClick={() => {
                const payload = {
                  exportedAt: new Date().toISOString(),
                  userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : '',
                  online: typeof navigator !== 'undefined' ? navigator.onLine : null,
                  buildVersion: record.stageTimings?.buildVersion ?? (typeof __BUILD_VERSION__ !== 'undefined' ? __BUILD_VERSION__ : 'dev'),
                  modelFile: modelStatus?.modelFile ?? '/models/drscreen_student_fp16.onnx',
                  clientId: record.clientId,
                  patientCode: record.patientCode,
                  grade: record.grade,
                  referableScore: record.referableScore,
                  isReferable: record.isReferable,
                  probs: record.probs,
                  qualityMetrics: record.qualityMetrics,
                  lowQualityOverride: record.lowQualityOverride,
                  syncStatus: record.syncStatus,
                  notificationEligible: record.notificationEligible ?? null,
                  pushDeliveryEnabled: record.pushDeliveryEnabled ?? null,
                  stageTimings: record.stageTimings ?? { inferenceMs: record.inferenceMs },
                };
                const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = `drscreen_run_${record.patientCode}_${Date.now()}.json`;
                a.click();
                URL.revokeObjectURL(url);
              }}
              className="inline-flex min-h-[36px] items-center gap-1.5 rounded-lg border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-800"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              {language === 'ta' ? 'JSON பதிவிறக்கம்' : 'Download Run JSON'}
            </button>
          </div>
        </div>
      </details>
    </div>
  );
};
