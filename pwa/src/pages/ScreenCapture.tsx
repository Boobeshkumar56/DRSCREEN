import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Eye,
  Loader2,
  ShieldAlert,
  Sparkles,
  Upload,
  XCircle,
} from 'lucide-react';
import {
  generateClientId,
  saveScreeningRecord,
  type EyeSide,
  type ReportLanguage,
  type ScreeningRecord,
} from '../db/dexie';
import { generateOfflineReport } from '../db/offlineReport';
import { generateGradCamOverlay, imageDataToDataUrl } from '../ml/gradcam';
import {
  getLoadedHeadWeights,
  getLoadedMetadata,
  runOnnxInference,
  type ModelBundleStatus,
} from '../ml/onnxRunner';
import { preprocessFundusImage } from '../ml/preprocess';
import { runQualityGate, type QualityGateResult } from '../ml/qualityGate';
import {
  getPlatformCapabilities,
  loadImageElement,
  readFileAsDataUrl,
} from '../services/platform';
import { showLocalReferableNotification } from '../services/pushClient';
import { syncScreeningRecord } from '../services/syncClient';

interface ScreenCaptureProps {
  language: ReportLanguage;
  apiBaseUrl: string;
  modelStatus: ModelBundleStatus;
  onResultReady: (record: ScreeningRecord) => void;
  onQueueChanged: () => void;
}

function defaultPatientCode(): string {
  const year = new Date().getFullYear();
  const suffix = String(Math.floor(1000 + Math.random() * 9000));
  return `PHC-${year}-${suffix}`;
}

export const ScreenCapture: React.FC<ScreenCaptureProps> = ({
  language,
  apiBaseUrl,
  modelStatus,
  onResultReady,
  onQueueChanged,
}) => {
  const [patientCode, setPatientCode] = useState(defaultPatientCode);
  const [age, setAge] = useState('54');
  const [diabetesYears, setDiabetesYears] = useState('8');
  const [hba1c, setHba1c] = useState('');
  const [eye, setEye] = useState<EyeSide>('OD');

  const [imageDataUrl, setImageDataUrl] = useState<string | null>(null);
  const [quality, setQuality] = useState<QualityGateResult | null>(null);
  const [clinicianOverride, setClinicianOverride] = useState(false);

  const [liveCameraOpen, setLiveCameraOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const cameraInputRef = useRef<HTMLInputElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const caps = getPlatformCapabilities();

  const stopLiveCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setLiveCameraOpen(false);
  };

  useEffect(() => {
    return () => stopLiveCamera();
  }, []);

  const evaluateDataUrl = async (dataUrl: string) => {
    setErrorMessage(null);
    setStatusMessage('Evaluating retinal image quality…');
    try {
      const img = await loadImageElement(dataUrl);
      const thresholds = getLoadedMetadata().quality_thresholds;
      const result = runQualityGate(img, thresholds);
      setImageDataUrl(dataUrl);
      setQuality(result);
      setClinicianOverride(false);
      setStatusMessage(null);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Unable to evaluate image.');
      setStatusMessage(null);
    }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    stopLiveCamera();
    try {
      const dataUrl = await readFileAsDataUrl(file);
      await evaluateDataUrl(dataUrl);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Failed to load image file.');
    } finally {
      e.target.value = '';
    }
  };

  const handleOpenLiveCamera = async () => {
    setErrorMessage(null);
    if (!caps.hasMediaDevices) {
      cameraInputRef.current?.click();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 960 } },
        audio: false,
      });
      streamRef.current = stream;
      setLiveCameraOpen(true);
      requestAnimationFrame(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          void videoRef.current.play();
        }
      });
    } catch {
      // Fallback to native file/camera input when webcam access is unavailable/denied
      cameraInputRef.current?.click();
    }
  };

  const handleCaptureFrame = async () => {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0) return;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(video, 0, 0);
    const dataUrl = canvas.toDataURL('image/jpeg', 0.92);
    stopLiveCamera();
    await evaluateDataUrl(dataUrl);
  };

  const canAnalyze =
    Boolean(imageDataUrl) &&
    Boolean(quality) &&
    (quality?.passed || clinicianOverride) &&
    patientCode.trim().length >= 3 &&
    !busy;

  const handleAnalyze = async () => {
    if (!imageDataUrl || !quality) return;
    setBusy(true);
    setErrorMessage(null);
    setStatusMessage('Running Ben Graham preprocessing & offline ONNX inference…');

    try {
      const img = await loadImageElement(imageDataUrl);
      const metadata = getLoadedMetadata();
      const { tensor, preprocessedImageData } = preprocessFundusImage(img, metadata);

      const result = await runOnnxInference(tensor);

      const preprocessedImageDataUrl = imageDataToDataUrl(preprocessedImageData);
      let gradcamImageDataUrl = preprocessedImageDataUrl;
      let gradcamHeatmap7x7: number[] | undefined;

      const headWeights = getLoadedHeadWeights();
      if (headWeights?.weights?.[result.predGrade]) {
        const cam = generateGradCamOverlay(
          result.convFeatures,
          headWeights.weights[result.predGrade],
          preprocessedImageData,
          0.45,
        );
        gradcamImageDataUrl = cam.overlayDataUrl;
        gradcamHeatmap7x7 = Array.from(cam.cam7x7);
      }

      const offlineReport = generateOfflineReport(
        result.predGrade,
        language,
        result.isReferable && result.predGrade < 2,
      );

      const parsedAge = Math.max(0, Math.min(120, Number.parseInt(age, 10) || 0));
      const parsedYears = Math.max(0, Math.min(100, Number.parseFloat(diabetesYears) || 0));
      const parsedHba1c = hba1c.trim() ? Number.parseFloat(hba1c) : undefined;

      const record: ScreeningRecord = {
        clientId: generateClientId(),
        patientCode: patientCode.trim().toUpperCase(),
        age: parsedAge,
        diabetesYears: parsedYears,
        eye,
        hba1c: parsedHba1c !== undefined && Number.isFinite(parsedHba1c) ? parsedHba1c : undefined,
        grade: result.predGrade,
        className: result.className,
        probs: result.probs,
        confidence: result.confidence,
        referableScore: result.referableScore,
        isReferable: result.isReferable,
        lowQualityOverride: !quality.passed && clinicianOverride,
        qualityMetrics: quality.metrics,
        inferenceMs: result.inferenceMs,
        preprocessedImageDataUrl,
        gradcamImageDataUrl,
        gradcamHeatmap7x7,
        offlineReport,
        syncStatus: 'pending',
        createdAt: new Date().toISOString(),
      };

      await saveScreeningRecord(record);
      onQueueChanged();

      if (record.isReferable) {
        void showLocalReferableNotification(record.patientCode, record.className, record.grade);
      }

      // Attempt opportunistic background sync if online (never blocks result viewing).
      if (navigator.onLine) {
        setStatusMessage('Saved locally — syncing clinical report…');
        const syncRes = await syncScreeningRecord(record, apiBaseUrl, language);
        if (syncRes.ok) {
          record.syncStatus = 'synced';
          record.serverScreeningId = syncRes.serverScreeningId;
          record.ragReport = syncRes.ragReport;
          onQueueChanged();
        }
      }

      setStatusMessage(null);
      onResultReady(record);
    } catch (err) {
      setErrorMessage(
        err instanceof Error
          ? err.message
          : 'Offline inference failed. Ensure Phase 1 ONNX model files exist in pwa/public/models/.',
      );
      setStatusMessage(null);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-4">
      {!modelStatus.ready && (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-2xl border border-amber-300 bg-amber-50 p-3.5 text-sm text-amber-950"
        >
          <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-amber-700" aria-hidden="true" />
          <div className="space-y-1">
            <p className="font-semibold">Phase 1 ONNX Model Bundle Missing</p>
            <p className="text-xs leading-relaxed text-amber-900">
              {modelStatus.error ||
                'Place the exported .onnx model, head_weights.json, and model_metadata.json inside pwa/public/models/ to run live inference.'}{' '}
              Quality Gate checks still run fully offline right now.
            </p>
          </div>
        </div>
      )}

      {/* Patient Intake Card */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-900">Anonymized Patient Intake</h2>
          <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-medium text-slate-600">
            No PII Stored
          </span>
        </div>

        <div className="grid grid-cols-2 gap-3">
          <label className="col-span-2 block">
            <span className="mb-1 block text-xs font-medium text-slate-700">Patient Code</span>
            <input
              type="text"
              value={patientCode}
              onChange={(e) => setPatientCode(e.target.value)}
              placeholder="PHC-2026-0042"
              className="w-full rounded-xl border border-slate-300 px-3 py-2.5 text-sm font-medium uppercase tracking-wide focus:border-teal-600 focus:outline-none focus:ring-2 focus:ring-teal-100"
            />
          </label>

          <label className="block">
            <span className="mb-1 block text-xs font-medium text-slate-700">Age (yrs)</span>
            <input
              type="number"
              inputMode="numeric"
              min={1}
              max={120}
              value={age}
              onChange={(e) => setAge(e.target.value)}
              className="w-full rounded-xl border border-slate-300 px-3 py-2.5 text-sm focus:border-teal-600 focus:outline-none focus:ring-2 focus:ring-teal-100"
            />
          </label>

          <label className="block">
            <span className="mb-1 block text-xs font-medium text-slate-700">Diabetes (yrs)</span>
            <input
              type="number"
              inputMode="decimal"
              min={0}
              max={90}
              value={diabetesYears}
              onChange={(e) => setDiabetesYears(e.target.value)}
              className="w-full rounded-xl border border-slate-300 px-3 py-2.5 text-sm focus:border-teal-600 focus:outline-none focus:ring-2 focus:ring-teal-100"
            />
          </label>

          <label className="block">
            <span className="mb-1 block text-xs font-medium text-slate-700">HbA1c % (opt.)</span>
            <input
              type="number"
              inputMode="decimal"
              step="0.1"
              min={3}
              max={20}
              value={hba1c}
              onChange={(e) => setHba1c(e.target.value)}
              placeholder="e.g. 7.8"
              className="w-full rounded-xl border border-slate-300 px-3 py-2.5 text-sm focus:border-teal-600 focus:outline-none focus:ring-2 focus:ring-teal-100"
            />
          </label>

          <div>
            <span className="mb-1 block text-xs font-medium text-slate-700">Eye</span>
            <div className="grid grid-cols-2 gap-1.5 rounded-xl bg-slate-100 p-1">
              {(['OD', 'OS'] as EyeSide[]).map((side) => (
                <button
                  key={side}
                  type="button"
                  onClick={() => setEye(side)}
                  className={`flex items-center justify-center gap-1 rounded-lg py-2 text-xs font-semibold transition ${
                    eye === side
                      ? 'bg-teal-700 text-white shadow-sm'
                      : 'text-slate-600 hover:bg-white/60'
                  }`}
                >
                  <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                  {side === 'OD' ? 'OD (R)' : 'OS (L)'}
                </button>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Capture / Upload Card */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <h2 className="mb-3 text-sm font-semibold text-slate-900">Retinal Fundus Capture</h2>

        <input
          ref={cameraInputRef}
          type="file"
          accept="image/*"
          capture="environment"
          className="hidden"
          onChange={handleFileChange}
        />
        <input
          ref={fileInputRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={handleFileChange}
        />

        {liveCameraOpen ? (
          <div className="space-y-3">
            <div className="relative overflow-hidden rounded-xl bg-black">
              <video
                ref={videoRef}
                playsInline
                muted
                className="aspect-square w-full object-cover"
              />
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 m-auto h-[78%] w-[78%] rounded-full border-2 border-dashed border-teal-300/80"
              />
            </div>
            <div className="grid grid-cols-2 gap-2.5">
              <button
                type="button"
                onClick={handleCaptureFrame}
                className="flex min-h-[44px] items-center justify-center gap-2 rounded-xl bg-teal-700 px-4 py-2.5 text-sm font-semibold text-white shadow-sm active:scale-[0.98]"
              >
                <Camera className="h-4 w-4" aria-hidden="true" />
                Capture
              </button>
              <button
                type="button"
                onClick={stopLiveCamera}
                className="min-h-[44px] rounded-xl border border-slate-300 bg-white px-4 py-2.5 text-sm font-semibold text-slate-700"
              >
                Cancel
              </button>
            </div>
          </div>
        ) : (
          <div className="space-y-3">
            {imageDataUrl ? (
              <div className="overflow-hidden rounded-xl border border-slate-200 bg-black">
                <img
                  src={imageDataUrl}
                  alt="Selected retinal fundus capture"
                  className="mx-auto max-h-64 w-full object-contain"
                />
              </div>
            ) : (
              <div className="flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-300 bg-slate-50 px-4 py-8 text-center">
                <Camera className="mb-2 h-8 w-8 text-teal-700" aria-hidden="true" />
                <p className="text-sm font-medium text-slate-800">
                  Capture with mobile fundus lens or upload a photo
                </p>
                <p className="mt-1 text-xs text-slate-500">
                  Quality Gate checks FOV, brightness, glare &amp; focus locally.
                </p>
              </div>
            )}

            <div className="grid grid-cols-2 gap-2.5">
              <button
                type="button"
                onClick={handleOpenLiveCamera}
                className="flex min-h-[44px] items-center justify-center gap-2 rounded-xl bg-teal-700 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-teal-800 active:scale-[0.98]"
              >
                <Camera className="h-4 w-4" aria-hidden="true" />
                Camera
              </button>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="flex min-h-[44px] items-center justify-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-2.5 text-sm font-semibold text-slate-700 transition hover:bg-slate-50 active:scale-[0.98]"
              >
                <Upload className="h-4 w-4" aria-hidden="true" />
                Gallery
              </button>
            </div>
          </div>
        )}
      </section>

      {/* Quality Gate Card */}
      {quality && (
        <section
          className={`rounded-2xl border p-4 shadow-sm ${
            quality.passed ? 'border-emerald-300 bg-emerald-50/70' : 'border-amber-300 bg-amber-50/80'
          }`}
        >
          <div className="mb-3 flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              {quality.passed ? (
                <CheckCircle2 className="h-5 w-5 text-emerald-700" aria-hidden="true" />
              ) : (
                <XCircle className="h-5 w-5 text-amber-700" aria-hidden="true" />
              )}
              <h3 className="text-sm font-semibold text-slate-900">
                Quality Gate: {quality.passed ? 'Passed' : 'Retake Recommended'}
              </h3>
            </div>
            <span
              className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                quality.passed ? 'bg-emerald-200 text-emerald-900' : 'bg-amber-200 text-amber-900'
              }`}
            >
              {quality.passed ? 'Gradable' : `${quality.issues.length} issue(s)`}
            </span>
          </div>

          <div className="grid grid-cols-2 gap-2 text-xs">
            <MetricPill
              label="Retina FOV"
              value={`${(quality.metrics.retinaCoverage * 100).toFixed(1)}%`}
              target={`≥ ${(quality.thresholds.min_retina_coverage * 100).toFixed(0)}%`}
              ok={quality.metrics.retinaCoverage >= quality.thresholds.min_retina_coverage}
            />
            <MetricPill
              label="Brightness"
              value={quality.metrics.meanBrightness.toFixed(1)}
              target={`${quality.thresholds.min_brightness}–${quality.thresholds.max_brightness}`}
              ok={
                quality.metrics.meanBrightness >= quality.thresholds.min_brightness &&
                quality.metrics.meanBrightness <= quality.thresholds.max_brightness
              }
            />
            <MetricPill
              label="Glare (Y>248)"
              value={`${(quality.metrics.overexposedFrac * 100).toFixed(1)}%`}
              target={`≤ ${(quality.thresholds.max_overexposed_frac * 100).toFixed(0)}%`}
              ok={quality.metrics.overexposedFrac <= quality.thresholds.max_overexposed_frac}
            />
            <MetricPill
              label="Focus (LapVar)"
              value={quality.metrics.laplacianVar.toFixed(1)}
              target={`≥ ${quality.thresholds.min_laplacian_var.toFixed(0)}`}
              ok={quality.metrics.laplacianVar >= quality.thresholds.min_laplacian_var}
            />
          </div>

          {!quality.passed && (
            <div className="mt-3 space-y-2.5 border-t border-amber-200 pt-3">
              <ul className="space-y-1 text-xs text-amber-950">
                {quality.retakeTips.map((tip, i) => (
                  <li key={i} className="flex items-start gap-1.5">
                    <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-700" aria-hidden="true" />
                    <span>{tip}</span>
                  </li>
                ))}
              </ul>

              <label className="flex min-h-[40px] cursor-pointer items-center gap-2 rounded-xl border border-amber-300 bg-white/80 px-3 py-2 text-xs font-medium text-slate-800">
                <input
                  type="checkbox"
                  checked={clinicianOverride}
                  onChange={(e) => setClinicianOverride(e.target.checked)}
                  className="h-4 w-4 rounded accent-amber-700"
                />
                Clinician override — proceed anyway and flag low quality
              </label>
            </div>
          )}
        </section>
      )}

      {errorMessage && (
        <div role="alert" className="rounded-xl border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-900">
          {errorMessage}
        </div>
      )}

      {statusMessage && (
        <div className="flex items-center gap-2 rounded-xl border border-teal-200 bg-teal-50 px-3.5 py-2.5 text-xs font-medium text-teal-900">
          <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
          {statusMessage}
        </div>
      )}

      <button
        type="button"
        disabled={!canAnalyze}
        onClick={handleAnalyze}
        className="flex min-h-[48px] w-full items-center justify-center gap-2 rounded-2xl bg-slate-900 px-5 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:bg-slate-300 disabled:text-slate-500"
      >
        {busy ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            Analyzing…
          </>
        ) : (
          <>
            <Sparkles className="h-4 w-4" aria-hidden="true" />
            Analyze Offline
          </>
        )}
      </button>
    </div>
  );
};

interface MetricPillProps {
  label: string;
  value: string;
  target: string;
  ok: boolean;
}

const MetricPill: React.FC<MetricPillProps> = ({ label, value, target, ok }) => (
  <div className="rounded-xl border border-white/80 bg-white/90 px-2.5 py-2">
    <div className="flex items-center justify-between text-[11px] text-slate-500">
      <span>{label}</span>
      <span className={ok ? 'font-semibold text-emerald-700' : 'font-semibold text-amber-700'}>
        {ok ? 'OK' : 'LOW'}
      </span>
    </div>
    <div className="mt-0.5 flex items-baseline justify-between">
      <span className="text-sm font-bold text-slate-900">{value}</span>
      <span className="text-[10px] text-slate-500">{target}</span>
    </div>
  </div>
);
