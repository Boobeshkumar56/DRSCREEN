import {
  db,
  updateScreeningRecord,
  type ClinicalReport,
  type ReportLanguage,
  type ScreeningRecord,
} from '../db/dexie';
import { loadPreferences } from './platform';

export interface BackendHealth {
  ok: boolean;
  status?: string;
  ragProvider?: string;
  pushEnabled?: boolean;
  error?: string;
}

interface BackendRagReport {
  summary: string;
  severity_explanation: string;
  precautions: string[];
  referral_window: string;
  source: 'groq_rag' | 'template_fallback';
}

interface SyncResponse {
  screening_id: string;
  status: string;
  referable?: boolean;
  notification_eligible?: boolean;
  push_delivery_enabled?: boolean;
  rag_report?: BackendRagReport | null;
}

function toClinicalReport(
  payload: BackendRagReport,
  language: ReportLanguage,
): ClinicalReport {
  return {
    summary: payload.summary,
    severityExplanation: payload.severity_explanation,
    precautions: Array.isArray(payload.precautions) ? payload.precautions : [],
    referralWindow: payload.referral_window,
    source: payload.source,
    language,
    generatedAt: new Date().toISOString(),
  };
}

export async function checkBackendHealth(apiBaseUrl: string): Promise<BackendHealth> {
  try {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 5000);
    const res = await fetch(`${apiBaseUrl}/health`, { signal: controller.signal });
    window.clearTimeout(timer);

    if (!res.ok) {
      return { ok: false, error: `HTTP ${res.status}` };
    }
    const data = (await res.json()) as {
      status?: string;
      rag_provider?: string;
      push_enabled?: boolean;
    };
    return {
      ok: data.status === 'ok',
      status: data.status,
      ragProvider: data.rag_provider,
      pushEnabled: data.push_enabled,
    };
  } catch (err) {
    return {
      ok: false,
      error: err instanceof Error ? err.message : 'Backend unreachable',
    };
  }
}

export async function syncScreeningRecord(
  record: ScreeningRecord,
  apiBaseUrl: string,
  language: ReportLanguage = 'en',
): Promise<{
  ok: boolean;
  error?: string;
  serverScreeningId?: string;
  ragReport?: ClinicalReport;
  notificationEligible?: boolean;
  pushDeliveryEnabled?: boolean;
}> {
  if (!navigator.onLine) {
    return { ok: false, error: 'Offline — queued locally for sync.' };
  }

  try {
    const body = {
      client_id: record.clientId,
      clinic_id: record.clinicId ?? loadPreferences().clinicId,
      patient_code: record.patientCode,
      age: record.age,
      diabetes_years: record.diabetesYears,
      hba1c: record.hba1c ?? null,
      eye: record.eye,
      grade: record.grade,
      class_name: record.className,
      probs: record.probs,
      confidence: record.confidence,
      referable: record.isReferable,
      low_quality_override: record.lowQualityOverride,
      quality_metrics: {
        retina_coverage: record.qualityMetrics.retinaCoverage,
        mean_brightness: record.qualityMetrics.meanBrightness,
        overexposed_frac: record.qualityMetrics.overexposedFrac,
        laplacian_var: record.qualityMetrics.laplacianVar,
      },
      inference_ms: record.inferenceMs,
      captured_at: record.createdAt,
      gradcam_thumbnail_b64: record.gradcamImageDataUrl,
      language,
    };

    const res = await fetch(`${apiBaseUrl}/api/v1/screenings/sync`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });

    if (!res.ok) {
      const msg = `Sync failed (HTTP ${res.status})`;
      await updateScreeningRecord(record.clientId, { lastSyncError: msg });
      return { ok: false, error: msg };
    }

    const data = (await res.json()) as SyncResponse;
    const ragReport = data.rag_report ? toClinicalReport(data.rag_report, language) : undefined;

    await updateScreeningRecord(record.clientId, {
      syncStatus: 'synced',
      serverScreeningId: data.screening_id,
      ragReport,
      notificationEligible: data.notification_eligible,
      pushDeliveryEnabled: data.push_delivery_enabled,
      lastSyncError: undefined,
    });

    return {
      ok: true,
      serverScreeningId: data.screening_id,
      ragReport,
      notificationEligible: data.notification_eligible,
      pushDeliveryEnabled: data.push_delivery_enabled,
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Network error during sync';
    await updateScreeningRecord(record.clientId, { lastSyncError: msg });
    return { ok: false, error: msg };
  }
}

let syncAllInFlight: Promise<{ synced: number; failed: number }> | null = null;

export async function syncAllPendingScreenings(
  apiBaseUrl: string,
  language: ReportLanguage = 'en',
): Promise<{ synced: number; failed: number }> {
  if (!navigator.onLine) {
    return { synced: 0, failed: 0 };
  }
  if (syncAllInFlight) {
    return syncAllInFlight;
  }

  syncAllInFlight = (async () => {
    const pending = await db.screenings.where('syncStatus').equals('pending').toArray();
    let synced = 0;
    let failed = 0;

    for (const record of pending) {
      const result = await syncScreeningRecord(record, apiBaseUrl, language);
      if (result.ok) synced++;
      else failed++;
    }
    return { synced, failed };
  })().finally(() => {
    syncAllInFlight = null;
  });

  return syncAllInFlight;
}

export async function requestRagReport(
  serverScreeningId: string,
  language: ReportLanguage,
  apiBaseUrl: string,
): Promise<ClinicalReport | null> {
  if (!navigator.onLine) return null;
  const res = await fetch(`${apiBaseUrl}/api/v1/reports/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ screening_id: serverScreeningId, language }),
  });
  if (!res.ok) return null;
  const data = (await res.json()) as BackendRagReport;
  return toClinicalReport(data, language);
}

export function getPdfDownloadUrl(serverScreeningId: string, apiBaseUrl: string): string {
  return `${apiBaseUrl}/api/v1/reports/${encodeURIComponent(serverScreeningId)}/pdf`;
}
