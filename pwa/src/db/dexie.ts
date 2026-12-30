import Dexie, { type Table } from 'dexie';
import type { QualityMetrics } from '../ml/qualityGate';

export type EyeSide = 'OD' | 'OS';
export type SyncStatus = 'pending' | 'synced';
export type ReportLanguage = 'en' | 'ta';

export interface ClinicalReport {
  summary: string;
  severityExplanation: string;
  precautions: string[];
  referralWindow: string;
  source: 'offline_template' | 'groq_rag' | 'template_fallback';
  language: ReportLanguage;
  generatedAt: string;
}

export interface StageTimings {
  qualityGateMs: number;
  preprocessMs: number;
  inferenceMs: number;
  camMs: number;
  offlineReportMs: number;
  endToEndMs: number;
  modelLoadMs?: number;
  startupToReadyMs?: number;
  buildVersion?: string;
}

export interface ScreeningRecord {
  clinicId?: string;
  id?: number;
  clientId: string; // UUID generated client-side for idempotent sync
  serverScreeningId?: string;
  patientCode: string; // e.g., PHC-2026-0042 (no PII)
  age: number;
  diabetesYears: number;
  eye: EyeSide;
  hba1c?: number;
  grade: number; // 0..4
  className: string;
  probs: number[]; // float[5]
  confidence: number;
  referableScore: number;
  isReferable: boolean;
  lowQualityOverride: boolean;
  qualityMetrics: QualityMetrics;
  inferenceMs: number;
  stageTimings?: StageTimings;
  notificationEligible?: boolean;
  pushDeliveryEnabled?: boolean;
  preprocessedImageDataUrl: string;
  gradcamImageDataUrl: string;
  gradcamHeatmap7x7?: number[];
  offlineReport: ClinicalReport;
  ragReport?: ClinicalReport;
  syncStatus: SyncStatus;
  lastSyncError?: string;
  createdAt: string;
}

export class DRScreenDB extends Dexie {
  screenings!: Table<ScreeningRecord, number>;

  constructor() {
    super('drscreen_offline_db');
    this.version(1).stores({
      screenings: '++id, &clientId, patientCode, grade, isReferable, syncStatus, createdAt',
    });
  }
}

export const db = new DRScreenDB();

export function generateClientId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, (c) => {
    const r = (Math.random() * 16) | 0;
    const v = c === 'x' ? r : (r & 0x3) | 0x8;
    return v.toString(16);
  });
}

export async function saveScreeningRecord(record: ScreeningRecord): Promise<number> {
  return db.screenings.add(record);
}

export async function listScreenings(): Promise<ScreeningRecord[]> {
  return db.screenings.orderBy('createdAt').reverse().toArray();
}

export async function getScreeningByClientId(clientId: string): Promise<ScreeningRecord | undefined> {
  return db.screenings.where('clientId').equals(clientId).first();
}

export async function updateScreeningRecord(
  clientId: string,
  changes: Partial<ScreeningRecord>,
): Promise<number> {
  return db.screenings.where('clientId').equals(clientId).modify(changes);
}

export async function countPendingScreenings(): Promise<number> {
  return db.screenings.where('syncStatus').equals('pending').count();
}
