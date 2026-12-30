import { messages, tamilGrades } from '../messages';
import React, { useEffect, useState } from 'react';
import {
  CheckCircle2,
  Clock,
  CloudUpload,
  Download,
  Loader2,
  RefreshCw,
} from 'lucide-react';
import { listScreenings, type ReportLanguage, type ScreeningRecord } from '../db/dexie';
import { GRADE_META } from '../db/offlineReport';
import { getPdfDownloadUrl, syncAllPendingScreenings } from '../services/syncClient';

interface HistoryQueueProps {
  apiBaseUrl: string;
  language: ReportLanguage;
  refreshSignal: number;
  onSelectRecord: (record: ScreeningRecord) => void;
  onQueueChanged: () => void;
}

type FilterMode = 'all' | 'pending' | 'synced' | 'referable';

export const HistoryQueue: React.FC<HistoryQueueProps> = ({
  apiBaseUrl,
  language,
  refreshSignal,
  onSelectRecord,
  onQueueChanged,
}) => {
  const t = messages[language];
  const [records, setRecords] = useState<ScreeningRecord[]>([]);
  const [filter, setFilter] = useState<FilterMode>('all');
  const [syncing, setSyncing] = useState(false);
  const [summaryMsg, setSummaryMsg] = useState<string | null>(null);

  const reload = async () => {
    const items = await listScreenings();
    setRecords(items);
  };

  useEffect(() => {
    void reload();
  }, [refreshSignal]);

  const handleSyncAll = async () => {
    setSyncing(true);
    setSummaryMsg(null);
    const { synced, failed } = await syncAllPendingScreenings(apiBaseUrl, language);
    await reload();
    onQueueChanged();
    if (!navigator.onLine) {
      setSummaryMsg(t.queued);
    } else if (synced === 0 && failed === 0) {
      setSummaryMsg(t.upToDate);
    } else {
      setSummaryMsg(language === 'ta'
        ? `ஒத்திசைத்த பதிவுகள் ${synced} · தோல்வி ${failed}`
        : `Synced ${synced} record(s)${failed > 0 ? `, ${failed} failed` : ''}.`);
    }
    setSyncing(false);
  };

  const pendingCount = records.filter((r) => r.syncStatus === 'pending').length;

  const filtered = records.filter((r) => {
    if (filter === 'pending') return r.syncStatus === 'pending';
    if (filter === 'synced') return r.syncStatus === 'synced';
    if (filter === 'referable') return r.isReferable;
    return true;
  });

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-bold text-slate-900">{t.queue}</h2>
          <p className="text-xs text-slate-500">
            {language === 'ta'
              ? `மொத்தம் ${records.length} · ஒத்திசைக்க வேண்டியவை ${pendingCount}`
              : `${records.length} total · ${pendingCount} pending sync`}
          </p>
        </div>
        <button
          type="button"
          onClick={handleSyncAll}
          disabled={syncing}
          className="inline-flex min-h-[40px] items-center gap-1.5 rounded-xl bg-teal-700 px-3.5 py-2 text-xs font-semibold text-white shadow-sm disabled:opacity-60"
        >
          {syncing ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
          ) : (
            <CloudUpload className="h-3.5 w-3.5" aria-hidden="true" />
          )}
          {t.syncAll}
        </button>
      </div>

      {summaryMsg && (
        <div className="rounded-xl border border-teal-200 bg-teal-50 px-3 py-2 text-xs text-teal-900">
          {summaryMsg}
        </div>
      )}

      <div className="flex gap-1.5 overflow-x-auto pb-1">
        {(
          [
            ['all', t.all],
            ['referable', t.referable],
            ['pending', t.pending],
            ['synced', t.synced],
          ] as Array<[FilterMode, string]>
        ).map(([mode, label]) => (
          <button
            key={mode}
            type="button"
            onClick={() => setFilter(mode)}
            className={`min-h-[36px] shrink-0 rounded-full px-3.5 py-1.5 text-xs font-semibold transition ${
              filter === mode
                ? 'bg-slate-900 text-white'
                : 'border border-slate-200 bg-white text-slate-600'
            }`}
          >
            {label}
          </button>
        ))}
        <button
          type="button"
          onClick={() => void reload()}
          aria-label={t.refreshList}
          className="ml-auto inline-flex min-h-[36px] w-9 shrink-0 items-center justify-center rounded-full border border-slate-200 bg-white text-slate-600"
        >
          <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
        </button>
      </div>

      {filtered.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-8 text-center">
          <p className="text-sm font-semibold text-slate-700">{t.empty}</p>
          <p className="mt-1 text-xs text-slate-500">
            {t.emptyInfo}
          </p>
        </div>
      ) : (
        <div className="space-y-2.5">
          {filtered.map((record) => {
            const gm = GRADE_META[record.grade] ?? GRADE_META[0];
            return (
              <article
                key={record.clientId}
                className="rounded-2xl border border-slate-200 bg-white p-3.5 shadow-sm"
              >
                <div className="flex items-start justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => onSelectRecord(record)}
                    className="flex flex-1 items-start gap-3 text-left"
                  >
                    <img
                      src={record.gradcamImageDataUrl}
                      alt=""
                      className="h-14 w-14 shrink-0 rounded-xl border border-slate-200 bg-black object-cover"
                    />
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="text-sm font-bold text-slate-900">
                          {record.patientCode}
                        </span>
                        <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-semibold text-slate-700">
                          {record.eye}
                        </span>
                        {record.isReferable && (
                          <span className="rounded bg-red-100 px-1.5 py-0.5 text-[10px] font-bold text-red-800">
                            {t.refer}
                          </span>
                        )}
                      </div>
                      <div className="mt-1 flex flex-wrap items-center gap-1.5">
                        <span className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${gm.badgeClass}`}>
                          G{record.grade} {language === 'ta' ? tamilGrades[record.grade] : gm.label}
                        </span>
                        <span className="text-[11px] text-slate-500">
                          {(record.confidence * 100).toFixed(0)}%
                        </span>
                      </div>
                      <p className="mt-1 text-[11px] text-slate-400">
                        {new Date(record.createdAt).toLocaleString(language === 'ta' ? 'ta-IN' : undefined)}
                      </p>
                    </div>
                  </button>

                  <div className="flex shrink-0 flex-col items-end gap-2">
                    <span
                      className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                        record.syncStatus === 'synced'
                          ? 'bg-emerald-100 text-emerald-800'
                          : 'bg-amber-100 text-amber-800'
                      }`}
                    >
                      {record.syncStatus === 'synced' ? (
                        <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                      ) : (
                        <Clock className="h-3 w-3" aria-hidden="true" />
                      )}
                      {record.syncStatus === 'synced' ? t.synced : t.pending}
                    </span>

                    {record.serverScreeningId && (
                      <a
                        href={getPdfDownloadUrl(record.serverScreeningId, apiBaseUrl)}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2 py-1 text-[11px] font-semibold text-slate-700"
                      >
                        <Download className="h-3 w-3" aria-hidden="true" />
                        PDF
                      </a>
                    )}
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
};
