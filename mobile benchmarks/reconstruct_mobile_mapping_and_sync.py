#!/usr/bin/env python3
"""
Reconstruct 1:1 image-to-result mapping for Track B physical smartphone runs
against desktop Chrome WASM FP16 reference signatures, compute matching distances,
and verify SQLite backend synchronization + notification eligibility.
"""

from __future__ import annotations

import json
import pathlib
import sqlite3
from typing import Any

ROOT = pathlib.Path("/home/boobesh/projects/FInal_year")
MOBILE_DIR = ROOT / "mobile benchmarks"
CHROME_SIGS_PATH = MOBILE_DIR / "chrome_13_signatures.json"
REF_PACK_PATH = (
    ROOT
    / "paper_package/jmbe_submission/mobile_benchmark_kit/mobile_benchmark_reference_pack.json"
)
SQLITE_DB_PATH = pathlib.Path("/tmp/drscreen_phone_bench.db")

M1_TRACK_A = MOBILE_DIR / "mobile 1/drscreen_benchmark_history_1798635322789.json"
M1_TRACK_B = MOBILE_DIR / "mobile 1/drscreen_benchmark_history_1798635771591.json"
M2_TRACK_A = MOBILE_DIR / "mobile 2/drscreen_benchmark_history_1798635319225.json"
M2_TRACK_B = MOBILE_DIR / "mobile 2/drscreen_benchmark_history_1798635770227.json"

OUT_MATCHING_JSON = MOBILE_DIR / "track_b_matching_distances.json"
OUT_SYNC_LOG = MOBILE_DIR / "sqlite_sync_verification_log.txt"


def compute_distance(run: dict[str, Any], cand: dict[str, Any]) -> tuple[float, float, float]:
    """Compute weighted standardized distance across quality metrics and class probabilities."""
    qm = run["qualityMetrics"]
    cqm = cand["qualityMetrics"]
    d_qm = (
        abs(qm["meanBrightness"] - cqm["meanBrightness"]) / 5.0
        + abs(qm["retinaCoverage"] - cqm["retinaCoverage"]) / 0.002
        + abs(qm["laplacianVar"] - cqm["laplacianVar"]) / 50.0
    )
    d_prob = sum(abs(a - b) for a, b in zip(run["probs"], cand["probs"]))
    total_dist = d_qm + 2.0 * d_prob
    return total_dist, d_qm, d_prob


def match_device_runs(
    label: str,
    runs: list[dict[str, Any]],
    chrome_sigs: list[dict[str, Any]],
    ref_by_name: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    matched = []
    for idx, run in enumerate(runs):
        scored = []
        for cand in chrome_sigs:
            dist, d_qm, d_prob = compute_distance(run, cand)
            scored.append((dist, d_qm, d_prob, cand["filename"]))
        scored.sort(key=lambda x: x[0])
        best, second = scored[0], scored[1]
        ref = ref_by_name[best[3]]
        matched.append(
            {
                "run_index": idx,
                "clientId": run["clientId"],
                "patientCode": run["patientCode"],
                "matched_filename": best[3],
                "best_distance": round(best[0], 4),
                "best_d_quality_metrics": round(best[1], 4),
                "best_d_probs_l1": round(best[2], 4),
                "second_best_filename": second[3],
                "second_best_distance": round(second[0], 4),
                "margin_over_second": round(second[0] - best[0], 4),
                "phone_grade": run["grade"],
                "phone_referable": run["isReferable"],
                "phone_referable_score": round(run["referableScore"], 6),
                "python_expected_grade": ref["expected_grade"],
                "python_expected_referable": ref["expected_referable"],
                "python_expected_score": round(ref["expected_referable_score"], 6),
                "syncStatus": run["syncStatus"],
                "notificationEligible": run["notificationEligible"],
                "pushDeliveryEnabled": run["pushDeliveryEnabled"],
            }
        )
    return {"device": label, "run_count": len(runs), "runs": matched}


def verify_sqlite_sync(
    m1_a: dict[str, Any],
    m1_b: dict[str, Any],
    m2_a: dict[str, Any],
    m2_b: dict[str, Any],
) -> list[str]:
    lines: list[str] = []
    lines.append("=== SQLITE SYNCHRONIZATION VERIFICATION LOG ===")
    lines.append(f"Database path: {SQLITE_DB_PATH}")
    if not SQLITE_DB_PATH.exists():
        lines.append("ERROR: SQLite database file not found.")
        return lines

    conn = sqlite3.connect(str(SQLITE_DB_PATH))
    cur = conn.cursor()

    cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    tables = [row[0] for row in cur.fetchall()]
    lines.append(f"Tables: {tables}")

    cur.execute(
        """
        SELECT id, client_id, patient_code, grade, class_name,
               round(confidence, 6), referable, low_quality_override,
               round(inference_ms, 2), captured_at, synced_at
        FROM screenings
        ORDER BY synced_at ASC, id ASC
        """
    )
    rows = cur.fetchall()
    cur.execute("SELECT COUNT(*) FROM push_subscriptions")
    push_sub_count = cur.fetchone()[0]
    conn.close()

    db_by_cid = {r[1]: r for r in rows}
    m1_a_cids = {r["clientId"] for r in m1_a["runs"]}
    m1_b_cids = {r["clientId"] for r in m1_b["runs"]}
    m2_a_cids = {r["clientId"] for r in m2_a["runs"]}
    m2_b_cids = {r["clientId"] for r in m2_b["runs"]}

    lines.append(f"Total rows in screenings: {len(rows)}")
    lines.append(f"Total rows in push_subscriptions: {push_sub_count}")
    lines.append(f"Mobile 1 Track B (online) synced: {sum(c in db_by_cid for c in m1_b_cids)} / {len(m1_b_cids)}")
    lines.append(f"Mobile 2 Track B (online) synced: {sum(c in db_by_cid for c in m2_b_cids)} / {len(m2_b_cids)}")
    lines.append(f"Mobile 1 Track A (offline) premature syncs: {sum(c in db_by_cid for c in m1_a_cids)} / {len(m1_a_cids)}")
    lines.append(f"Mobile 2 Track A (offline) premature syncs: {sum(c in db_by_cid for c in m2_a_cids)} / {len(m2_a_cids)}")

    for label, data in [("Mobile 1 Track B", m1_b), ("Mobile 2 Track B", m2_b)]:
        ref_n = sum(bool(r["isReferable"]) for r in data["runs"])
        elig_n = sum(bool(r["notificationEligible"]) for r in data["runs"])
        push_n = sum(bool(r["pushDeliveryEnabled"]) for r in data["runs"])
        mismatch_n = sum(bool(r["isReferable"]) != bool(r["notificationEligible"]) for r in data["runs"])
        lines.append(
            f"{label}: isReferable={ref_n}/13, notificationEligible={elig_n}/13, "
            f"pushDeliveryEnabled={push_n}/13, referable==notifEligible mismatches={mismatch_n}"
        )

    lines.append("")
    lines.append("--- Synced SQLite Rows (26 rows, ordered by synced_at) ---")
    lines.append(
        "idx | source_device | client_id | patient_code | grade | class_name | conf | referable | lq_ovr | inf_ms | captured_at | synced_at"
    )
    for idx, r in enumerate(rows, 1):
        _, cid, pcode, grade, cname, conf, ref, lq, inf_ms, cap_at, syn_at = r
        src = "Mobile 1 (Track B)" if cid in m1_b_cids else ("Mobile 2 (Track B)" if cid in m2_b_cids else "Other")
        lines.append(
            f"{idx:02d} | {src:18s} | {cid} | {pcode} | G{grade} | {cname:12s} | "
            f"{conf:.6f} | {bool(ref)!s:5s} | {bool(lq)!s:5s} | {inf_ms:6.2f} | {cap_at} | {syn_at}"
        )
    return lines


def main() -> None:
    chrome_sigs = json.loads(CHROME_SIGS_PATH.read_text())
    ref_pack = json.loads(REF_PACK_PATH.read_text())
    ref_by_name = {x["filename"]: x for x in ref_pack["images"]}

    m1_a = json.loads(M1_TRACK_A.read_text())
    m1_b = json.loads(M1_TRACK_B.read_text())
    m2_a = json.loads(M2_TRACK_A.read_text())
    m2_b = json.loads(M2_TRACK_B.read_text())

    matching_output = {
        "distance_formula": (
            "d = |br_phone - br_chrome|/5.0 + |cov_phone - cov_chrome|/0.002 "
            "+ |lap_phone - lap_chrome|/50.0 + 2.0 * sum(|p_phone - p_chrome|)"
        ),
        "mobile_1_track_b": match_device_runs("Mobile 1 (Tecno 50s)", m1_b["runs"], chrome_sigs, ref_by_name),
        "mobile_2_track_b": match_device_runs("Mobile 2 (Infinix Hot 30)", m2_b["runs"], chrome_sigs, ref_by_name),
    }
    OUT_MATCHING_JSON.write_text(json.dumps(matching_output, indent=2))
    print(f"Wrote {OUT_MATCHING_JSON}")

    sync_lines = verify_sqlite_sync(m1_a, m1_b, m2_a, m2_b)
    OUT_SYNC_LOG.write_text("\n".join(sync_lines) + "\n")
    print(f"Wrote {OUT_SYNC_LOG}")


if __name__ == "__main__":
    main()
