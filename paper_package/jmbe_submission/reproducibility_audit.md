# DRScreen Reproducibility Audit (JMBE Final)

- **Target Journal:** *Journal of Medical and Biological Engineering* (JMBE), Springer Nature, Journal ID `40846`.
- **Audited Base Commit & Post-Approval Changes:** Audited branch `paper-experiments` (`ea877a6c808163752dab4ccb47c7ebfc3395ebec`), followed by user-approved referral contract unification, notification eligibility tracking, non-invasive mobile stage timing/JSON export, and protocol/UI de-identification across `pwa/src/` and `backend/app/` (with zero modifications to model weights, architectures, checkpoints, or quality-gate thresholds).

---

## 1. Independent Reproduction vs Archived Verification Ledger

| Result / Artifact | Verification Status | Details & Evidence |
|---|---|---|
| **Deployed Fold-0 `Student_KD` FP16 ONNX on IDRiD (`N=516`)** | **Independently Reproduced (100%)** | `drscreen_student_fp16.onnx` (`sha256:ca00c12c...`) re-run over all 516 raw IDRiD JPEGs matched archived Fold-0 CSV on `516/516` top-1 grades and `516/516` unified referrals (`max_logit_diff=0.0383`, `max_prob_diff=0.0080`; [`tables/idrid_fold0_fp16_repro_summary.json`](tables/idrid_fold0_fp16_repro_summary.json)). |
| **External Quality Gate (`DeepDRiD`, `N=2,000`) + Non-Fundus (`N=61`)** | **Independently Executed** | Run on downloaded `CC-BY-SA-4.0` DeepDRiD JPEGs via Python `INTER_AREA` & real Chrome `<canvas>` (`159.0.8154.112`). |
| **Quantitative CAM (`IDRiD A. Segmentation`, `N=81`)** | **Independently Executed** | Run on deployed FP16 ONNX + `head_weights.json` against `CC-BY-4.0` lesion & OD masks (`IDRiD_81_EX.tif` BGRA fix applied). |
| **Referral Replay (`APTOS` 3,662 & `IDRiD` 2,580) + Clustered Stats** | **Independently Recomputed** | Recomputed from archived full-precision prediction CSVs (`seed=42, n_boot=2000`). |
| **Software Unit, Integration, Build & Browser E2E Suites** | **Independently Executed Post-Edit** | Backend `7/7` pytest, ML `3/3` pytest, PWA TypeScript `0` errors, Vitest `16/16`, Vite build, Chrome E2E `IDRiD_028`/`111`/`003`/`138` passed (documented in [`test_execution_report.md`](test_execution_report.md)). |
| **APTOS 5-Fold PyTorch Training & ONNX CPU FP32/INT8 Bench** | **Verified Against Archived Outputs (`MISSING` Raw Weights/Imgs)** | Cross-checked raw CSVs (`splits.csv`, `metrics_summary.csv`, `onnx_benchmark.csv`, OOF & IDRiD CSVs) with `0` discrepancies; raw APTOS JPEGs, `.pt` checkpoints, training logs, and Fold-0 standalone FP32/INT8 binaries are `MISSING` locally. |
| **Physical Smartphone Latencies (Android Chrome & iOS Safari)** | **`[PENDING PHYSICAL DEVICE BENCHMARK]`** | Step-by-step protocol and fixed 13-image CC-BY reference pack delivered in [`mobile_benchmark_kit/`](mobile_benchmark_kit/); desktop Chrome emulation kept strictly separate. |

---

## 2. Cryptographic Checksums & Units (`MiB` vs `MB`)

Note on units: `ml/evaluate_ieee.py` (`L288`) and `ml/export_onnx.py` (`L62`) compute `bytes / (1024 * 1024)`, so prior table numbers (`222.75`, `16.27`, `23.77`, `11.34`, `5.71`, `3.29`) are **binary mebibytes (`MiB`)**. Both `MiB` and exact decimal `MB` are reported where byte counts are present locally:

| Artifact Path | Exact Bytes | Binary Size | Decimal Size | SHA-256 Digest | Status |
|---|---:|---:|---:|---|---|
| `pwa/public/models/drscreen_student_fp16.onnx` | 5,991,308 | **5.71 MiB** | **5.99 MB** | `ca00c12c5b235f899a628bbcfaac432871da3d7ef95d10a7f5e04ecebb44fe0c` | Active Deployed Fold-0 |
| `pwa/public/models/head_weights.json` | 107,102 | **104.59 KiB** | **107.10 KB** | `22e708350ef9386da0b49333f710c02407cdb853615f3a1c5b2ed912f51fa693` | Active Deployed CAM Head |
| `pwa/public/models/model_metadata.json` | 608 | --- | 608 B | `8c9fcb52792ad32e83932ba4b7217b2ad0e3c34f5d534022ff67e46f3cf7b3da` | `T=1.0336, t=0.493593` |
| `paper_package/fold0_release/aptos_results/splits.csv` | --- | --- | --- | `d91161213325f2a19696ffb5c4201794aff8346044d674b704ad30d0c58fbba5` | 3,662 APTOS folds |
| `ml/export_bundle/drscreen_student_fp16.onnx` | 5,991,308 | 5.71 MiB | 5.99 MB | `08aa918b569d35bba83dfee464a68a36e464cf37c77e45ed879b9e91c62114f1` | **LEGACY/STALE (Dec 21)** |

---

## 3. Environment Locks & Dataset Manifests

- Python environments frozen in [`env_lock/ml_venv_freeze.txt`](env_lock/ml_venv_freeze.txt) & [`env_lock/backend_venv_freeze.txt`](env_lock/backend_venv_freeze.txt); Node lock in `pwa/package-lock.json`.
- Dataset archive digests (`IDRiD` Zenodo ZIP MD5/SHA256, `DeepDRiD` CSV/XLSX SHA256, `APTOS` `splits.csv` SHA256): [`tables/dataset_manifests_and_hashes.json`](tables/dataset_manifests_and_hashes.json).
- Explicitly flagged **`MISSING`**: PyTorch `.pt`/`.pth` checkpoints across 5 folds, Colab per-epoch training logs, APTOS `duplicate_report.csv`, standalone 5-fold Fold-0 `fp32.onnx` / `int8.onnx` binaries, and raw APTOS Kaggle image files.
