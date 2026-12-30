# Manual Actions Required From Author Before JMBE Submission

> **Important:** Per strict validation rules, no institutional emails, ethics approval numbers, grant IDs, or physical smartphone benchmarks were fabricated. Please verify and complete every item below before uploading to Springer Nature (JMBE, Journal ID 40846).

## 1. Physical Smartphone Benchmarking (Android Chrome & iOS Safari)
- Automated desktop browser runs **must not** be substituted for physical smartphone measurements.
- Execute the step-by-step physical benchmark workflow documented in [mobile_benchmark_protocol.md](mobile_benchmark_protocol.md) using the fixed public retinal image pack (`mobile_benchmark_kit/mobile_benchmark_reference_pack.json`) and [benchmark_collector.html](mobile_benchmark_kit/benchmark_collector.html).
- Record separately on **Android Chrome** and **iOS Safari**:
  - Exact phone model, SoC/processor, RAM, OS version, exact browser version, app build identifier, and deployed ONNX model SHA-256 (`ca00c12c5b235f89`).
  - Cold model loading time, offline restart time (Airplane Mode), quality-gate time, preprocessing + inference + CAM generation latencies, and end-to-end screening time.
  - Both **Track A** (10 repeated timing runs -> median & p95) and **Track B** (independent diverse public retinal images -> prediction agreement & referral agreement vs Python FP16 reference).
  - Offline report generation (English & Tamil), online synchronization, duplicate-sync idempotency, and Web Push behavior.
- Export each device's JSON output (`drscreen_mobile_benchmark_<device>.json`) and update the corresponding physical-device table slots marked `[PENDING PHYSICAL DEVICE BENCHMARK]` in `paper/main.tex`.

## 2. Author Metadata & Double-Anonymous Peer Review Compliance
- **JMBE Peer-Review Policy:** *Journal of Medical and Biological Engineering* enforces **double-anonymous** peer review.
  - Prepare and upload the **Title Page** separately with full author names, institutional affiliations, ORCIDs, corresponding author email, and Acknowledgments/Funding/COI details.
  - Ensure the **Anonymized Manuscript PDF/LaTeX** uploaded for peer review strips author names, affiliations, institutional email addresses, and local hospital names if required by the Editorial Manager / SNAPP submission form. *(Check `paper/main.tex` `\author` block and anonymized toggle before uploading.)*
- Confirm exact legal spelling, affiliations, ORCID IDs, email addresses, and **CRediT Author Contributions** for all authors (`Boobesh Kumar S`, `Adithya S`, `Kishore S`, `ManiKandan S` — verify roles & emails).

## 3. Ethics Approval, Hospital Observational Visits & Consent Declarations
- Confirm whether formal institutional IRB / Ethics Committee exemption or approval protocol numbers exist for the observational workflow interviews at KG Hospital and Lotus Eye Hospital and Institute (Coimbatore, Feb 2026), or confirm that no human-subjects enrollment/patient data collection occurred (public de-identified datasets only).
- Confirm institutional permission to cite **KG Hospital** and **Lotus Eye Hospital and Institute** by name in the manuscript/clinical protocol grounding (or anonymize to "two tertiary eye/general hospitals in Coimbatore, India" if required by hospital policy / double-anonymous review).

## 4. Funding, Grants & Competing Interests
- Confirm exact funding source(s) or affirm `"This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors."`
- Confirm Competing Interests declaration for all co-authors.

## 5. Missing Historical Training Artifacts (Reproducibility Audit)
- Because Google Drive (`MyDrive`) was not mounted in the current session, the following historical training artifacts could not be retrieved locally and remain flagged **`MISSING`**:
  - PyTorch `.pt`/`.pth` checkpoints across 5 folds for all 5 architectures
  - Per-epoch training/validation loss and QWK logs (`train.log` / `history.csv`)
  - `APTOS` perceptual-hash duplicate grouping log (`duplicate_report.csv`)
  - Standalone 5-fold Fold-0 `FP32` and `QDQ INT8` `.onnx` binaries (`ml/export_bundle/` only preserves the stale Dec 21 pre-fix model; only the deployed `Student_KD` Fold-0 `FP16` binary in `pwa/public/models/` matches the current bundle)
- If these exist in your personal Google Drive (`paper_experiments/`), archive their SHA-256 checksums or release bundle alongside the code repository before camera-ready publication.

## 6. Code, Model & Dataset Release Links (CLAIM Items 42–43)
- Confirm the public repository URL (e.g., GitHub release tag or Zenodo archive DOI) to insert into `Code Availability` and `Data Availability` upon acceptance.
- Verify redistribution terms before sharing any raw cropped/overlay retinal figures publicly (APTOS 2019 Kaggle terms vs CC-BY-4.0 IDRiD vs CC-BY-SA-4.0 DeepDRiD; use IDRiD/DeepDRiD for redistributable open-license figures).
