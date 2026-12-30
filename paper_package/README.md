# DRScreen research evidence

**Current release** — [Fold 0 distilled FP16 and five-fold research outputs](fold0_release/README.md). The material below and the other original top-level reports describe the earlier baseline. Use the release folder for updated thresholds, metrics, parity status, figures and screenshots.

**Scope** — Phase 1 saved APTOS validation fold 0 results and Phase 2 software verification. This package supports screening research only. It does not establish a diagnosis, clinical safety or generalization to new populations.

1. [Results report](results_report.md) compares the saved models and separates browser behavior from the Python benchmark.
2. [Run notes](run_notes.md) document provenance, defaults and limitations. [Missing evidence](missing.md) gives expected paths.
3. [Parity](parity.md) distinguishes ONNX precision agreement from device parity. [Significance](significance.md) records which inferences the evidence supports.
4. [PWA facts](pwa_facts.md) traces each feature to code. [Tests](tests.md) contains actual commands and output. [Phone checklist](phone_test.md) is an unchanged copy.
5. [Figure index](figures.md) explains provenance and permitted interpretations. [AI tool record](tools_used.md) separates documented use from proposals.
6. [Manifest](manifest.csv) lists package payload files, sizes, SHA-256 hashes and provenance. It excludes itself to avoid a recursive checksum. The ZIP and commit hash await approval.

The source snapshot is the working tree on `paper-experiments` based on `f37e9b971019bb756633e116baca1d2439ae5aca` with the existing uncommitted Settings visibility changes. Source references resolve from the repository root. No patient records, environment files, subscription credentials, raw datasets or model binaries are bundled. Derived activation overlays retain retinal imagery. Confirm publication rights before distributing those figures.

![DRScreen processing and synchronization](figures/pipeline.png)
