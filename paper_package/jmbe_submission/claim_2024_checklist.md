# CLAIM 2024 Reporting Checklist — DRScreen JMBE Manuscript

**Guideline Reference:** Tejani AS, Klontzas ME, Gatti AA, Mongan JT, Moy L, Park SH, Kahn CE Jr, et al. *Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update.* **Radiology: Artificial Intelligence**, 2024;6(4):e240300. DOI: `10.1148/ryai.240300`.
**Target Manuscript:** [`paper/main.pdf`](../../paper/main.pdf) (`10` pages, double-anonymous) + [`paper/title_page.pdf`](../../paper/title_page.pdf) (`1` page, unblinded Title Page) + [`supplementary_material.md`](supplementary_material.md).

| Item | Section / Topic | CLAIM 2024 Requirement | Status | Verified Location (Section & Page) |
| :-: | :--- | :--- | :---: | :--- |
| **1** | Title / Abstract | Identify study of AI methodology specifying category | **Reported** | Title & Structured Abstract (p. 1) |
| **2** | Title / Abstract | Structured summary <=250 words | **Reported** | Structured Abstract: 249 words, 6 keywords (p. 1) |
| **3** | Introduction | Clinical/scientific background & intended AI role | **Reported** | Sec. 1 (pp. 1–2; pre-clinical triage aid only) |
| **4** | Introduction | Study aims, objectives & hypotheses | **Reported** | Sec. 1 (p. 2; Sec. 5 hypotheses p. 7) |
| **5** | Study Design | Prospective or retrospective design | **Reported** | Sec. 1 & 3.1 (pp. 2–3; retrospective + software verification) |
| **6** | Study Design | Study goal (triage + edge deployability) | **Reported** | Sec. 1 & 3.3 (pp. 1–3) |
| **7** | Data | Data sources (APTOS, IDRiD Grading/Seg, DeepDRiD) | **Reported** | Sec. 3.1 & Table 1 (pp. 2–3) |
| **8** | Data | Inclusion / exclusion criteria | **Reported** | Sec. 3.1 & Table 1 (p. 2; complete cohorts) |
| **9** | Data | Data preprocessing steps | **Reported** | Sec. 3.2 (p. 3; `tol=7`, pad, `224x224 INTER_AREA`, Ben Graham `sigma=10`) |
| **10** | Data | Selection of data subsets | **Reported** | Sec. 3.1 & Table 1 (p. 2; APTOS 5F, IDRiD 516, IDRiD 81, DeepDRiD 2,000, Non-fundus 61) |
| **11** | Data | De-identification methods | **Reported** | Sec. 3.1 & Declarations (pp. 2, 9; de-identified public cohorts, synthetic software tests) |
| **12** | Data | Handling missing data & missing artifacts | **Reported** | Sec. 3.1, 3.4, Sec. 6 & `reproducibility_audit.md` (pp. 2, 4, 9; `MISSING` items flagged) |
| **13** | Data | Image acquisition differences | **Reported** | Sec. 3.1 & 5 (pp. 2–3, 7–8) |
| **14** | Reference Standard | Method used to obtain reference standard | **Reported** | Sec. 1 & 3.1 (pp. 1–3; ICDR G0–G4, DeepDRiD `OQ`, IDRiD masks) |
| **15** | Reference Standard | Rationale for reference standard | **Reported** | Sec. 1 & 2 (pp. 1–2; Wilkinson 2003, Liu 2022, Porwal 2018) |
| **16** | Reference Standard | Source of reference annotations | **Reported** | Sec. 3.1 (pp. 2–3; primary dataset papers & DOIs) |
| **17** | Reference Standard | Independent test annotation | **Reported** | Sec. 3.1 (pp. 2–3; zero external tuning on IDRiD / DeepDRiD) |
| **18** | Reference Standard | Inter-/intra-rater variability | **MISSING** | Raw multi-rater per-grader labels absent in public releases; noted in Sec. 6 (p. 8) |
| **19** | Data Partitions | Partition assignment (`splits.csv`) | **Reported** | Sec. 3.1 & Table 1 (p. 2) |
| **20** | Data Partitions | Level of partition disjointness | **Reported** | Sec. 3.1 (p. 2: image/hash group on APTOS, 500-patient disjoint on DeepDRiD, IDRiD MD5 audit) |
| **21** | Testing Data | Intended sample size | **Reported** | Sec. 3.1 & Table 1 (p. 2) |
| **22** | Model | Architecture details | **Reported** | Sec. 3.2 (p. 3: ResNet-152 58.15M vs MobileNetV3-Large 4.21M) |
| **23** | Model | Software libraries & packages | **Reported** | Sec. 3.2, 3.4 & `env_lock/` (pp. 3–4; exact pip/npm locks) |
| **24** | Model | Initialization (`ImageNet-1K`, `seed=42`) | **Reported** | Sec. 3.2 (p. 3) |
| **25** | Training | Loss, optimizer, LR, sampling | **Reported** | Sec. 3.2 Eq. (2) (p. 3: Focal CE + KL + cosine align, `AdamW`, weighted sampler) |
| **26** | Training | Model selection & deployed export | **Reported** | Sec. 3.3 & 3.4 (pp. 3–4: max selection QWK; Fold-0 `Student_KD` FP16 ONNX) |
| **27** | Training | Ensembling techniques | **Reported** | Sec. 3.3 & Table 5 (pp. 3, 6: exploratory 5-fold ensemble separated from Fold-0) |
| **28** | Evaluation | Metrics & clinical safety criteria | **Reported** | Sec. 3.3–3.4 (pp. 3–4: QWK, Acc, F1, Sens/Spec, AUROC, ECE, FAR/FRR, Pointing/Energy/IoU) |
| **29** | Evaluation | Uncertainty & statistical unit | **Reported** | Sec. 3.3 (p. 3: 2,000-rep bootstrap, `seed=42`, image-clustered IDRiD, patient-clustered DeepDRiD, McNemar) |
| **30** | Evaluation | Robustness & sensitivity analysis | **Reported** | Sec. 4.2, 4.4, 4.5, Supp. S2 (pp. 5–7; MD5 dedup check, FP32/FP16/INT8, Canvas mipmap, non-fundus) |
| **31** | Evaluation | Explainability quantification | **Reported** | Sec. 3.4 & 4.5, Table 7, Fig. 7 (pp. 4, 7–8: IDRiD `N=81` vs uniform/random baselines & OD confounder) |
| **32** | Results | Internal cross-validation performance | **Reported** | Sec. 4.1, Tables 2–3, Figs. 2–3 (pp. 4–6) |
| **33** | Results | External validation performance | **Reported** | Sec. 4.2, 4.4, 4.5, Tables 3–8, Figs. 4–7 (pp. 5–8) |
| **34** | Evaluation | Clinical trial registration | **N/A** | Retrospective pre-clinical software/benchmark validation only |
| **35** | Results | Cohort flow, included/excluded counts | **Reported** | Sec. 3.1 & Table 1 (pp. 2–3) |
| **36** | Results | Clinical / demographic characteristics | **Partially Reported** | Severity/quality counts reported per cohort; age/sex metadata `MISSING` in public APTOS/IDRiD releases |
| **37** | Results | Model metrics & CIs | **Reported** | Tables 2–5, Tables 7–8 (pp. 5–7: 5-fold mean±SD, OOF/clustered 95% CIs, Fold-0 separate) |
| **38** | Results | Discrimination, calibration, subgroups | **Reported** | Sec. 4.1–4.4, Figs. 3, 5, 6 (pp. 5–8; Clarity/Artifact/Field quality, EX/HE/SE/MA breakdown) |
| **39** | Results | Failure analysis & cross-stack audit | **Reported** | Sec. 4.2–4.5, Table 6 (pp. 5–7; G3/G4 undergrading, overconfidence, 94/116/118 audit, OD hits, FAR) |
| **40** | Discussion | Study limitations & biases | **Reported** | Sec. 5 & 6 (pp. 7–9) |
| **41** | Discussion | Clinical role & non-readiness boundary | **Reported** | Sec. 1, 5, 7 (pp. 2, 7–9) |
| **42** | Other Info | Full protocol & supplementary artifacts | **Reported** | Declarations (p. 9) & `supplementary_material.md` |
| **43** | Other Info | Code, model & data availability | **Reported** | Sec. 3.1, Declarations (p. 9), Title Page (double-anonymous redaction + archive bundle) |
| **44** | Other Info | Funding & competing interests | **Pending Author Confirmation** | Declarations (p. 9), `title_page.pdf`, `MANUAL_ACTIONS_REQUIRED.md` |
