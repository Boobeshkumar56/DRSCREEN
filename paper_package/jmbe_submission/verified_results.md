# Verified Experimental Results Ledger (JMBE Pre-Submission Final)

- **Bootstrap Protocol:** `n_boot = 2,000`, `seed = 42` across all analyses.
- **Zero Model Modifications:** Model weights, architectures, and APTOS-calibrated `(T, t)` were frozen; no thresholds were tuned on IDRiD or DeepDRiD.

---

## 1. APTOS 2019 Internal 5-Fold Cross-Validation (`N = 3,662`)

Source: [`tables/aptos_verified_stats.json`](tables/aptos_verified_stats.json) & [`tables/aptos_paired_comparisons.csv`](tables/aptos_paired_comparisons.csv).

| Model | QWK (5-Fold Mean $\pm$ SD) | OOF QWK [95% CI] | Acc [95% CI] | Macro-F1 [95% CI] | Ref-Sens ($t$) [CI] | Ref-Spec ($t$) [CI] | AUROC [CI] | ECE (Cal Mean / OOF) |
|---|---|---|---|---|---|---|---|---|
| `Teacher_ResNet152` | `.8820±.0142` | `.8821 [.8706,.8936]` | `.8045 [.7914,.8179]` | `.6488 [.6268,.6692]` | `.9415 [.9293,.9536]` | `.9186 [.9066,.9307]` | `.9798 [.9760,.9833]` | `.0476 / .0301` |
| `Student_Baseline` | `.8941±.0226` | `.8943 [.8836,.9049]` | `.8159 [.8025,.8293]` | `.6694 [.6477,.6900]` | `.9462 [.9342,.9572]` | `.9264 [.9151,.9375]` | `.9809 [.9773,.9844]` | `.0416 / .0158` |
| `Student_LogitOnly` | `.8919±.0186` | `.8921 [.8817,.9028]` | `.8154 [.8034,.8277]` | `.6681 [.6486,.6882]` | `.9523 [.9411,.9628]` | `.9297 [.9191,.9402]` | `.9844 [.9813,.9875]` | `.0468 / .0348` |
| `Student_FeatOnly` | `.8887±.0114` | `.8888 [.8780,.8993]` | `.8151 [.8028,.8277]` | `.6643 [.6435,.6845]` | `.9482 [.9371,.9589]` | `.9177 [.9063,.9292]` | `.9805 [.9768,.9840]` | `.0311 / .0149` |
| `Student_KD` (Hybrid) | `.8964±.0180` | `.8965 [.8859,.9068]` | `.8217 [.8086,.8346]` | `.6760 [.6546,.6966]` | `.9523 [.9410,.9626]` | `.9269 [.9150,.9388]` | `.9822 [.9787,.9856]` | `.0416 / .0276` |

**APTOS Paired `Student_KD` vs `Student_Baseline` (`N = 3,662`):**
$\Delta\text{QWK} = +0.0022$ ($[-0.0071, 0.0115], p = 0.588$), $\Delta\text{Acc} = +0.0057$ ($p = 0.307$), $\Delta\text{F1} = +0.0065$ ($p = 0.502$), $\Delta\text{AUROC} = +0.0012$ ($[-0.0012, 0.0036], p = 0.339$), $\Delta\text{Sens} = +0.0061$ ($p = 0.333$), $\Delta\text{Spec} = +0.0005$ ($p = 0.946$), $\Delta\text{ECE} = +0.0118$ ($p = 0.147$), McNemar Acc $p = 0.3167$, McNemar Ref $p = 0.4823$ (**all non-significant**).

---

## 2. IDRiD External Zero-Shot Evaluation (`516` Image-Clustered $\times 5 = 2,580$ + Fold-0 Deployed + Exploratory Ensemble)

Source: [`tables/idrid_clustered_bootstrap_stats.json`](tables/idrid_clustered_bootstrap_stats.json), [`tables/idrid_clustered_bootstrap_stats.csv`](tables/idrid_clustered_bootstrap_stats.csv), [`tables/idrid_paired_comparisons_clustered.csv`](tables/idrid_paired_comparisons_clustered.csv).

| Model / Scope | QWK (5F SD / Clust [CI]) | Acc (Mean / CI) | Macro-F1 | Ref-Sens ($t$) | Ref-Spec ($t$) | AUROC | ECE | G3 / G4 Recall |
|---|---|---|---|---|---|---|---|---|
| `Teacher_ResNet152` (5F) | `.7327±.0353` / `.7348 [.697,.769]` | `.4957 [.464,.528]` | `.4377 [.407,.469]` | `.8749 [.842,.904]` | `.8415 [.801,.882]` | `.9365 [.918,.953]` | `.1991 [.170,.230]` | `.2452 / .4290` |
| `Student_Baseline` (5F) | `.7054±.0142` / `.7058 [.661,.745]` | `.4740 [.440,.507]` | `.4204 [.388,.453]` | `.8873 [.857,.915]` | `.7793 [.734,.824]` | `.9291 [.909,.947]` | `.2083 [.178,.242]` | `.2172 / .4194` |
| `Student_LogitOnly` (5F) | `.7308±.0236` / `.7315 [.689,.766]` | `.4984 [.463,.533]` | `.4407 [.406,.475]` | `.8867 [.853,.917]` | `.8259 [.783,.868]` | `.9351 [.915,.952]` | `.2169 [.183,.251]` | `.3140 / .2903` |
| `Student_FeatOnly` (5F) | `.7130±.0229` / `.7136 [.671,.751]` | `.5012 [.468,.533]` | `.4394 [.407,.470]` | `.8960 [.867,.922]` | `.7668 [.721,.812]` | `.9289 [.909,.946]` | `.1762 [.148,.208]` | `.3570 / .3032` |
| `Student_KD` (5F) | `.7441±.0097` / `.7444 [.704,.780]` | `.5202 [.484,.556]` | `.4687 [.433,.504]` | `.8879 [.856,.916]` | `.8560 [.817,.895]` | `.9427 [.925,.959]` | `.1902 [.158,.224]` | `.3613 / .3677` |
| **Deployed `Student_KD` Fold-0 (`N=516`)** | **`0.7320 [0.6847, 0.7735]`** | **`0.5407 [0.4981, 0.5814]`** | `0.4682` | `0.8978` | `0.8912` | **`0.9507`** | `0.1753` | `0.3656 / 0.2581` |
| Exploratory `Student_KD` 5F Ensemble (`t=0.50`) | `0.7638` | `0.5446` | `0.4834` | `0.8700` | `0.9275` | `0.9502` | `0.1249` | `0.3333 / 0.3710` |

- **Clustered Paired `Student_KD` vs `Student_Baseline`:** QWK `+0.0386 (p=0.000)`, Acc `+0.0461 (p=0.000)`, F1 `+0.0482 (p=0.000)`, AUROC `+0.0136 (p=0.000)`, Spec `+0.0767 (p=0.000)`, while **Sens `+0.0006 (p=0.967)`** & **ECE `-0.0180 (p=0.113)`** are **non-significant**.
- **Clustered Paired `Student_KD` vs `Teacher_ResNet152`:** QWK `+0.0096 (p=0.333)`, AUROC `+0.0062 (p=0.074)`, ECE `-0.0089 (p=0.454)`, Sens `+0.0130 (p=0.061)`, Spec `+0.0145 (p=0.245)` (**non-significant**); Acc `+0.0244 (p=0.027)` & F1 `+0.0310 (p=0.012)`.
- **Independent ONNX FP16 Reproduction (`N=516` raw IDRiD images):** `516/516` (`100%`) top-1 & referral match vs archived Fold-0 CSV (`max_logit_diff = 0.0383`, `max_prob_diff = 0.0080`).

---

## 3. Referral Contract Replay (`Student_KD` Before vs After Fix)

Source: [`tables/referral_contract_before_after_replay.csv`](tables/referral_contract_before_after_replay.csv).
- **APTOS 5F (`3,662`):** Legacy PWA `1,575` = Unified `1,575` vs Legacy Push `1,481` -> **`94` suppressed (`94/3,662 = 2.57%`; `94/1,575 = 5.97%`)**; unified `0` discordances.
- **IDRiD 5F (`2,580`):** Python/Unified `1,573` vs Legacy PWA `1,571` (`IDRiD_248` & `IDRiD_386` Grade 2 dropped) vs Legacy Push `1,457` -> **Python-vs-Push `116` (`116/2,580 = 4.50%`; `116/1,571 = 7.38%`)**; PWA-vs-Push **`118`** (`116 + 2`, resolving the ledger transcription issue); unified `0` discordances.

---

## 4. External Quality Gate & Quantitative CAM Summary

- **DeepDRiD (`N=2,000`, 500 patients):** Python `FAR=96.33%, Sens=3.67%, Spec=99.25%`; Chrome Canvas `FAR=95.39%, Sens=4.61%, Spec=98.08%`; Laplacian variance $r=0.8599$ (`p=0.00246`, $w=1,976$-px mipmap drop `0.613x`).
- **Non-Fundus (`N=61`):** Python `FAR=75.4% (46/61)`; Canvas `FAR=68.9% (42/61)`.
- **IDRiD Segmentation (`N=81`) CAM:** Pointing Hit `0.1605` (vs `0.0160` random, `10.02x`), Energy `0.0540` (vs `0.0221`, `2.44x`), Top-20% IoU `0.0584` (vs `0.0185`, `3.16x`); Optic Disc `0.0221` energy (`4/81` peak hits); MA `0.0018`.
