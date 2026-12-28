# DRScreen Experiment Run Notes

## Method Change: Duplicate Detection (APTOS 2019)

### Original Method (`ml/src/dataset.py`, initial `paper-experiments` commit)
- Exact duplicates: MD5 of raw image file bytes.
- Near duplicates: 64-bit DCT pHash computed on the **uncropped** grayscale image with Hamming distance threshold `<= 6`, grouped transitively via Union-Find.
- **Observed failure:** Uncropped fundus images share large black scanner borders, causing unrelated images to have similar low-frequency DCT hashes. At `phash_threshold = 6`, transitive Union-Find chained **1,123 images** into a single group (`2,185` redundant images across `197` groups), skewing `fold0` to `test = 1,123` (30.7%) and `selection = 1,123` in `fold1..fold4`.

### Updated Two-Stage Method (Visual-Evidence Only)
1. **Exact MD5:** Keep all exact MD5 matches automatically.
2. **Cropped Plain-Resized pHash Candidates:** Crop dark borders (`crop_image_from_gray(rgb, tol=7)`), pad to square (`pad_to_square`), resize to `224 x 224` (`cv2.INTER_AREA`, **plain RGB, not Ben Graham**), convert to grayscale, and compute 64-bit DCT pHash. Treat pairs with `phash_dist <= K` as candidates only.
3. **Second-Stage Confirmation:** Confirm each candidate pair using **SSIM** (and record Pearson correlation `r`) on the aligned `224 x 224` grayscale crops.
4. **Threshold Sweep (APTOS 2019, `N = 3,662`):**
   - `d <= 2, SSIM >= 0.90`: `133` multi-image groups, `142` redundant images, `max_size = 4`, `37` conflicting-label groups.
   - `d <= 4, SSIM >= 0.90`: `155` multi-image groups, `182` redundant images, `max_size = 5`, `48` conflicting-label groups.
   - `d <= 6, SSIM >= 0.90`: `167` multi-image groups, `274` redundant images, `max_size = 21`, `61` conflicting-label groups.
   - `d <= 4, SSIM >= 0.85`: `222` multi-image groups, `617` redundant images, `max_size = 165`, `81` conflicting-label groups (chaining begins below `SSIM = 0.90`).
   - **Visual-evidence review:** SSIM 0.80 and 0.90 produced false matches on visual review of `candidate_pairs_contact_sheet.png`.
   - **Locked rule (approved after visual review of `largest_group_ssim_098.png`):**
     `MD5 match OR (phash_dist <= 4 AND SSIM >= 0.98)` on cropped plain-resized `224 x 224` grayscale images (`dataset.py`, `prepare_datasets.py`).
     - Confirmed pairs: `148` (`134` MD5 + `14` pHash+SSIM).
     - Multi-image groups: `131`, redundant images: `139`, max group size: `4`.
     - Conflicting-label groups: **`37`** (all original `diagnosis` labels preserved unchanged).
     - Non-MD5 pairs with `d <= 8` and `0.95 <= SSIM < 0.98`: **`0`** (no missed near-duplicates in `[0.95, 0.98)`).
     - Per-fold split sizes: `train = 2343–2344`, `selection = 293–294`, `calibration = 293`, `test = 732–733`, stratified cleanly across grades `0–4`.
- **Cached PNGs:** All `3,662` pre-cached `224 x 224` Ben-Graham PNGs in `cache_aptos` are keyed by `image_id` and preserved unchanged.

## Fold 0 Completion (APTOS 2019, `splits_cached.csv`)
- **Split verification:** `0` image leaks and `0` duplicate-group leaks across all 5 folds (`fold0`: `train=2343, selection=293, calibration=293, test=733`).
- **Outer Test (`APTOS_test_f0`, 733 images, evaluated once):**
  - `Teacher_ResNet152`: QWK `0.8861`, Acc `0.8240`, Macro-F1 `0.6905`, Ref-AUROC `0.9806`; calibrated (`T=1.0307`, `t=0.2536`) Ref-Sens `0.9664` (`0.9094` at `t=0.5`), Ref-Spec `0.9034` (`0.9425` at `t=0.5`), ECE `0.0369` (`0.0445` uncal).
  - `Student_Baseline`: QWK `0.9025`, Acc `0.8008`, Macro-F1 `0.6826`, Ref-AUROC `0.9848`; calibrated (`T=0.9128`, `t=0.5171`) Ref-Sens `0.9228` (`0.9262` at `t=0.5`), Ref-Spec `0.9448`, ECE `0.0431` (`0.0406` uncal).
  - `Student_KD`: QWK `0.9109`, Acc `0.8267`, Macro-F1 `0.6831`, Ref-AUROC `0.9857`; calibrated (`T=1.0336`, `t=0.4936`) Ref-Sens `0.9530` (`0.9530` at `t=0.5`), Ref-Spec `0.9241` (`0.9264` at `t=0.5`), ECE `0.0540` (`0.0598` uncal).

## 5-Fold APTOS 2019 Results (All 5 Folds Complete)
- **Mean ± SD across 5 folds (calibrated):**
  - `Teacher_ResNet152`: QWK `0.8820 ± 0.0142`, Acc `0.8045 ± 0.0222`, Macro-F1 `0.6476 ± 0.0303`, Ref-Sens(`t`) `0.9415 ± 0.0148`, Ref-Spec(`t`) `0.9186 ± 0.0230`, Ref-AUROC `0.9802 ± 0.0073`, ECE `0.0476 ± 0.0175`.
  - `Student_Baseline`: QWK `0.8941 ± 0.0226`, Acc `0.8160 ± 0.0308`, Macro-F1 `0.6674 ± 0.0521`, Ref-Sens(`t`) `0.9462 ± 0.0140`, Ref-Spec(`t`) `0.9264 ± 0.0249`, Ref-AUROC `0.9811 ± 0.0063`, ECE `0.0416 ± 0.0044`.
  - `Student_KD`: QWK `0.8964 ± 0.0180`, Acc `0.8217 ± 0.0208`, Macro-F1 `0.6764 ± 0.0362`, Ref-Sens(`t`) `0.9523 ± 0.0083`, Ref-Spec(`t`) `0.9269 ± 0.0129`, Ref-AUROC `0.9826 ± 0.0068`, ECE `0.0416 ± 0.0104`.
- **Pooled OOF (`N = 3,662`) Significance (`Student_KD` vs `Student_Baseline`):**
  - Paired group-bootstrap $\Delta$QWK = `+0.0023` (`[-0.0070, 0.0111]`, $p = 0.624$); $\Delta$Ref-AUROC = `+0.0012` (`[-0.0012, 0.0037]`, $p = 0.327$).
  - McNemar 5-class accuracy: `189` vs `210`, $p = 0.3167$; referral at `t`: `77` vs `87`, $p = 0.4823$; referral at `0.5`: `87` vs `93`, $p = 0.7095$.

## 5-Fold IDRiD External Test Results (`N = 516`, 413 train + 103 test, Zero-Shot)
- **Mean ± SD across 5 fold models (calibrated with APTOS-fitted $T, t$):**
  - `Teacher_ResNet152`: QWK `0.6078 ± 0.0317`, Acc `0.4570 ± 0.0163`, Macro-F1 `0.3946 ± 0.0106`, Ref-Sens(`t`) `0.8885 ± 0.0375`, Ref-Spec(`t`) `0.7109 ± 0.0367`, Ref-Sens(`0.5`) `0.8341 ± 0.0308`, Ref-Spec(`0.5`) `0.7679 ± 0.0218`, Ref-AUROC `0.8577 ± 0.0091`, ECE `0.2357 ± 0.0214`.
  - `Student_Baseline`: QWK `0.5909 ± 0.0263`, Acc `0.4423 ± 0.0287`, Macro-F1 `0.3760 ± 0.0168`, Ref-Sens(`t`) `0.9053 ± 0.0244`, Ref-Spec(`t`) `0.6674 ± 0.0442`, Ref-Sens(`0.5`) `0.8719 ± 0.0017`, Ref-Spec(`0.5`) `0.7213 ± 0.0336`, Ref-AUROC `0.8536 ± 0.0086`, ECE `0.2417 ± 0.0196`.
  - `Student_KD`: QWK `0.6288 ± 0.0169`, Acc `0.4814 ± 0.0177`, Macro-F1 `0.4205 ± 0.0093`, Ref-Sens(`t`) `0.9077 ± 0.0163`, Ref-Spec(`t`) `0.7192 ± 0.0330`, Ref-Sens(`0.5`) `0.8830 ± 0.0255`, Ref-Spec(`0.5`) `0.7523 ± 0.0139`, Ref-AUROC `0.8669 ± 0.0101`, ECE `0.2279 ± 0.0142`.

## Step 5: ONNX Export & 50-Image Python/TypeScript Parity (Fold 0 `Student_KD`)
- **ONNX Benchmark (CPU, `intra_op_num_threads=4`, Fold 0 `APTOS_test_f0`):**
  - `drscreen_student_fp32.onnx`: `11.34 MB`, mean `30.95 ms` (p95 `42.37 ms`), QWK `0.9109`, Acc `0.8267`, Ref-Sens `0.9530`, Ref-AUROC `0.9857`, `top1_match_vs_fp32 = 1.0`.
  - `drscreen_student_fp16.onnx`: `5.71 MB`, mean `68.11 ms` (p95 `79.62 ms`), QWK `0.9113`, Acc `0.8281`, Ref-Sens `0.9530`, Ref-AUROC `0.9857`, `top1_match_vs_fp32 = 0.9986`, `max_logit_diff = 0.0297`.
  - `drscreen_student_int8.onnx`: `3.29 MB`, mean `44.69 ms` (p95 `60.69 ms`), QWK `0.8735`, Acc `0.7926`, Ref-Sens `0.9765`, Ref-AUROC `0.9799`, `top1_match_vs_fp32 = 0.8322`, `max_logit_diff = 3.5206`.
- **Python vs TypeScript Preprocessing Parity (50 non-IDRiD APTOS images):**
  - Pixel exact-match fraction: `0.7895` (`mean abs diff = 6.2777`, `max = 255`), Tensor `mean abs diff = 0.108673` (`max = 4.464286`), ONNX `logit max abs diff = 1.127477`, **ONNX top-1 prediction agreement: `98.00%` (`49/50`)**.

## 5-Fold Ablations (`Student_LogitOnly` and `Student_FeatOnly`, Mean ± SD)
- **APTOS 2019 (5-fold outer test, calibrated):**
  - `Student_LogitOnly`: QWK `0.8919 ± 0.0186`, Acc `0.8154 ± 0.0289`, Macro-F1 `0.6667 ± 0.0432`, Ref-Sens(`t`) `0.9522 ± 0.0131`, Ref-Spec(`t`) `0.9296 ± 0.0142`, Ref-AUROC `0.9849 ± 0.0081`, ECE `0.0468 ± 0.0155`.
  - `Student_FeatOnly`: QWK `0.8887 ± 0.0114`, Acc `0.8151 ± 0.0120`, Macro-F1 `0.6606 ± 0.0343`, Ref-Sens(`t`) `0.9482 ± 0.0197`, Ref-Spec(`t`) `0.9177 ± 0.0241`, Ref-AUROC `0.9810 ± 0.0066`, ECE `0.0311 ± 0.0065`.
- **IDRiD Zero-Shot (`N = 516`, 5-fold mean ± SD, calibrated):**
  - `Student_LogitOnly`: QWK `0.6193 ± 0.0271`, Acc `0.4705 ± 0.0059`, Macro-F1 `0.4033 ± 0.0158`, Ref-Sens(`t`) `0.9114 ± 0.0081`, Ref-Spec(`t`) `0.6943 ± 0.0172`, Ref-AUROC `0.8619 ± 0.0080`, ECE `0.2418 ± 0.0169`.
  - `Student_FeatOnly`: QWK `0.6060 ± 0.0196`, Acc `0.4667 ± 0.0181`, Macro-F1 `0.3912 ± 0.0151`, Ref-Sens(`t`) `0.9139 ± 0.0138`, Ref-Spec(`t`) `0.6653 ± 0.0433`, Ref-AUROC `0.8531 ± 0.0068`, ECE `0.2137 ± 0.0220`.

## IDRiD Label Audit, Visual Comparison & Confusion Matrices
- **Label mapping verification:** `516/516` IDRiD images matched official raw CSVs (`a. IDRiD_Disease Grading_Training Labels.csv` + `b. IDRiD_Disease Grading_Testing Labels.csv`, keyed by `(split_tag, image_id)` since `IDRiD_001`–`IDRiD_103` appear in both sets); `20/20` random sample logged in `results_idrid/idrid_label_verification_20.csv`.
- **Visual comparison sheet:** `results_idrid/idrid_vs_aptos_sheet.png` (raw & Ben-Graham preprocessed IDRiD beside APTOS across Grades 0–4).
- **Confusion matrices (300 dpi, pooled 5 fold models `N = 2,580`):** Saved in `results_idrid/` for all 5 models (`Teacher_ResNet152`, `Student_Baseline`, `Student_LogitOnly`, `Student_FeatOnly`, `Student_KD`).

## TypeScript Preprocessing Parity Fix (Before vs. After on 50 APTOS Images)
- **Execution environment:** Ran `preprocessFundusPixels` in **Node.js** (`esbuild` + `pwa/scripts/compare_preprocess.mjs`), not in a real browser `<canvas>`.
- **Root cause of `pixel_max_abs_diff = 255`:** On real APTOS images with isolated border specks (`all_cols_nonempty=False` on `005b95c28852`), Python's `np.ix_(mask.any(1), mask.any(0))` drops all-black columns/rows between the speck and the retina, whereas TypeScript's bounding box kept them (shifting the crop). Fixed in `pwa/src/ml/preprocess.ts` via `cropMaskAndPadToSquare` using OpenCV's 14-bit fixed-point `RGB2GRAY` (`(R*4899 + G*9617 + B*1868 + 8192) >> 14`) and exact row/col mask filtering.
- **Before vs. After (50 non-IDRiD APTOS images):**
  - Pixel max abs diff: `255` -> **`4`** (mean `6.2777` -> **`0.0734`**)
  - Pixel exact-match fraction: `0.7895` -> **`0.9816`**
  - Tensor max abs diff: `4.464286` -> **`0.070028`** (mean `0.108673` -> **`0.001271`**)
  - ONNX logit max abs diff: `1.127477` -> **`0.114354`**
  - ONNX top-1 prediction agreement: `98.00%` (`49/50`) -> **`98.00%` (`49/50`)**

## IDRiD Cache Collision Bug Fix & Old vs. New Metrics (`516` Unique Images)
- **Bug found:** `ml/scripts/prepare_datasets.py:21` wrote `cache_dir / f"{row['dataset']}_{row['image_id']}.png"`. Because `IDRiD_001`–`IDRiD_103` appear in both `a. Training Set` and `b. Testing Set`, only `413` unique cached files were created for `516` rows (Testing Set rows evaluated Training Set images `IDRiD_001`–`IDRiD_103`).
- **Fix:** Updated `pre_cache_split` to use `f"{row['dataset']}_{idx:05d}_{row['image_id']}.png"` with `assert len(set(new_paths)) == len(df)`, rebuilt into `/content/data_processed/cache_idrid_unique` (`516` unique paths), and re-evaluated all 5 models × 5 folds (no retraining/tuning).
- **Old (413 colliding) -> New (516 unique) Calibrated 5-Fold Mean ± SD:**
  - `Teacher_ResNet152`: QWK `0.6078 -> 0.7326 ± 0.0353`, Acc `0.4570 -> 0.4957 ± 0.0149`, Macro-F1 `0.3946 -> 0.4326 ± 0.0108`, Ref-AUROC `0.8577 -> 0.9382 ± 0.0119`.
  - `Student_Baseline`: QWK `0.5909 -> 0.7054 ± 0.0141`, Acc `0.4423 -> 0.4740 ± 0.0344`, Macro-F1 `0.3760 -> 0.4148 ± 0.0210`, Ref-AUROC `0.8536 -> 0.9293 ± 0.0117`.
  - `Student_LogitOnly`: QWK `0.6193 -> 0.7308 ± 0.0236`, Acc `0.4705 -> 0.4984 ± 0.0126`, Macro-F1 `0.4033 -> 0.4358 ± 0.0214`, Ref-AUROC `0.8619 -> 0.9371 ± 0.0073`.
  - `Student_FeatOnly`: QWK `0.6060 -> 0.7130 ± 0.0229`, Acc `0.4667 -> 0.5012 ± 0.0266`, Macro-F1 `0.3912 -> 0.4288 ± 0.0225`, Ref-AUROC `0.8531 -> 0.9302 ± 0.0082`.
  - `Student_KD`: QWK `0.6288 -> 0.7441 ± 0.0097`, Acc `0.4814 -> 0.5202 ± 0.0132`, Macro-F1 `0.4205 -> 0.4658 ± 0.0092`, Ref-Sens(`t`) `0.9077 -> 0.8879 ± 0.0171` (Spec `0.7192 -> 0.8560 ± 0.0517`), Ref-AUROC `0.8669 -> 0.9438 ± 0.0088`, ECE `0.2279 -> 0.1924 ± 0.0097`.

## Disagreeing Parity Image (`00e4ddff966a`) & Real Chromium (Playwright) FP16 Parity
- **Disagreeing image (`00e4ddff966a`):**
  - Python: `pred = 1`, `referral_flag = False`, `probs = [0.0113, 0.4987, 0.4777, 0.0046, 0.0076]`
  - TypeScript: `pred = 2`, `referral_flag = True`, `probs = [0.0107, 0.4837, 0.4939, 0.0044, 0.0073]`
  - (`pixel_max_abs_diff = 4`, `pixel_exact_match_frac = 0.962485`, `logit_max_abs_diff = 0.064099`)
- **Real Chromium (Playwright) built PWA (`pwa/dist`, `drscreen_student_fp16.onnx`, 50 non-IDRiD APTOS images):**
  - Pixel max abs diff: `4` (mean `0.0734`), pixel exact-match fraction: `0.9816`
  - Tensor max abs diff: `0.070028` (mean `0.001271`), FP16 ONNX logit max abs diff: `0.114258`
  - Top-1 grade agreement: `98.00%` (`49/50`), Referral-flag agreement: `98.00%` (`49/50`)

## IDRiD 5-Fold Ensemble Analysis (Separate from Per-Fold Means, `N = 516` Unique Images)
- **Method:** Calibrated probabilities (`p0..p4`) averaged per image across the 5 fold models; paired image bootstrap (`n_boot = 2,000`, `seed = 42`).
- **Ensemble metrics (`N = 516`):**
  - `Teacher_ResNet152`: QWK `0.7758`, Acc `0.5426`, Macro-F1 `0.4838`, Ref-AUROC `0.9475`, ECE `0.1064`
  - `Student_Baseline`: QWK `0.7421`, Acc `0.5097`, Macro-F1 `0.4403`, Ref-AUROC `0.9383`, ECE `0.1245`
  - `Student_LogitOnly`: QWK `0.7406`, Acc `0.5233`, Macro-F1 `0.4658`, Ref-AUROC `0.9437`, ECE `0.1513`
  - `Student_FeatOnly`: QWK `0.7449`, Acc `0.5252`, Macro-F1 `0.4509`, Ref-AUROC `0.9428`, ECE `0.0950`
  - `Student_KD`: QWK `0.7638`, Acc `0.5446`, Macro-F1 `0.4834`, Ref-AUROC `0.9502`, ECE `0.1249`
- **Paired bootstrap (`Student_KD` vs. `Student_Baseline`, ensemble):**
  - $\Delta$QWK = `+0.0218` (`95% CI: [-0.0012, 0.0442]`, $p = 0.068$)
  - $\Delta$Ref-AUROC = `+0.0118` (`95% CI: [0.0054, 0.0190]`, $p < 0.0005$ (`0/2000` bootstrap crossovers))
- **Confusion matrices exported (300 dpi):** `cm_Student_Baseline_IDRiD_ensemble_516.png`, `cm_Student_KD_IDRiD_ensemble_516.png`, `cm_Student_Baseline_IDRiD_5fold_pooled_fixed.png`, `cm_Student_KD_IDRiD_5fold_pooled_fixed.png`.
