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
