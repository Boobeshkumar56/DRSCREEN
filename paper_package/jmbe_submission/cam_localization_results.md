# Quantitative Class Activation Map (CAM) Evaluation (`IDRiD A. Segmentation`, $N = 81$)

- **Evaluated Binary:** Deployed Fold-0 `Student_KD` FP16 ONNX (`pwa/public/models/drscreen_student_fp16.onnx`, `sha256:ca00c12c...`) + GAP weights (`pwa/public/models/head_weights.json`), reproducing the client's exact zero-backprop $7\times 7$ ReLU classifier-weighted activation map upsampled bilinearly to $224\times 224$.
- **Ground-Truth Dataset:** All `81` images in IDRiD `A. Segmentation` (`54` Train, `27` Test; `CC-BY-4.0`) with union masks across MA (`81`), HE (`80`), EX (`81`), and SE (`40`), plus non-lesion Optic Disc (`OD`, `81`) masks.
- **Mask Alignment:** Both fundus images and segmentation masks underwent identical threshold crop (`tol=7`), square zero-padding, and `224x224` resize (`INTER_AREA` / `INTER_NEAREST`). `IDRiD_81_EX.tif` (the sole 4-channel BGRA `[0,0,0,255]` TIFF mask in IDRiD) was sliced to color channels `[:, :, :3]` to eliminate alpha-channel false foreground.
- **Disclaimer:** CAM heatmaps provide coarse spatial interpretability only and **must not** be described or used as lesion segmentation.

---

## 1. Quantitative Results Across All 81 Images (`n_boot = 2,000, seed = 42`)

| Metric | Deployed FP16 CAM Mean [95% CI] | Uniform Spatial Baseline | Random $7\times 7$ ReLU Baseline (500 draws) | Enrichment vs Random |
|---|---|---|---|---|
| **Pointing-Game Hit Rate** | **0.1605** `[0.0864, 0.2469]` | 0.0222 | 0.0160 | **10.02x** |
| **Energy Inside Lesion Mask** | **0.0540** `[0.0436, 0.0655]` | 0.0222 | 0.0221 | **2.44x** |
| **Top-20% Activation IoU** | **0.0584** `[0.0472, 0.0705]` | 0.0188 | 0.0185 | **3.16x** |

*Split stratification:*
- `IDRiD A. Test` ($n = 27$): Pointing Hit `0.3333 [0.1843, 0.5185]` (17.79x random), Energy `0.0674 [0.0472, 0.0899]` (2.87x), Top-20% IoU `0.0704 [0.0490, 0.0963]` (3.52x).
- `IDRiD A. Train` ($n = 54$): Pointing Hit `0.0741 [0.0185, 0.1481]` (5.05x), Energy `0.0474 [0.0362, 0.0598]` (2.21x), Top-20% IoU `0.0524 [0.0404, 0.0656]` (2.96x).
- Referable-predicted subset (`pred_referable`, $n = 72$): Pointing Hit `0.1806 [0.0972, 0.2778]`, Energy `0.0603 [0.0495, 0.0727]`, Top-20% IoU `0.0652 [0.0535, 0.0785]`.

---

## 2. Per-Lesion Breakdown & Optic Disc Confounder Audit

| Structure / Mask | $n$ | Energy Fraction Mean [95% CI] | Pointing-Game Hit Rate [95% CI] | Interpretation |
|---|---:|---|---|---|
| **Hard Exudates (`EX`)** | 81 | **0.0293** `[0.0211, 0.0387]` | --- | Strongest localized signal |
| **Hemorrhages (`HE`)** | 80 | **0.0190** `[0.0131, 0.0257]` | --- | Moderate lesion energy |
| **Soft Exudates (`SE`)** | 40 | **0.0086** `[0.0058, 0.0122]` | --- | Diffuse cotton-wool signal |
| **Microaneurysms (`MA`)** | 81 | **0.0018** `[0.0015, 0.0021]` | --- | Punctate MAs fall below $7\times 7$ ($32\times 32\text{-px}$) receptive resolution |
| **Optic Disc (`OD`, non-lesion)** | 81 | **0.0221** `[0.0186, 0.0259]` | **0.0494** (`4/81`) `[0.0123, 0.0988]` | Non-lesion anatomical confounder (`IDRiD_36`, `IDRiD_41`, `IDRiD_70`, `IDRiD_76`) |

**Representative Cases (see Figure [`figures/fig7_activation_maps_quant.png`](figures/fig7_activation_maps_quant.png)):**
- **Successes:** `IDRiD_66` (Test G2: Hit=1, Energy=0.2129, IoU=0.2515), `IDRiD_55` (Test G2: Hit=1, Energy=0.1778, IoU=0.2249), `IDRiD_61` (Test G4: Hit=1, Energy=0.2004, IoU=0.2050), `IDRiD_81` (Test G3: Hit=1, Energy=0.1411, IoU=0.1296).
- **Failures:** `IDRiD_36` (Pred G1: Hit=0, Lesion Energy=0.0052, OD Peak Hit=1, OD Energy=0.0924), `IDRiD_80` (Test G1: Hit=0, Energy=0.0005, OD Energy=0.0547), `IDRiD_52` (Train Pred G0 FN: Hit=0, Energy=0.0017), `IDRiD_27` (Pred G2: central macular focus missing peripheral lesions, Hit=0, Energy=0.017).

- **Full per-image CSV & Summary JSON:** [`tables/idrid_cam_segmentation_81.csv`](tables/idrid_cam_segmentation_81.csv), [`tables/idrid_cam_quant_summary.json`](tables/idrid_cam_quant_summary.json).
