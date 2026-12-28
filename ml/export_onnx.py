"""Export Student checkpoint to Dual-Output ONNX (FP32, FP16, INT8) + PWA metadata bundle."""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from onnxconverter_common import float16
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch.utils.data import DataLoader

from src.config import IMAGENET_MEAN, IMAGENET_STD, TrainConfig
from src.dataset import DRDataset
from src.metrics import compute_all_metrics
from src.models import DRClassifier, DualOutputONNXWrapper


def benchmark_onnx(
    onnx_path: Path,
    val_loader: DataLoader,
    temperature: float,
    warmup_runs: int = 5,
) -> Dict[str, object]:
    """Evaluate ONNX model accuracy, QWK, and average single-image CPU inference latency."""
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    # Latency benchmark on single batch=1 tensor
    dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)
    for _ in range(warmup_runs):
        sess.run(None, {input_name: dummy})

    latencies_ms = []
    for _ in range(30):
        t0 = time.perf_counter()
        sess.run(None, {input_name: dummy})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    logits_all, labels_all = [], []
    for imgs, labels in val_loader:
        for i in range(imgs.shape[0]):
            x = imgs[i : i + 1].numpy().astype(np.float32)
            logits, _ = sess.run(None, {input_name: x})
            logits_all.append(logits)
        labels_all.append(labels.numpy())

    logits_np = np.concatenate(logits_all, axis=0)
    labels_np = np.concatenate(labels_all, axis=0)
    probs = torch.softmax(torch.tensor(logits_np) / temperature, dim=-1).numpy()
    metrics = compute_all_metrics(labels_np, probs)

    return {
        "file": onnx_path.name,
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "cpu_latency_ms_mean": round(float(np.mean(latencies_ms)), 2),
        "cpu_latency_ms_p95": round(float(np.percentile(latencies_ms, 95)), 2),
        "qwk": metrics["qwk"],
        "accuracy": metrics["accuracy"],
        "ref_sensitivity": metrics["ref_sensitivity"],
        "ref_auroc": metrics["ref_auroc"],
        "logits": logits_np,
    }


def export_bundle(
    ckpt_path: Path,
    out_dir: Path,
    aptos_splits: Path,
    fold: int,
    pre_cached: bool,
) -> None:
    cfg = TrainConfig()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    backbone = ckpt["backbone_name"]
    img_size = int(ckpt.get("img_size", cfg.img_size))
    temp = float(ckpt.get("temperature", 1.0))
    ref_t = float(ckpt.get("referral_threshold", 0.5))

    model = DRClassifier(backbone_name=backbone, num_classes=cfg.num_classes, pretrained=False, dropout=0.0)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()

    wrapper = DualOutputONNXWrapper(model).eval()
    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

    import inspect
    fp32_path = out_dir / "drscreen_student_fp32.onnx"
    export_kwargs = dict(
        input_names=["image"],
        output_names=["logits", "conv_features"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}, "conv_features": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(wrapper, dummy, str(fp32_path), **export_kwargs)
    onnx.checker.check_model(onnx.load(str(fp32_path)))

    # Export FP16 (keep tail ops in FP32 so DualOutput GAP + Linear head never triggers type mismatch)
    fp16_path = out_dir / "drscreen_student_fp16.onnx"
    fp32_proto = onnx.load(str(fp32_path))
    fp16_proto = float16.convert_float_to_float16(
        fp32_proto,
        keep_io_types=True,
        op_block_list=["GlobalAveragePool", "ReduceMean", "Flatten", "Gemm"],
    )
    onnx.save(fp16_proto, str(fp16_path))

    # Build calibration & test loaders (INT8 calibration uses calibration split ONLY, parity eval uses test split)
    df = pd.read_csv(aptos_splits)
    fold_col = f"fold{fold}"
    cal_df = df[df[fold_col] == "calibration"].reset_index(drop=True)
    test_df = df[df[fold_col] == "test"].reset_index(drop=True)
    cal_ds = DRDataset(cal_df, img_size=img_size, is_pre_cached=pre_cached)
    test_ds = DRDataset(test_df, img_size=img_size, is_pre_cached=pre_cached)
    cal_loader = DataLoader(cal_ds, batch_size=32, shuffle=False, num_workers=2)
    val_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2)

    # Export Calibrated Static INT8 (QDQ) after ONNX shape pre-processing
    prep_path = out_dir / "_prep_tmp.onnx"
    int8_path = out_dir / "drscreen_student_int8.onnx"
    quant_pre_process(str(fp32_path), str(prep_path))

    class _CalibReader(CalibrationDataReader):
        def __init__(self, loader: DataLoader, input_name: str, max_batches: int = 4) -> None:
            self._samples = []
            for b_idx, (imgs, _) in enumerate(loader):
                if b_idx >= max_batches:
                    break
                for i in range(imgs.shape[0]):
                    self._samples.append({input_name: imgs[i : i + 1].numpy().astype(np.float32)})
            self._iter = iter(self._samples)

        def get_next(self):
            return next(self._iter, None)

    quantize_static(
        model_input=str(prep_path),
        model_output=str(int8_path),
        calibration_data_reader=_CalibReader(cal_loader, input_name="image", max_batches=4),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    if prep_path.exists():
        prep_path.unlink()

    # Export classifier linear weights for exact zero-backprop browser Grad-CAM
    cls_weights = model.classifier.weight.detach().numpy().tolist()
    cls_bias = model.classifier.bias.detach().numpy().tolist()
    with open(out_dir / "head_weights.json", "w", encoding="utf-8") as f:
        json.dump({"weights": cls_weights, "bias": cls_bias}, f)

    metadata = {
        "backbone": backbone,
        "img_size": img_size,
        "num_classes": cfg.num_classes,
        "class_names": list(cfg.class_names),
        "temperature": temp,
        "referable_threshold": ref_t,
        "imagenet_mean": list(IMAGENET_MEAN),
        "imagenet_std": list(IMAGENET_STD),
        "use_ben_graham": cfg.use_ben_graham,
        "ben_graham_sigma": cfg.ben_graham_sigma,
        "crop_tolerance": cfg.crop_tolerance,
        "quality_gate": {
            "min_blur_laplacian_var": cfg.min_blur_laplacian_var,
            "min_mean_brightness": cfg.min_mean_brightness,
            "max_mean_brightness": cfg.max_mean_brightness,
            "min_retina_coverage": cfg.min_retina_coverage,
        },
    }
    with open(out_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    bench_rows = []
    fp32_res = benchmark_onnx(fp32_path, val_loader, temp)
    fp32_logits = fp32_res.pop("logits")
    bench_rows.append({**fp32_res, "top1_match_vs_fp32": 1.0, "max_logit_diff": 0.0})

    for variant_path in (fp16_path, int8_path):
        try:
            res = benchmark_onnx(variant_path, val_loader, temp)
            v_logits = res.pop("logits")
            top1_match = float(np.mean(np.argmax(v_logits, axis=1) == np.argmax(fp32_logits, axis=1)))
            max_diff = float(np.max(np.abs(v_logits - fp32_logits)))
            bench_rows.append(
                {**res, "top1_match_vs_fp32": round(top1_match, 4), "max_logit_diff": round(max_diff, 4)}
            )
        except Exception as exc:
            bench_rows.append({"file": variant_path.name, "error": str(exc)})

    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(out_dir / "onnx_benchmark.csv", index=False)
    print("\n=== ONNX EXPORT & QUANTIZATION BENCHMARK ===")
    print(bench_df.to_string(index=False))
    print(f"\nPhase 2 PWA model bundle ready at: {out_dir}")


def main() -> None:
    cfg = TrainConfig()
    parser = argparse.ArgumentParser(description="Export DRScreen Student to FP32/FP16/INT8 ONNX + JSON bundle.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Trained student checkpoint .pt")
    parser.add_argument("--aptos-splits", type=Path, required=True, help="APTOS 5-fold CSV for parity eval")
    parser.add_argument("--fold", type=int, default=cfg.fold)
    parser.add_argument("--out-dir", type=Path, default=Path("export_bundle"))
    parser.add_argument("--pre-cached", action="store_true")
    args = parser.parse_args()

    export_bundle(args.ckpt, args.out_dir, args.aptos_splits, args.fold, args.pre_cached)


if __name__ == "__main__":
    main()
