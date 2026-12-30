import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { computeCam7x7, jetColormap, upscaleHeatmapBilinear } from './gradcam';
import { evaluateTriageFromProbs, softmaxWithTemperature } from './onnxRunner';
import { applyBenGrahamAndNormalize, findForegroundCropBox } from './preprocess';
import { evaluateQualityFromPixels } from './qualityGate';
import {
  CONV_CHANNELS,
  CONV_SPATIAL,
  DEFAULT_MODEL_METADATA,
  MODEL_INPUT_SIZE,
  normalizeMetadata,
} from './types';

function makeSyntheticRetina(
  size: number,
  options: { fgLuma?: number; textured?: boolean; glare?: boolean } = {},
): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(size * size * 4);
  const fgLuma = options.fgLuma ?? 130;
  const cx = size / 2;
  const cy = size / 2;
  const r = size * 0.42;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 4;
      const dist = Math.hypot(x - cx, y - cy);
      if (dist <= r) {
        if (options.glare) {
          rgba[idx] = 255;
          rgba[idx + 1] = 255;
          rgba[idx + 2] = 255;
          rgba[idx + 3] = 255;
          continue;
        }
        let v = fgLuma;
        if (options.textured) {
          // Checkerboard micro-vessels signal for Laplacian sharpness variance
          v += (x + y) % 2 === 0 ? 18 : -18;
        }
        const clamped = Math.min(255, Math.max(0, v));
        rgba[idx] = clamped;
        rgba[idx + 1] = Math.round(clamped * 0.7);
        rgba[idx + 2] = Math.round(clamped * 0.4);
        rgba[idx + 3] = 255;
      } else {
        rgba[idx] = 0;
        rgba[idx + 1] = 0;
        rgba[idx + 2] = 0;
        rgba[idx + 3] = 255;
      }
    }
  }
  return rgba;
}

describe('qualityGate', () => {
  it('passes a well-exposed, sharp synthetic retinal frame', () => {
    const rgba = makeSyntheticRetina(MODEL_INPUT_SIZE, { fgLuma: 140, textured: true });
    const result = evaluateQualityFromPixels(rgba, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
    expect(result.passed).toBe(true);
    expect(result.metrics.retinaCoverage).toBeGreaterThan(0.5);
    expect(result.metrics.meanBrightness).toBeGreaterThan(25);
    expect(result.metrics.meanBrightness).toBeLessThan(230);
    expect(result.metrics.overexposedFrac).toBe(0);
    expect(result.metrics.laplacianVar).toBeGreaterThan(35);
    expect(result.issues).toEqual([]);
  });

  it('flags dark blank frame for insufficient FOV and low exposure', () => {
    const rgba = new Uint8ClampedArray(MODEL_INPUT_SIZE * MODEL_INPUT_SIZE * 4);
    const result = evaluateQualityFromPixels(rgba, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
    expect(result.passed).toBe(false);
    expect(result.issues).toContain('insufficient_retinal_fov');
    expect(result.issues).toContain('underexposed');
    expect(result.retakeTips.length).toBeGreaterThan(0);
  });

  it('flags glare-saturated frame as overexposed_glare', () => {
    const rgba = makeSyntheticRetina(MODEL_INPUT_SIZE, { glare: true, textured: false });
    const result = evaluateQualityFromPixels(rgba, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
    expect(result.passed).toBe(false);
    expect(result.issues).toContain('overexposed_glare');
  });

  it('flags uniform blurry disc as motion_or_focus_blur', () => {
    // Smooth defocused radial illumination with no sharp vessel edges or hard border jump
    const size = MODEL_INPUT_SIZE;
    const rgba = new Uint8ClampedArray(size * size * 4);
    const cx = size / 2;
    const cy = size / 2;
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const dist = Math.hypot(x - cx, y - cy) / (size * 0.5);
        const v = Math.round(Math.max(0, 140 * Math.exp(-dist * dist * 1.4)));
        const idx = (y * size + x) * 4;
        rgba[idx] = v;
        rgba[idx + 1] = Math.round(v * 0.75);
        rgba[idx + 2] = Math.round(v * 0.45);
        rgba[idx + 3] = 255;
      }
    }
    const result = evaluateQualityFromPixels(rgba, size, size);
    expect(result.metrics.laplacianVar).toBeLessThan(35);
    expect(result.issues).toContain('motion_or_focus_blur');
  });
});

describe('preprocess', () => {
  it('crops black borders tightly around foreground luminance > 7', () => {
    const w = 100;
    const h = 100;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let y = 20; y < 80; y++) {
      for (let x = 15; x < 85; x++) {
        const i = (y * w + x) * 4;
        rgba[i] = 100;
        rgba[i + 1] = 100;
        rgba[i + 2] = 100;
        rgba[i + 3] = 255;
      }
    }
    const box = findForegroundCropBox(rgba, w, h, 7);
    expect(box).toEqual({ x: 15, y: 20, width: 70, height: 60 });
  });

  it('outputs exact NCHW Float32Array(150528) and normalized values', () => {
    const rgba = makeSyntheticRetina(MODEL_INPUT_SIZE, { fgLuma: 128, textured: true });
    const { tensor, enhancedRgba } = applyBenGrahamAndNormalize(
      rgba,
      MODEL_INPUT_SIZE,
      DEFAULT_MODEL_METADATA,
    );
    expect(tensor).toBeInstanceOf(Float32Array);
    expect(tensor.length).toBe(3 * MODEL_INPUT_SIZE * MODEL_INPUT_SIZE);
    expect(tensor.length).toBe(150528);
    expect(enhancedRgba.length).toBe(MODEL_INPUT_SIZE * MODEL_INPUT_SIZE * 4);

    // Every normalized entry must be finite and within ImageNet bounds.
    let minVal = Infinity;
    let maxVal = -Infinity;
    for (let i = 0; i < tensor.length; i++) {
      const v = tensor[i];
      expect(Number.isFinite(v)).toBe(true);
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    }
    expect(minVal).toBeGreaterThanOrEqual(-3.0);
    expect(maxVal).toBeLessThanOrEqual(3.0);
  });
});

describe('onnxRunner math', () => {
  it('applies temperature scaling properly in softmax', () => {
    const logits = [2.0, 0.5, -1.0, -2.0, -3.0];
    const pCold = softmaxWithTemperature(logits, 0.5);
    const pRef = softmaxWithTemperature(logits, 1.0332);
    const pHot = softmaxWithTemperature(logits, 4.0);

    const sum = (arr: number[]) => arr.reduce((a, b) => a + b, 0);
    expect(sum(pCold)).toBeCloseTo(1.0, 6);
    expect(sum(pRef)).toBeCloseTo(1.0, 6);
    expect(sum(pHot)).toBeCloseTo(1.0, 6);

    // Higher temperature flattens peak probability
    expect(pCold[0]).toBeGreaterThan(pRef[0]);
    expect(pRef[0]).toBeGreaterThan(pHot[0]);
  });

  it('uses the unified grade >= 2 union and inclusive score cutoff', () => {
    // Synthetic unit inputs only.
    const probsGrade2 = [0.3, 0.25, 0.45, 0, 0];
    const probsGrade0 = [0.35, 0.2, 0.25, 0.2, 0];
    const legacy = normalizeMetadata({});
    expect(evaluateTriageFromProbs(probsGrade2, legacy.referable_threshold).isReferable).toBe(true);
    for (const cutoff of [0.45, 0.46]) {
      const meta = normalizeMetadata({ temperature: 1, referable_threshold: cutoff });
      // Grade 2 stays referable even if score < cutoff; Grade 0 depends inclusively on cutoff.
      expect(evaluateTriageFromProbs(probsGrade2, meta.referable_threshold).isReferable).toBe(true);
      expect(evaluateTriageFromProbs(probsGrade0, meta.referable_threshold).isReferable).toBe(cutoff === 0.45);
    }
    expect(evaluateTriageFromProbs([0.6, 0, 0.4, 0, 0], 0.4).isReferable).toBe(true);
  });

  it('loads the fold 0 Student_KD calibration from the shipped metadata', () => {
    const meta = normalizeMetadata(JSON.parse(readFileSync('public/models/model_metadata.json', 'utf8')));
    expect(meta.temperature).toBe(1.0336);
    expect(meta.referable_threshold).toBe(0.493593);
    expect(evaluateTriageFromProbs([0.505, 0, 0.495, 0, 0], meta.referable_threshold).isReferable).toBe(true);
  });

  it('rejects invalid calibration metadata', () => {
    for (const value of [-1, 1.1, NaN, null, '0.4']) {
      expect(() => normalizeMetadata({ temperature: 1, referable_threshold: value })).toThrow();
    }
    expect(() => normalizeMetadata({ referable_threshold: 0.4 })).toThrow();
  });

  it('implements unified sensitivity-first referable DR triage rule and boundary conditions', () => {
    const t = 0.493593;
    const nonRef = evaluateTriageFromProbs([0.7, 0.2, 0.05, 0.03, 0.02], t);
    expect(nonRef.predGrade).toBe(0);
    expect(nonRef.isReferable).toBe(false);

    // Exact boundary: sum(p2..p4) === t => Referable
    const exactBoundary = evaluateTriageFromProbs([0.506407, 0, 0.493593, 0, 0], t);
    expect(exactBoundary.predGrade).toBe(0);
    expect(exactBoundary.referableScore).toBeCloseTo(t, 6);
    expect(exactBoundary.isReferable).toBe(true);

    // Strictly below boundary with predGrade < 2 => Non-referable
    const justBelow = evaluateTriageFromProbs([0.506408, 0, 0.493592, 0, 0], t);
    expect(justBelow.predGrade).toBe(0);
    expect(justBelow.isReferable).toBe(false);

    // Conflict A: predGrade = 1 (Mild) but sum(2+3+4) = 0.52 >= t => Referable!
    const borderlineRef = evaluateTriageFromProbs([0.08, 0.4, 0.3, 0.15, 0.07], t);
    expect(borderlineRef.predGrade).toBe(1);
    expect(borderlineRef.referableScore).toBeCloseTo(0.52, 6);
    expect(borderlineRef.isReferable).toBe(true);

    // Conflict B: predGrade = 2 (Moderate) even if sum(2+3+4) < t (IDRiD_248/386 shape) => Referable!
    const grade2LowScore = evaluateTriageFromProbs([0.24, 0.31, 0.35, 0.07, 0.03], t);
    expect(grade2LowScore.predGrade).toBe(2);
    expect(grade2LowScore.referableScore).toBeCloseTo(0.45, 6);
    expect(grade2LowScore.isReferable).toBe(true);

    const modRef = evaluateTriageFromProbs([0.05, 0.1, 0.65, 0.15, 0.05], t);
    expect(modRef.predGrade).toBe(2);
    expect(modRef.isReferable).toBe(true);
  });

  it('normalizes actual Phase 1 model_metadata.json keys accurately', () => {
    const meta = normalizeMetadata({
      backbone: 'mobilenetv3_large_100',
      img_size: 224,
      num_classes: 5,
      temperature: 0.9894,
      use_ben_graham: true,
      ben_graham_sigma: 10.0,
      crop_tolerance: 7,
      quality_gate: {
        min_blur_laplacian_var: 35.0,
        min_mean_brightness: 25.0,
        max_mean_brightness: 230.0,
        min_retina_coverage: 0.3,
      },
    });
    expect(meta.model_name).toBe('mobilenetv3_large_100');
    expect(meta.temperature).toBe(0.9894);
    expect(meta.input_size).toBe(224);
    expect(meta.use_ben_graham).toBe(true);
    expect(meta.crop_tol).toBe(7);
    expect(meta.quality_thresholds.min_laplacian_var).toBe(35.0);
    expect(meta.quality_thresholds.min_brightness).toBe(25.0);
    expect(meta.quality_thresholds.max_brightness).toBe(230.0);
    expect(meta.quality_thresholds.min_retina_coverage).toBe(0.3);
  });
});

describe('gradcam', () => {
  it('computes ReLU max-normalized 7x7 CAM and upscales into [0, 1]', () => {
    const conv = new Float32Array(CONV_CHANNELS * CONV_SPATIAL * CONV_SPATIAL);
    const weights = new Array<number>(CONV_CHANNELS).fill(0);
    weights[0] = 2.0;
    weights[1] = -1.0;

    // Peak activation at center (3,3) in channel 0
    conv[0 * 49 + 3 * 7 + 3] = 5.0;
    // Negative weighted activation at (0,0) must be clamped by ReLU
    conv[1 * 49 + 0] = 10.0;

    const cam = computeCam7x7(conv, weights);
    expect(cam.length).toBe(49);
    expect(cam[3 * 7 + 3]).toBeCloseTo(1.0, 6);
    expect(cam[0]).toBe(0);

    for (let i = 0; i < cam.length; i++) {
      expect(cam[i]).toBeGreaterThanOrEqual(0);
      expect(cam[i]).toBeLessThanOrEqual(1);
    }

    const up = upscaleHeatmapBilinear(cam, 7, MODEL_INPUT_SIZE);
    expect(up.length).toBe(MODEL_INPUT_SIZE * MODEL_INPUT_SIZE);
    for (let i = 0; i < up.length; i++) {
      expect(up[i]).toBeGreaterThanOrEqual(0);
      expect(up[i]).toBeLessThanOrEqual(1);
    }

    const [r, g, b] = jetColormap(1);
    expect(r).toBeGreaterThan(100);
    expect(g).toBeLessThan(20);
    expect(b).toBeLessThan(20);
  });
});
