import { DEFAULT_QUALITY_THRESHOLDS, MODEL_INPUT_SIZE, type QualityThresholds } from './types';

export type QualityIssueCode =
  | 'insufficient_retinal_fov'
  | 'underexposed'
  | 'overexposed_glare'
  | 'motion_or_focus_blur';

export interface QualityMetrics {
  retinaCoverage: number;
  meanBrightness: number;
  overexposedFrac: number;
  laplacianVar: number;
}

export interface QualityGateResult {
  passed: boolean;
  metrics: QualityMetrics;
  issues: QualityIssueCode[];
  retakeTips: string[];
  thresholds: QualityThresholds;
}

const RETINA_LUMA_MIN = 12;
const OVEREXPOSED_LUMA_MIN = 248;

/**
 * Evaluates pre-inference image quality on raw RGBA pixel data (expected 224x224).
 * Matches PWA_BACKEND_INTEGRATION_SPEC.md §2.1:
 *   - Luminance: Y = 0.299*R + 0.587*G + 0.114*B
 *   - Retina FOV coverage: fraction(Y > 12) >= threshold (default 0.30)
 *   - Exposure & glare inside retina mask: meanBrightness in [25, 230], frac(Y > 248) <= 0.35
 *   - Focus / blur: 3x3 discrete Laplacian [0,1,0; 1,-4,1; 0,1,0] variance >= 35.0
 */
export function evaluateQualityFromPixels(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  thresholds: QualityThresholds = DEFAULT_QUALITY_THRESHOLDS,
): QualityGateResult {
  const totalPixels = width * height;
  if (totalPixels <= 0 || rgba.length < totalPixels * 4) {
    throw new Error('Invalid RGBA buffer dimensions for quality gate.');
  }

  const luma = new Float32Array(totalPixels);
  let retinaCount = 0;
  let retinaLumaSum = 0;
  let overexposedCount = 0;

  for (let i = 0; i < totalPixels; i++) {
    const idx = i * 4;
    const y = 0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2];
    luma[i] = y;
    if (y > RETINA_LUMA_MIN) {
      retinaCount++;
      retinaLumaSum += y;
      if (y > OVEREXPOSED_LUMA_MIN) {
        overexposedCount++;
      }
    }
  }

  const retinaCoverage = retinaCount / totalPixels;
  const meanBrightness = retinaCount > 0 ? retinaLumaSum / retinaCount : 0;
  const overexposedFrac = retinaCount > 0 ? overexposedCount / retinaCount : 0;

  // 3x3 discrete Laplacian over interior pixels: [0, 1, 0; 1, -4, 1; 0, 1, 0]
  let lapCount = 0;
  let lapSum = 0;
  let lapSqSum = 0;
  for (let row = 1; row < height - 1; row++) {
    const rowOff = row * width;
    for (let col = 1; col < width - 1; col++) {
      const center = rowOff + col;
      const val =
        luma[center - width] +
        luma[center + width] +
        luma[center - 1] +
        luma[center + 1] -
        4 * luma[center];
      lapSum += val;
      lapSqSum += val * val;
      lapCount++;
    }
  }

  let laplacianVar = 0;
  if (lapCount > 0) {
    const meanLap = lapSum / lapCount;
    laplacianVar = Math.max(0, lapSqSum / lapCount - meanLap * meanLap);
  }

  const issues: QualityIssueCode[] = [];
  const retakeTips: string[] = [];

  if (retinaCoverage < thresholds.min_retina_coverage) {
    issues.push('insufficient_retinal_fov');
    retakeTips.push(
      'Move the mobile fundus lens closer and center the circular retinal field of view so it fills at least 30% of the frame.',
    );
  }

  if (meanBrightness < thresholds.min_brightness) {
    issues.push('underexposed');
    retakeTips.push(
      'Increase illumination or check room lighting; ensure the pupil is aligned with the camera flash/LED.',
    );
  } else if (
    meanBrightness > thresholds.max_brightness ||
    overexposedFrac > thresholds.max_overexposed_frac
  ) {
    issues.push('overexposed_glare');
    retakeTips.push(
      'Reduce LED intensity, tilt slightly to eliminate corneal reflection, and clean the 20D lens.',
    );
  }

  if (laplacianVar < thresholds.min_laplacian_var) {
    issues.push('motion_or_focus_blur');
    retakeTips.push(
      'Hold steady, brace your hand gently, tap to refocus on the optic disc/vessels, and retake.',
    );
  }

  return {
    passed: issues.length === 0,
    metrics: {
      retinaCoverage,
      meanBrightness,
      overexposedFrac,
      laplacianVar,
    },
    issues,
    retakeTips,
    thresholds,
  };
}

/**
 * Downscales an HTMLImageElement / ImageBitmap / HTMLCanvasElement to 224x224
 * on an offscreen Canvas and evaluates the Quality Gate.
 */
export function runQualityGate(
  source: CanvasImageSource & { width?: number; height?: number },
  thresholds: QualityThresholds = DEFAULT_QUALITY_THRESHOLDS,
): QualityGateResult {
  const canvas = document.createElement('canvas');
  canvas.width = MODEL_INPUT_SIZE;
  canvas.height = MODEL_INPUT_SIZE;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    throw new Error('Could not initialize 2D canvas context for quality gate.');
  }

  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(source, 0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);

  const imageData = ctx.getImageData(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
  return evaluateQualityFromPixels(
    imageData.data,
    MODEL_INPUT_SIZE,
    MODEL_INPUT_SIZE,
    thresholds,
  );
}
