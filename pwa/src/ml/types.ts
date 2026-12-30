// Shared types and spec-locked defaults for the Phase 1 ONNX bundle contract.
// Values match PWA_BACKEND_INTEGRATION_SPEC.md §§1–2 and are overridden by
// `/models/model_metadata.json` whenever it is loaded.

export const MODEL_INPUT_SIZE = 224;
export const CONV_CHANNELS = 960;
export const CONV_SPATIAL = 7;
export const NUM_CLASSES = 5;

export interface QualityThresholds {
  min_retina_coverage: number;
  min_brightness: number;
  max_brightness: number;
  max_overexposed_frac: number;
  min_laplacian_var: number;
}

export interface ModelMetadata {
  model_name?: string;
  version?: string;
  input_size: number;
  class_names: string[];
  temperature: number;
  imagenet_mean: [number, number, number];
  imagenet_std: [number, number, number];
  use_ben_graham: boolean;
  ben_graham_sigma: number;
  crop_tol: number;
  referable_threshold?: number;
  quality_thresholds: QualityThresholds;
}

export interface HeadWeights {
  weights: number[][]; // [5][960]
  bias: number[]; // [5]
}

export const DEFAULT_CLASS_NAMES: string[] = [
  'No DR',
  'Mild NPDR',
  'Moderate NPDR',
  'Severe NPDR',
  'Proliferative DR',
];

export const DEFAULT_QUALITY_THRESHOLDS: QualityThresholds = {
  min_retina_coverage: 0.3,
  min_brightness: 25,
  max_brightness: 230,
  max_overexposed_frac: 0.35,
  min_laplacian_var: 35.0,
};

export const DEFAULT_MODEL_METADATA: ModelMetadata = {
  model_name: 'mobilenetv3_large_100',
  input_size: MODEL_INPUT_SIZE,
  class_names: DEFAULT_CLASS_NAMES,
  temperature: 0.9894, // APTOS Fold 0 Run #2 fitted LBFGS temperature
  imagenet_mean: [0.485, 0.456, 0.406],
  imagenet_std: [0.229, 0.224, 0.225],
  use_ben_graham: true,
  ben_graham_sigma: 10.0,
  crop_tol: 7,
  quality_thresholds: DEFAULT_QUALITY_THRESHOLDS,
};

/**
 * Normalizes exported Phase 1 `ml/export_bundle/model_metadata.json` keys
 * into the strict TypeScript interface used across the PWA.
 */
export function normalizeMetadata(raw: Partial<Record<string, unknown>>): ModelMetadata {
  const threshold = raw.referable_threshold;
  if (threshold !== undefined) {
    if (typeof threshold !== 'number' || !Number.isFinite(threshold) || threshold < 0 || threshold > 1)
      throw new Error('Invalid referable_threshold in model metadata');
    if (typeof raw.temperature !== 'number' || !Number.isFinite(raw.temperature) || raw.temperature <= 0)
      throw new Error('Calibrated referral requires a positive temperature');
  }
  const qt = (raw.quality_gate ?? raw.quality_thresholds ?? {}) as Partial<Record<string, unknown>>;

  const num = (val: unknown, fallback: number): number =>
    typeof val === 'number' && Number.isFinite(val) ? val : fallback;

  const tuple3 = (val: unknown, fallback: [number, number, number]): [number, number, number] => {
    if (Array.isArray(val) && val.length === 3 && val.every((v) => typeof v === 'number')) {
      return [val[0], val[1], val[2]];
    }
    return fallback;
  };

  const classNames =
    Array.isArray(raw.class_names) && raw.class_names.length === NUM_CLASSES
      ? raw.class_names.map(String)
      : DEFAULT_CLASS_NAMES;

  const modelName = raw.backbone ?? raw.model_name;

  return {
    model_name: typeof modelName === 'string' ? modelName : DEFAULT_MODEL_METADATA.model_name,
    version: typeof raw.version === 'string' ? raw.version : undefined,
    input_size: num(raw.img_size ?? raw.input_size, MODEL_INPUT_SIZE),
    class_names: classNames,
    temperature: Math.max(1e-4, num(raw.temperature, DEFAULT_MODEL_METADATA.temperature)),
    imagenet_mean: tuple3(raw.imagenet_mean ?? raw.mean, DEFAULT_MODEL_METADATA.imagenet_mean),
    imagenet_std: tuple3(raw.imagenet_std ?? raw.std, DEFAULT_MODEL_METADATA.imagenet_std),
    use_ben_graham: typeof raw.use_ben_graham === 'boolean' ? raw.use_ben_graham : true,
    ben_graham_sigma: num(raw.ben_graham_sigma, DEFAULT_MODEL_METADATA.ben_graham_sigma),
    crop_tol: num(raw.crop_tolerance ?? raw.crop_tol, DEFAULT_MODEL_METADATA.crop_tol),
    referable_threshold: threshold,
    quality_thresholds: {
      min_retina_coverage: num(
        qt.min_retina_coverage ?? qt.retina_coverage ?? raw.min_retina_coverage,
        DEFAULT_QUALITY_THRESHOLDS.min_retina_coverage,
      ),
      min_brightness: num(
        qt.min_mean_brightness ?? qt.min_brightness ?? raw.min_brightness,
        DEFAULT_QUALITY_THRESHOLDS.min_brightness,
      ),
      max_brightness: num(
        qt.max_mean_brightness ?? qt.max_brightness ?? raw.max_brightness,
        DEFAULT_QUALITY_THRESHOLDS.max_brightness,
      ),
      max_overexposed_frac: num(
        qt.max_overexposed_frac ?? qt.max_glare_frac ?? raw.max_overexposed_frac,
        DEFAULT_QUALITY_THRESHOLDS.max_overexposed_frac,
      ),
      min_laplacian_var: num(
        qt.min_blur_laplacian_var ?? qt.min_laplacian_var ?? qt.min_blur_var ?? raw.min_laplacian_var,
        DEFAULT_QUALITY_THRESHOLDS.min_laplacian_var,
      ),
    },
  };
}
