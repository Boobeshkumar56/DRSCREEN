import * as ort from 'onnxruntime-web/wasm';
import {
  DEFAULT_MODEL_METADATA,
  MODEL_INPUT_SIZE,
  NUM_CLASSES,
  normalizeMetadata,
  type HeadWeights,
  type ModelMetadata,
} from './types';

export interface InferenceResult {
  predGrade: number;
  className: string;
  probs: number[];
  confidence: number;
  referableScore: number;
  isReferable: boolean;
  logits: number[];
  convFeatures: Float32Array;
  inferenceMs: number;
  temperature: number;
}

export interface ModelBundleStatus {
  ready: boolean;
  loading: boolean;
  modelFile: string;
  metadataLoaded: boolean;
  headWeightsLoaded: boolean;
  error: string | null;
  loadMs?: number;
}

const DEFAULT_MODEL_FILE =
  (import.meta.env?.VITE_ONNX_MODEL_FILE as string | undefined) ||
  '/models/drscreen_student_fp16.onnx';

let sessionInstance: ort.InferenceSession | null = null;
let metadataCache: ModelMetadata = DEFAULT_MODEL_METADATA;
let headWeightsCache: HeadWeights | null = null;
let initPromise: Promise<void> | null = null;
let bundleStatus: ModelBundleStatus = {
  ready: false,
  loading: false,
  modelFile: DEFAULT_MODEL_FILE,
  metadataLoaded: false,
  headWeightsLoaded: false,
  error: null,
};

/**
 * Numerically stable temperature-scaled softmax over raw logits.
 */
export function softmaxWithTemperature(logits: ArrayLike<number>, temperature: number): number[] {
  const safeT = Math.max(1e-4, temperature);
  const len = logits.length;
  const scaled = new Float64Array(len);
  let maxVal = -Infinity;

  for (let i = 0; i < len; i++) {
    const v = Number(logits[i]) / safeT;
    scaled[i] = v;
    if (v > maxVal) maxVal = v;
  }

  let sumExp = 0;
  const exps = new Float64Array(len);
  for (let i = 0; i < len; i++) {
    const e = Math.exp(scaled[i] - maxVal);
    exps[i] = e;
    sumExp += e;
  }

  return Array.from(exps, (e) => (sumExp > 0 ? e / sumExp : 1 / len));
}

/**
 * Sensitivity-first referable DR triage contract:
 * Referable if predicted grade >= 2 OR sum(p2..p4) >= threshold (default 0.50).
 */
export function evaluateTriageFromProbs(
  probs: number[],
  referableThreshold?: number,
): { predGrade: number; confidence: number; referableScore: number; isReferable: boolean } {
  let predGrade = 0;
  let confidence = -1;
  for (let i = 0; i < probs.length; i++) {
    if (probs[i] > confidence) {
      confidence = probs[i];
      predGrade = i;
    }
  }
  const referableScore = (probs[2] ?? 0) + (probs[3] ?? 0) + (probs[4] ?? 0);
  const isReferable = predGrade >= 2 || referableScore >= (referableThreshold ?? 0.5);
  return { predGrade, confidence, referableScore, isReferable };
}

export function getModelBundleStatus(): ModelBundleStatus {
  return { ...bundleStatus };
}

export function getLoadedMetadata(): ModelMetadata {
  return metadataCache;
}

export function getLoadedHeadWeights(): HeadWeights | null {
  return headWeightsCache;
}

/**
 * Configures ONNX Runtime Web for 100% offline single-threaded WASM execution
 * (prevents SharedArrayBuffer COOP/COEP errors across static hosts).
 */
function configureOrtWasm(): void {
  ort.env.wasm.wasmPaths = '/ort/';
  ort.env.wasm.numThreads = 1;
}

async function fetchJsonOptional<T>(url: string): Promise<T | null> {
  try {
    const res = await fetch(url, { cache: 'default' });
    if (!res.ok) return null;
    const contentType = res.headers.get('content-type') ?? '';
    if (!contentType.includes('json') && !url.endsWith('.json')) return null;
    return (await res.json()) as T;
  } catch {
    return null;
  }
}

/**
 * Initializes the singleton ONNX InferenceSession, model metadata, and Grad-CAM head weights.
 */
export async function initModelSession(modelFile: string = DEFAULT_MODEL_FILE): Promise<ModelBundleStatus> {
  if (sessionInstance && bundleStatus.ready) {
    return getModelBundleStatus();
  }
  if (initPromise) {
    await initPromise;
    return getModelBundleStatus();
  }

  bundleStatus = {
    ...bundleStatus,
    loading: true,
    modelFile,
    error: null,
  };

  initPromise = (async () => {
    const tLoad0 = performance.now();
    try {
      configureOrtWasm();

      const [rawMeta, rawHead] = await Promise.all([
        fetchJsonOptional<Partial<Record<string, unknown>>>('/models/model_metadata.json'),
        fetchJsonOptional<HeadWeights>('/models/head_weights.json'),
      ]);

      if (!rawMeta) throw new Error('Model metadata unavailable');
      metadataCache = normalizeMetadata(rawMeta);
      if (modelFile.endsWith('drscreen_student_fp16.onnx') && metadataCache.referable_threshold === undefined)
        throw new Error('Missing calibrated FP16 referral threshold');
      bundleStatus.metadataLoaded = true;
      if (rawHead && Array.isArray(rawHead.weights) && rawHead.weights.length === NUM_CLASSES) {
        headWeightsCache = rawHead;
        bundleStatus.headWeightsLoaded = true;
      }

      // Check model file exists (avoid silently feeding Vite SPA index.html HTML into ORT).
      const modelRes = await fetch(modelFile, { cache: 'default' });
      if (!modelRes.ok) {
        throw new Error(
          `Model file not found at ${modelFile} (HTTP ${modelRes.status}). Copy Phase 1 export_bundle files into pwa/public/models/.`,
        );
      }
      const ct = (modelRes.headers.get('content-type') ?? '').toLowerCase();
      if (ct.includes('text/html')) {
        throw new Error(
          `Expected binary ONNX model at ${modelFile}, received HTML fallback. Place the Phase 1 .onnx file in pwa/public/models/.`,
        );
      }

      const modelBytes = await modelRes.arrayBuffer();
      sessionInstance = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });

      bundleStatus.loadMs = Math.round((performance.now() - tLoad0) * 10) / 10;
      bundleStatus.ready = true;
      bundleStatus.error = null;
    } catch (err) {
      bundleStatus.ready = false;
      bundleStatus.error = err instanceof Error ? err.message : String(err);
      sessionInstance = null;
    } finally {
      bundleStatus.loading = false;
      initPromise = null;
    }
  })();

  await initPromise;
  return getModelBundleStatus();
}

/**
 * Runs offline inference on a preprocessed NCHW Float32Array[150528] tensor.
 */
export async function runOnnxInference(
  inputTensorData: Float32Array,
  modelFile: string = DEFAULT_MODEL_FILE,
): Promise<InferenceResult> {
  const size = metadataCache.input_size || MODEL_INPUT_SIZE;
  const expectedLen = 3 * size * size;
  if (inputTensorData.length !== expectedLen) {
    throw new Error(
      `Invalid input tensor length: got ${inputTensorData.length}, expected ${expectedLen}.`,
    );
  }

  if (!sessionInstance) {
    const status = await initModelSession(modelFile);
    if (!status.ready || !sessionInstance) {
      throw new Error(status.error ?? 'ONNX InferenceSession could not be initialized.');
    }
  }

  const inputTensor = new ort.Tensor('float32', inputTensorData, [1, 3, size, size]);

  const t0 = performance.now();
  const outputs = await sessionInstance.run({ image: inputTensor });
  const inferenceMs = Math.round((performance.now() - t0) * 10) / 10;

  const logitsTensor = outputs['logits'];
  const convTensor = outputs['conv_features'];
  if (!logitsTensor || !convTensor) {
    throw new Error(
      'ONNX model output contract mismatch: expected outputs "logits" and "conv_features".',
    );
  }

  const logits = Array.from(logitsTensor.data as Float32Array);
  const convFeatures = new Float32Array(convTensor.data as Float32Array);
  const temperature = metadataCache.temperature;
  const probs = softmaxWithTemperature(logits, temperature);
  const { predGrade, confidence, referableScore, isReferable } = evaluateTriageFromProbs(
    probs,
    metadataCache.referable_threshold,
  );
  const className = metadataCache.class_names[predGrade] ?? `Grade ${predGrade}`;

  return {
    predGrade,
    className,
    probs,
    confidence,
    referableScore,
    isReferable,
    logits,
    convFeatures,
    inferenceMs,
    temperature,
  };
}
