import { DEFAULT_MODEL_METADATA, MODEL_INPUT_SIZE, type ModelMetadata } from './types';

export interface PreprocessOutput {
  tensor: Float32Array; // NCHW [1, 3, 224, 224] => length 150528
  preprocessedImageData: ImageData; // 224x224 RGBA Ben Graham image (base for Grad-CAM)
  cropBox: { x: number; y: number; width: number; height: number };
}

/**
 * Builds a normalized 1D Gaussian kernel with radius ceil(3 * sigma).
 * For sigma = 10.0, radius = 30 (61 taps), matching PWA_BACKEND_INTEGRATION_SPEC.md §2.2.
 */
export function buildGaussianKernel(sigma: number): Float32Array {
  const radius = Math.max(1, Math.round(sigma * 3));
  const size = radius * 2 + 1;
  const kernel = new Float32Array(size);
  const twoSigmaSq = 2 * sigma * sigma;
  let sum = 0;

  for (let i = -radius; i <= radius; i++) {
    const val = Math.exp(-(i * i) / twoSigmaSq);
    kernel[i + radius] = val;
    sum += val;
  }
  for (let i = 0; i < size; i++) {
    kernel[i] /= sum;
  }
  return kernel;
}

/**
 * Separable 1D horizontal + vertical Gaussian blur over a single Float32 channel.
 * Uses edge-clamped (replicate) boundary padding to match OpenCV BORDER_REPLICATE.
 */
export function gaussianBlurChannel(
  src: Float32Array,
  width: number,
  height: number,
  kernel: Float32Array,
): Float32Array {
  const radius = (kernel.length - 1) >> 1;
  const temp = new Float32Array(width * height);
  const dst = new Float32Array(width * height);

  // Horizontal pass
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const sx = x + k < 0 ? 0 : x + k >= width ? width - 1 : x + k;
        acc += src[rowOff + sx] * kernel[k + radius];
      }
      temp[rowOff + x] = acc;
    }
  }

  // Vertical pass
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const sy = y + k < 0 ? 0 : y + k >= height ? height - 1 : y + k;
        acc += temp[sy * width + x] * kernel[k + radius];
      }
      dst[rowOff + x] = acc;
    }
  }

  return dst;
}

/**
 * Finds the tight bounding box of pixels whose luminance exceeds `tol`.
 * Falls back to full frame if no pixels pass the threshold.
 */
export function findForegroundCropBox(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  tol = 7,
): { x: number; y: number; width: number; height: number } {
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      const idx = (rowOff + x) * 4;
      const luma = 0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2];
      if (luma > tol) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX < minX || maxY < minY) {
    return { x: 0, y: 0, width, height };
  }

  return {
    x: minX,
    y: minY,
    width: maxX - minX + 1,
    height: maxY - minY + 1,
  };
}

/**
 * Pure pixel-level Ben Graham local contrast enhancement + ImageNet NCHW normalization.
 * Runs identically in browser and Node/Vitest environments.
 */
export function applyBenGrahamAndNormalize(
  rgba: Uint8ClampedArray,
  size: number = MODEL_INPUT_SIZE,
  metadata: ModelMetadata = DEFAULT_MODEL_METADATA,
): { tensor: Float32Array; enhancedRgba: Uint8ClampedArray } {
  const numPixels = size * size;
  const r = new Float32Array(numPixels);
  const g = new Float32Array(numPixels);
  const b = new Float32Array(numPixels);

  for (let i = 0; i < numPixels; i++) {
    const p = i * 4;
    r[i] = rgba[p];
    g[i] = rgba[p + 1];
    b[i] = rgba[p + 2];
  }

  const useBenGraham = metadata.use_ben_graham !== false;
  const kernel = useBenGraham ? buildGaussianKernel(metadata.ben_graham_sigma) : null;
  const rBlur = kernel ? gaussianBlurChannel(r, size, size, kernel) : null;
  const gBlur = kernel ? gaussianBlurChannel(g, size, size, kernel) : null;
  const bBlur = kernel ? gaussianBlurChannel(b, size, size, kernel) : null;

  const enhancedRgba = new Uint8ClampedArray(numPixels * 4);
  const tensor = new Float32Array(3 * numPixels);
  const [meanR, meanG, meanB] = metadata.imagenet_mean;
  const [stdR, stdG, stdB] = metadata.imagenet_std;
  const gOffset = numPixels;
  const bOffset = 2 * numPixels;

  for (let i = 0; i < numPixels; i++) {
    const er = rBlur ? Math.min(255, Math.max(0, Math.round(4.0 * r[i] - 4.0 * rBlur[i] + 128.0))) : Math.round(r[i]);
    const eg = gBlur ? Math.min(255, Math.max(0, Math.round(4.0 * g[i] - 4.0 * gBlur[i] + 128.0))) : Math.round(g[i]);
    const eb = bBlur ? Math.min(255, Math.max(0, Math.round(4.0 * b[i] - 4.0 * bBlur[i] + 128.0))) : Math.round(b[i]);

    const p = i * 4;
    enhancedRgba[p] = er;
    enhancedRgba[p + 1] = eg;
    enhancedRgba[p + 2] = eb;
    enhancedRgba[p + 3] = 255;

    tensor[i] = (er / 255.0 - meanR) / stdR;
    tensor[gOffset + i] = (eg / 255.0 - meanG) / stdG;
    tensor[bOffset + i] = (eb / 255.0 - meanB) / stdB;
  }

  return { tensor, enhancedRgba };
}

function getSourceDimensions(source: CanvasImageSource): { width: number; height: number } {
  if ('naturalWidth' in source && source.naturalWidth > 0) {
    return { width: source.naturalWidth, height: source.naturalHeight };
  }
  if ('videoWidth' in source && source.videoWidth > 0) {
    return { width: source.videoWidth, height: source.videoHeight };
  }
  if ('width' in source && 'height' in source) {
    const w = typeof source.width === 'number' ? source.width : 0;
    const h = typeof source.height === 'number' ? source.height : 0;
    if (w > 0 && h > 0) return { width: w, height: h };
  }
  throw new Error('Unable to determine image dimensions for preprocessing.');
}

/**
 * Full preprocessing pipeline matching PWA_BACKEND_INTEGRATION_SPEC.md §2.2:
 *  1. Border crop (Y > crop_tol bounding box)
 *  2. Symmetric black square pad to max(w, h)
 *  3. Resize to 224x224
 *  4. Ben Graham local contrast (sigma = 10.0)
 *  5. ImageNet NCHW Float32Array[150528]
 */
export function preprocessFundusImage(
  source: CanvasImageSource,
  metadata: ModelMetadata = DEFAULT_MODEL_METADATA,
): PreprocessOutput {
  const size = metadata.input_size || MODEL_INPUT_SIZE;
  const { width: srcW, height: srcH } = getSourceDimensions(source);

  // Downscale very large phone camera frames before scanning crop box to stay fast on mobile.
  const maxScan = 512;
  const scale = Math.min(1, maxScan / Math.max(srcW, srcH));
  const scanW = Math.max(1, Math.round(srcW * scale));
  const scanH = Math.max(1, Math.round(srcH * scale));

  const scanCanvas = document.createElement('canvas');
  scanCanvas.width = scanW;
  scanCanvas.height = scanH;
  const scanCtx = scanCanvas.getContext('2d', { willReadFrequently: true });
  if (!scanCtx) {
    throw new Error('Could not initialize 2D canvas for border cropping.');
  }
  scanCtx.drawImage(source, 0, 0, scanW, scanH);
  const scanData = scanCtx.getImageData(0, 0, scanW, scanH);
  const scaledCrop = findForegroundCropBox(scanData.data, scanW, scanH, metadata.crop_tol);

  const cropBox = {
    x: Math.round(scaledCrop.x / scale),
    y: Math.round(scaledCrop.y / scale),
    width: Math.max(1, Math.round(scaledCrop.width / scale)),
    height: Math.max(1, Math.round(scaledCrop.height / scale)),
  };

  // Clamp to original source bounds
  cropBox.x = Math.min(Math.max(0, cropBox.x), Math.max(0, srcW - 1));
  cropBox.y = Math.min(Math.max(0, cropBox.y), Math.max(0, srcH - 1));
  cropBox.width = Math.min(cropBox.width, srcW - cropBox.x);
  cropBox.height = Math.min(cropBox.height, srcH - cropBox.y);

  // Symmetric black square pad + resize directly into 224x224 canvas
  const squareCanvas = document.createElement('canvas');
  squareCanvas.width = size;
  squareCanvas.height = size;
  const sqCtx = squareCanvas.getContext('2d', { willReadFrequently: true });
  if (!sqCtx) {
    throw new Error('Could not initialize 2D canvas for resizing.');
  }
  sqCtx.fillStyle = '#000000';
  sqCtx.fillRect(0, 0, size, size);
  sqCtx.imageSmoothingEnabled = true;
  sqCtx.imageSmoothingQuality = 'high';

  const side = Math.max(cropBox.width, cropBox.height);
  const destW = (cropBox.width / side) * size;
  const destH = (cropBox.height / side) * size;
  const destX = (size - destW) / 2;
  const destY = (size - destH) / 2;

  sqCtx.drawImage(
    source,
    cropBox.x,
    cropBox.y,
    cropBox.width,
    cropBox.height,
    destX,
    destY,
    destW,
    destH,
  );

  const resized = sqCtx.getImageData(0, 0, size, size);
  const { tensor, enhancedRgba } = applyBenGrahamAndNormalize(resized.data, size, metadata);
  const preprocessedImageData = new ImageData(new Uint8ClampedArray(enhancedRgba), size, size);

  return { tensor, preprocessedImageData, cropBox };
}
