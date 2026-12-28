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
 * OpenCV BORDER_REFLECT_101 index mapping: d c b | a b c d | c b a
 */
export function reflect101(idx: number, length: number): number {
  if (length <= 1) return 0;
  let i = idx;
  while (i < 0 || i >= length) {
    if (i < 0) i = -i;
    if (i >= length) i = 2 * length - 2 - i;
  }
  return i;
}

/**
 * Separable 1D horizontal + vertical Gaussian blur over a single Float32 channel.
 * Uses BORDER_REFLECT_101 to match OpenCV cv2.GaussianBlur default border mode.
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
        const sx = reflect101(x + k, width);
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
        const sy = reflect101(y + k, height);
        acc += temp[sy * width + x] * kernel[k + radius];
      }
      dst[rowOff + x] = acc;
    }
  }

  return dst;
}

/**
 * Finds the tight bounding box of pixels whose OpenCV-matched uint8 grayscale exceeds `tol`.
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
      // Match OpenCV cv2.cvtColor(RGB2GRAY) uint8 rounding
      const luma = Math.round(0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2]);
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
 * Crop using exact row/col foreground masks (matching Python `np.ix_(mask.any(1), mask.any(0))`)
 * and symmetrically pad with black pixels to a square `(side x side)` RGBA buffer.
 */
export function cropMaskAndPadToSquare(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  tol = 7,
): { squareRgba: Uint8ClampedArray; side: number; cropBox: { x: number; y: number; width: number; height: number } } {
  const rowActive = new Uint8Array(srcH);
  const colActive = new Uint8Array(srcW);
  let activeRowCount = 0;
  let activeColCount = 0;

  for (let y = 0; y < srcH; y++) {
    const rowOff = y * srcW;
    for (let x = 0; x < srcW; x++) {
      const idx = (rowOff + x) * 4;
      // Match OpenCV cv2.cvtColor(RGB2GRAY) 14-bit fixed-point rounding
      const luma = (rgba[idx] * 4899 + rgba[idx + 1] * 9617 + rgba[idx + 2] * 1868 + 8192) >> 14;
      if (luma > tol) {
        if (!rowActive[y]) {
          rowActive[y] = 1;
          activeRowCount++;
        }
        if (!colActive[x]) {
          colActive[x] = 1;
          activeColCount++;
        }
      }
    }
  }

  let keptRows: number[];
  let keptCols: number[];
  if (activeRowCount === 0 || activeColCount === 0) {
    keptRows = Array.from({ length: srcH }, (_, i) => i);
    keptCols = Array.from({ length: srcW }, (_, i) => i);
  } else {
    keptRows = [];
    for (let y = 0; y < srcH; y++) if (rowActive[y]) keptRows.push(y);
    keptCols = [];
    for (let x = 0; x < srcW; x++) if (colActive[x]) keptCols.push(x);
  }

  const ch = keptRows.length;
  const cw = keptCols.length;
  const side = Math.max(cw, ch);
  const top = (side - ch) >> 1;
  const left = (side - cw) >> 1;
  const squareRgba = new Uint8ClampedArray(side * side * 4);
  for (let i = 3; i < squareRgba.length; i += 4) {
    squareRgba[i] = 255;
  }

  for (let dy = 0; dy < ch; dy++) {
    const sy = keptRows[dy];
    const srcRow = sy * srcW;
    const dstRow = (top + dy) * side + left;
    for (let dx = 0; dx < cw; dx++) {
      const s = (srcRow + keptCols[dx]) * 4;
      const d = (dstRow + dx) * 4;
      squareRgba[d] = rgba[s];
      squareRgba[d + 1] = rgba[s + 1];
      squareRgba[d + 2] = rgba[s + 2];
    }
  }

  const cropBox = {
    x: keptCols[0],
    y: keptRows[0],
    width: keptCols[keptCols.length - 1] - keptCols[0] + 1,
    height: keptRows[keptRows.length - 1] - keptRows[0] + 1,
  };
  return { squareRgba, side, cropBox };
}

/**
 * Area-averaging resize matching OpenCV `cv2.resize(..., (dstSize, dstSize), interpolation=cv2.INTER_AREA)`.
 * Falls back to bilinear interpolation when upscaling (srcSide < dstSize).
 */
export function resizeAreaRgba(
  srcRgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  dstSize: number,
): Uint8ClampedArray {
  const dst = new Uint8ClampedArray(dstSize * dstSize * 4);
  const scaleX = srcW / dstSize;
  const scaleY = srcH / dstSize;

  if (scaleX < 1.0 || scaleY < 1.0) {
    // Bilinear fallback for tiny inputs
    for (let dy = 0; dy < dstSize; dy++) {
      const fy = (dy + 0.5) * scaleY - 0.5;
      const y0 = Math.max(0, Math.min(srcH - 1, Math.floor(fy)));
      const y1 = Math.max(0, Math.min(srcH - 1, y0 + 1));
      const wy = fy - y0;
      for (let dx = 0; dx < dstSize; dx++) {
        const fx = (dx + 0.5) * scaleX - 0.5;
        const x0 = Math.max(0, Math.min(srcW - 1, Math.floor(fx)));
        const x1 = Math.max(0, Math.min(srcW - 1, x0 + 1));
        const wx = fx - x0;
        const dIdx = (dy * dstSize + dx) * 4;
        for (let c = 0; c < 3; c++) {
          const v00 = srcRgba[(y0 * srcW + x0) * 4 + c];
          const v01 = srcRgba[(y0 * srcW + x1) * 4 + c];
          const v10 = srcRgba[(y1 * srcW + x0) * 4 + c];
          const v11 = srcRgba[(y1 * srcW + x1) * 4 + c];
          const val = (v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy;
          dst[dIdx + c] = Math.min(255, Math.max(0, Math.round(val)));
        }
        dst[dIdx + 3] = 255;
      }
    }
    return dst;
  }

  for (let dy = 0; dy < dstSize; dy++) {
    const sy0 = dy * scaleY;
    const sy1 = (dy + 1) * scaleY;
    const iy0 = Math.floor(sy0);
    const iy1 = Math.min(srcH - 1, Math.floor(sy1 - 1e-9));

    for (let dx = 0; dx < dstSize; dx++) {
      const sx0 = dx * scaleX;
      const sx1 = (dx + 1) * scaleX;
      const ix0 = Math.floor(sx0);
      const ix1 = Math.min(srcW - 1, Math.floor(sx1 - 1e-9));

      let sumR = 0;
      let sumG = 0;
      let sumB = 0;
      let sumW = 0;

      for (let sy = iy0; sy <= iy1; sy++) {
        const wy = Math.min(sy + 1, sy1) - Math.max(sy, sy0);
        const rowOff = sy * srcW;
        for (let sx = ix0; sx <= ix1; sx++) {
          const wx = Math.min(sx + 1, sx1) - Math.max(sx, sx0);
          const w = wx * wy;
          const sIdx = (rowOff + sx) * 4;
          sumR += w * srcRgba[sIdx];
          sumG += w * srcRgba[sIdx + 1];
          sumB += w * srcRgba[sIdx + 2];
          sumW += w;
        }
      }

      const dIdx = (dy * dstSize + dx) * 4;
      const invW = sumW > 0 ? 1.0 / sumW : 1.0;
      dst[dIdx] = Math.min(255, Math.max(0, Math.round(sumR * invW)));
      dst[dIdx + 1] = Math.min(255, Math.max(0, Math.round(sumG * invW)));
      dst[dIdx + 2] = Math.min(255, Math.max(0, Math.round(sumB * invW)));
      dst[dIdx + 3] = 255;
    }
  }

  return dst;
}

/**
 * Pure pixel-level Ben Graham local contrast enhancement + ImageNet NCHW normalization.
 * Matches Python `cv2.GaussianBlur(uint8)` + `cv2.addWeighted(src, 4, blurred, -4, 128)`.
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
    // OpenCV GaussianBlur on uint8 rounds blurred channel to uint8 before addWeighted
    const er = rBlur
      ? Math.min(255, Math.max(0, Math.round(4.0 * r[i] - 4.0 * Math.round(rBlur[i]) + 128.0)))
      : Math.round(r[i]);
    const eg = gBlur
      ? Math.min(255, Math.max(0, Math.round(4.0 * g[i] - 4.0 * Math.round(gBlur[i]) + 128.0)))
      : Math.round(g[i]);
    const eb = bBlur
      ? Math.min(255, Math.max(0, Math.round(4.0 * b[i] - 4.0 * Math.round(bBlur[i]) + 128.0)))
      : Math.round(b[i]);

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

/**
 * Full pixel-level preprocessing pipeline matching Python `preprocess_fundus_rgb` + `normalize_for_model`.
 * Works identically in browser and Node/Vitest without canvas resampling differences.
 */
export function preprocessFundusPixels(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  metadata: ModelMetadata = DEFAULT_MODEL_METADATA,
): { tensor: Float32Array; enhancedRgba: Uint8ClampedArray; cropBox: { x: number; y: number; width: number; height: number } } {
  const size = metadata.input_size || MODEL_INPUT_SIZE;
  const { squareRgba, side, cropBox } = cropMaskAndPadToSquare(rgba, srcW, srcH, metadata.crop_tol);
  const resized = resizeAreaRgba(squareRgba, side, side, size);
  const { tensor, enhancedRgba } = applyBenGrahamAndNormalize(resized, size, metadata);
  return { tensor, enhancedRgba, cropBox };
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
 * Full browser preprocessing pipeline matching Python `preprocess_fundus_rgb`:
 *  1. Full-resolution border crop (gray > crop_tol)
 *  2. Symmetric black square pad to max(w, h)
 *  3. Area-averaging resize to 224x224
 *  4. Ben Graham local contrast (sigma = 10.0, reflect-101, uint8 rounding)
 *  5. ImageNet NCHW Float32Array[150528]
 */
export function preprocessFundusImage(
  source: CanvasImageSource,
  metadata: ModelMetadata = DEFAULT_MODEL_METADATA,
): PreprocessOutput {
  const size = metadata.input_size || MODEL_INPUT_SIZE;
  const { width: srcW, height: srcH } = getSourceDimensions(source);

  const srcCanvas = document.createElement('canvas');
  srcCanvas.width = srcW;
  srcCanvas.height = srcH;
  const srcCtx = srcCanvas.getContext('2d', { willReadFrequently: true });
  if (!srcCtx) {
    throw new Error('Could not initialize 2D canvas for full-resolution preprocessing.');
  }
  srcCtx.drawImage(source, 0, 0, srcW, srcH);
  const srcData = srcCtx.getImageData(0, 0, srcW, srcH);

  const { tensor, enhancedRgba, cropBox } = preprocessFundusPixels(srcData.data, srcW, srcH, metadata);
  const preprocessedImageData = new ImageData(new Uint8ClampedArray(enhancedRgba), size, size);

  return { tensor, preprocessedImageData, cropBox };
}
