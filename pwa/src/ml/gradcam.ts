import { CONV_CHANNELS, CONV_SPATIAL, MODEL_INPUT_SIZE } from './types';

/**
 * Computes zero-backprop 7x7 Class Activation Map for `classWeights` (length 960)
 * against `convFeatures` shaped [1, 960, 7, 7] (NCHW flattened, length 47040).
 * Applies ReLU and max-normalization into [0, 1].
 */
export function computeCam7x7(
  convFeatures: Float32Array,
  classWeights: number[],
  channels: number = CONV_CHANNELS,
  spatial: number = CONV_SPATIAL,
): Float32Array {
  const hw = spatial * spatial;
  if (convFeatures.length < channels * hw) {
    throw new Error(
      `convFeatures length (${convFeatures.length}) smaller than expected (${channels * hw}).`,
    );
  }
  if (classWeights.length < channels) {
    throw new Error(
      `classWeights length (${classWeights.length}) smaller than expected (${channels}).`,
    );
  }

  const cam = new Float32Array(hw);
  let maxVal = 0;

  for (let y = 0; y < spatial; y++) {
    for (let x = 0; x < spatial; x++) {
      const pos = y * spatial + x;
      let acc = 0;
      for (let c = 0; c < channels; c++) {
        acc += classWeights[c] * convFeatures[c * hw + pos];
      }
      const relu = acc > 0 ? acc : 0;
      cam[pos] = relu;
      if (relu > maxVal) maxVal = relu;
    }
  }

  if (maxVal > 1e-8) {
    for (let i = 0; i < hw; i++) {
      cam[i] /= maxVal;
    }
  } else {
    cam.fill(0);
  }

  return cam;
}

/**
 * Maps a normalized value v in [0, 1] to a JET RGB triplet in [0, 255].
 */
export function jetColormap(v: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, v));
  const r = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 3)));
  const g = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 2)));
  const b = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 1)));
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

/**
 * Bilinearly upscales a 7x7 heatmap to `outSize x outSize` (default 224x224).
 */
export function upscaleHeatmapBilinear(
  heatmap: Float32Array,
  srcSize: number = CONV_SPATIAL,
  outSize: number = MODEL_INPUT_SIZE,
): Float32Array {
  const out = new Float32Array(outSize * outSize);
  const scale = (srcSize - 1) / Math.max(1, outSize - 1);

  for (let y = 0; y < outSize; y++) {
    const sy = y * scale;
    const y0 = Math.floor(sy);
    const y1 = Math.min(srcSize - 1, y0 + 1);
    const dy = sy - y0;

    for (let x = 0; x < outSize; x++) {
      const sx = x * scale;
      const x0 = Math.floor(sx);
      const x1 = Math.min(srcSize - 1, x0 + 1);
      const dx = sx - x0;

      const v00 = heatmap[y0 * srcSize + x0];
      const v01 = heatmap[y0 * srcSize + x1];
      const v10 = heatmap[y1 * srcSize + x0];
      const v11 = heatmap[y1 * srcSize + x1];

      const top = v00 * (1 - dx) + v01 * dx;
      const bot = v10 * (1 - dx) + v11 * dx;
      out[y * outSize + x] = top * (1 - dy) + bot * dy;
    }
  }

  return out;
}

/**
 * Blends an upscaled [0, 1] heatmap rendered with the JET colormap onto a base ImageData.
 */
export function blendHeatmapOnImageData(
  baseImage: ImageData,
  heatmap224: Float32Array,
  alpha = 0.45,
): ImageData {
  const clampedAlpha = Math.min(1, Math.max(0, alpha));
  const invAlpha = 1 - clampedAlpha;
  const { width, height, data } = baseImage;
  const total = width * height;
  const out = new Uint8ClampedArray(data.length);

  for (let i = 0; i < total; i++) {
    const [jr, jg, jb] = jetColormap(heatmap224[i] ?? 0);
    const p = i * 4;
    out[p] = Math.round(data[p] * invAlpha + jr * clampedAlpha);
    out[p + 1] = Math.round(data[p + 1] * invAlpha + jg * clampedAlpha);
    out[p + 2] = Math.round(data[p + 2] * invAlpha + jb * clampedAlpha);
    out[p + 3] = 255;
  }

  return new ImageData(out, width, height);
}

/**
 * Renders an ImageData object to a PNG data URL via an offscreen Canvas.
 */
export function imageDataToDataUrl(imageData: ImageData): string {
  const canvas = document.createElement('canvas');
  canvas.width = imageData.width;
  canvas.height = imageData.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Could not initialize 2D canvas context.');
  ctx.putImageData(imageData, 0, 0);
  return canvas.toDataURL('image/png');
}

/**
 * Convenience pipeline: compute 7x7 CAM, upscale to 224x224, blend over preprocessed
 * retina image, and return both heatmap array and PNG data URL.
 */
export function generateGradCamOverlay(
  convFeatures: Float32Array,
  classWeights: number[],
  baseImageData: ImageData,
  alpha = 0.45,
): { cam7x7: Float32Array; heatmap224: Float32Array; overlayImageData: ImageData; overlayDataUrl: string } {
  const cam7x7 = computeCam7x7(convFeatures, classWeights);
  const heatmap224 = upscaleHeatmapBilinear(cam7x7, CONV_SPATIAL, baseImageData.width);
  const overlayImageData = blendHeatmapOnImageData(baseImageData, heatmap224, alpha);
  const overlayDataUrl = imageDataToDataUrl(overlayImageData);
  return { cam7x7, heatmap224, overlayImageData, overlayDataUrl };
}
