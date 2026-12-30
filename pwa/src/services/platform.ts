// Thin platform abstraction so Phase 3 Capacitor native wrapping
// (`@capacitor/core`, `@capacitor/camera`) needs zero UI/ML changes.

export interface PlatformCapabilities {
  isNative: boolean;
  hasMediaDevices: boolean;
  hasServiceWorker: boolean;
  hasPushManager: boolean;
}

export function getPlatformCapabilities(): PlatformCapabilities {
  const cap = (window as unknown as { Capacitor?: { isNativePlatform?: () => boolean } }).Capacitor;
  return {
    isNative: Boolean(cap?.isNativePlatform?.()),
    hasMediaDevices: typeof navigator !== 'undefined' && Boolean(navigator.mediaDevices?.getUserMedia),
    hasServiceWorker: typeof navigator !== 'undefined' && 'serviceWorker' in navigator,
    hasPushManager: typeof window !== 'undefined' && 'PushManager' in window,
  };
}

export function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error('Failed to read selected image file.'));
    reader.readAsDataURL(file);
  });
}

/**
 * Memory-efficient mobile image loader:
 * - Applies EXIF orientation via createImageBitmap({ imageOrientation: 'from-image' })
 * - Downscales oversized camera photos (> maxDim) to prevent mobile OOM crashes
 * - Falls back to readFileAsDataUrl if createImageBitmap is unavailable
 */
export async function readFileToSafeDataUrl(file: File, maxDim = 1280): Promise<string> {
  if (typeof createImageBitmap !== 'function') {
    return readFileAsDataUrl(file);
  }
  let bitmap: ImageBitmap | null = null;
  try {
    bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
    const { width, height } = bitmap;
    const scale = Math.max(width, height) > maxDim ? maxDim / Math.max(width, height) : 1;
    const targetW = Math.max(1, Math.round(width * scale));
    const targetH = Math.max(1, Math.round(height * scale));

    const canvas = document.createElement('canvas');
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      return readFileAsDataUrl(file);
    }
    ctx.drawImage(bitmap, 0, 0, targetW, targetH);
    return canvas.toDataURL('image/jpeg', 0.92);
  } catch {
    return readFileAsDataUrl(file);
  } finally {
    bitmap?.close();
  }
}

export function loadImageElement(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Could not decode image. Ensure it is a valid PNG/JPEG fundus photo.'));
    img.src = src;
  });
}

const PREFS_KEY = 'drscreen_prefs_v1';

export interface AppPreferences {
  language: 'en' | 'ta';
  apiBaseUrl: string;
  clinicId: string;
}

const DEFAULT_API_URL = ((import.meta.env?.VITE_API_BASE_URL as string | undefined) ?? '')
  .trim()
  .replace(/\/+$/, '');

function resolveApiBaseUrl(raw?: string): string {
  const trimmed = typeof raw === 'string' ? raw.trim().replace(/\/+$/, '') : '';
  if (!trimmed) return DEFAULT_API_URL;
  // On HTTPS origins (e.g. ngrok mobile preview), legacy http://localhost:8000 points
  // at the phone itself and is blocked as mixed content — fall back to same-origin proxy.
  if (
    typeof window !== 'undefined' &&
    window.location.protocol === 'https:' &&
    /^http:\/\/(localhost|127\.0\.0\.1)(:8000)?$/i.test(trimmed)
  ) {
    return DEFAULT_API_URL;
  }
  return trimmed;
}

export function loadPreferences(): AppPreferences {
  try {
    const raw = localStorage.getItem(PREFS_KEY);
    if (!raw) {
      return { language: 'en', apiBaseUrl: DEFAULT_API_URL, clinicId: 'PHC-DEFAULT' };
    }
    const parsed = JSON.parse(raw) as Partial<AppPreferences>;
    return {
      language: parsed.language === 'ta' ? 'ta' : 'en',
      apiBaseUrl: resolveApiBaseUrl(parsed.apiBaseUrl),
      clinicId:
        typeof parsed.clinicId === 'string' && parsed.clinicId.trim()
          ? parsed.clinicId.trim()
          : 'PHC-DEFAULT',
    };
  } catch {
    return { language: 'en', apiBaseUrl: DEFAULT_API_URL, clinicId: 'PHC-DEFAULT' };
  }
}

export function savePreferences(prefs: AppPreferences): void {
  localStorage.setItem(PREFS_KEY, JSON.stringify(prefs));
}
