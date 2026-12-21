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

const DEFAULT_API_URL =
  (import.meta.env?.VITE_API_BASE_URL as string | undefined) || 'http://localhost:8000';

export function loadPreferences(): AppPreferences {
  try {
    const raw = localStorage.getItem(PREFS_KEY);
    if (!raw) {
      return { language: 'en', apiBaseUrl: DEFAULT_API_URL, clinicId: 'PHC-DEFAULT' };
    }
    const parsed = JSON.parse(raw) as Partial<AppPreferences>;
    return {
      language: parsed.language === 'ta' ? 'ta' : 'en',
      apiBaseUrl:
        typeof parsed.apiBaseUrl === 'string' && parsed.apiBaseUrl.trim()
          ? parsed.apiBaseUrl.trim().replace(/\/+$/, '')
          : DEFAULT_API_URL,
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
