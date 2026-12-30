import { getPlatformCapabilities } from './platform';
import type { ReportLanguage } from '../db/dexie';

const VAPID_PUBLIC_KEY = (import.meta.env?.VITE_VAPID_PUBLIC_KEY as string | undefined) || '';

function urlBase64ToUint8Array(base64String: string): Uint8Array<ArrayBuffer> {
  const padding = '='.repeat((4 - (base64String.length % 4)) % 4);
  const base64 = (base64String + padding).replace(/-/g, '+').replace(/_/g, '/');
  const raw = window.atob(base64);
  const output = new Uint8Array(new ArrayBuffer(raw.length));
  for (let i = 0; i < raw.length; i++) {
    output[i] = raw.charCodeAt(i);
  }
  return output;
}

/**
 * Triggers an immediate local notification through the Service Worker when
 * Referable DR is detected offline (no server round-trip required).
 */
export async function showLocalReferableNotification(
  referable: boolean,
  grade: number,
  language: ReportLanguage = 'en',
): Promise<void> {
  if (!(referable || grade >= 2) || typeof Notification === 'undefined' || Notification.permission !== 'granted') {
    return;
  }
  const caps = getPlatformCapabilities();
  const title = language === 'ta'
    ? 'DRScreen — பரிந்துரை அறிவிப்பு'
    : 'DRScreen — Referral alert';
  const body = language === 'ta'
    ? 'விவரங்களுக்கு DRScreen செயலியைத் திறக்கவும்.'
    : 'Open DRScreen to review a new referral.';

  if (caps.hasServiceWorker) {
    try {
      const reg = await navigator.serviceWorker.ready;
      await reg.showNotification(title, {
        body,
        icon: '/icons/icon-192.png',
        badge: '/icons/icon-192.png',
      });
      return;
    } catch {
      // Fallback below
    }
  }

  try {
    new Notification(title, { body, icon: '/icons/icon-192.png' });
  } catch {
    // Ignore environments where window.Notification constructor is disallowed.
  }
}

export interface PushSubscribeResult {
  ok: boolean;
  message: string;
}

/**
 * Requests notification permission, registers a browser VAPID PushSubscription,
 * and posts it to the FastAPI backend `/api/v1/push/subscribe`.
 */
export async function subscribeToWebPush(
  apiBaseUrl: string,
  clinicId = 'PHC-DEFAULT',
  vapidKeyOverride?: string,
  language: ReportLanguage = 'en',
): Promise<PushSubscribeResult> {
  const tamil = language === 'ta';
  const caps = getPlatformCapabilities();
  const ios = /iPhone|iPad|iPod/.test(navigator.userAgent) ||
    (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  if (ios && !(navigator as Navigator & { standalone?: boolean }).standalone &&
      !window.matchMedia('(display-mode: standalone)').matches) {
    return { ok: false, message: tamil ? 'முகப்புத் திரையில் இருந்து DRScreen செயலியைத் திறக்கவும்.' :
      'Open DRScreen from your Home Screen to enable notifications on iOS.' };
  }
  if (!caps.hasServiceWorker || !caps.hasPushManager || typeof Notification === 'undefined') {
    return { ok: false, message: tamil ? 'இந்த உலாவியில் இணைய அறிவிப்புகளுக்கு ஆதரவு இல்லை.' : 'Web Push is not supported in this browser.' };
  }

  const vapidKey = (vapidKeyOverride || VAPID_PUBLIC_KEY).trim();
  if (!vapidKey || vapidKey.startsWith('<')) {
    return {
      ok: false,
      message: tamil ? 'VITE_VAPID_PUBLIC_KEY இன்னும் அமைக்கப்படவில்லை.' :
        'VITE_VAPID_PUBLIC_KEY is not configured yet. Generate VAPID keys with `npx --yes web-push generate-vapid-keys`.',
    };
  }

  try {
    // Keep the permission request in the tap handler, before any async work.
    const permission = Notification.permission === 'default'
      ? await Notification.requestPermission() : Notification.permission;
    if (permission !== 'granted') {
      return { ok: false, message: tamil ? 'சாதன அமைப்புகளில் DRScreen அறிவிப்புகளை அனுமதிக்கவும்.' :
        'Allow notifications for DRScreen in device settings, then retry.' };
    }
    const registration = await navigator.serviceWorker.ready;
    let subscription = await registration.pushManager.getSubscription();
    if (!subscription) {
      subscription = await registration.pushManager.subscribe({
        userVisibleOnly: true,
        applicationServerKey: urlBase64ToUint8Array(vapidKey),
      });
    }

    const subJson = subscription.toJSON();
    const res = await fetch(`${apiBaseUrl}/api/v1/push/subscribe`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        endpoint: subJson.endpoint,
        keys: subJson.keys,
        clinic_id: clinicId,
      }),
    });

    if (!res.ok || (await res.json()).subscribed !== true) {
      return { ok: false, message: tamil ? `அறிவிப்புப் பதிவைச் சேவையகம் மறுத்தது (HTTP ${res.status}).` : `Server rejected push subscription (HTTP ${res.status}).` };
    }
    return { ok: true, message: tamil ? 'பரிந்துரை தேவைப்படும் DR பரிசோதனைகளுக்கு அறிவிப்புகள் இயக்கப்பட்டன.' : 'Clinic push alerts enabled for Referable DR cases.' };
  } catch {
    return {
      ok: false,
      message: tamil ? 'இணைய அறிவிப்புகளை இயக்க முடியவில்லை.' : 'Failed to enable Web Push alerts. Check your connection and permissions.',
    };
  }
}

export async function testWebPush(apiBaseUrl: string, language: ReportLanguage): Promise<string> {
  const ta = language === 'ta';
  try {
    const reg = await navigator.serviceWorker.ready;
    const sub = await reg.pushManager.getSubscription();
    if (!sub) return ta ? 'முதலில் அறிவிப்புகளை இயக்கவும்.' : 'Enable notifications on this device first.';
    const { endpoint, keys } = sub.toJSON();
    const res = await fetch(`${apiBaseUrl}/api/v1/push/test`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ endpoint, keys, language }),
    });
    if (res.status === 429) return ta ? '30 வினாடிகள் கழித்து முயலவும்.' : 'Wait 30 seconds and retry.';
    if (res.ok && (await res.json()).accepted === true) {
      return ta ? 'சேவை ஏற்றுக்கொண்டது. TEST அறிவிப்பைச் சரிபார்க்கவும்.' :
        'Push service accepted the request. Check for the TEST notification.';
    }
  } catch {
    // Never expose subscription credentials or raw network errors.
  }
  return ta ? 'அறிவிப்புகளை இயக்கி மீண்டும் முயலவும்.' : 'Test failed. Check connectivity and enable notifications again.';
}

export async function getCurrentPushStatus(): Promise<'granted' | 'denied' | 'default' | 'unsupported'> {
  if (typeof Notification === 'undefined') return 'unsupported';
  return Notification.permission;
}
