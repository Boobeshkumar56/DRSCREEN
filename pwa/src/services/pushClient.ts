import { getPlatformCapabilities } from './platform';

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
  patientCode: string,
  className: string,
  grade: number,
): Promise<void> {
  if (typeof Notification === 'undefined' || Notification.permission !== 'granted') {
    return;
  }
  const caps = getPlatformCapabilities();
  const title = `DRScreen Alert — Referable DR (${className})`;
  const body = `Patient ${patientCode} flagged as Grade ${grade} (${className}). Arrange timely ophthalmology referral.`;

  if (caps.hasServiceWorker) {
    try {
      const reg = await navigator.serviceWorker.ready;
      await reg.showNotification(title, {
        body,
        icon: '/icons/icon-192.png',
        badge: '/icons/icon-192.png',
        tag: `drscreen-offline-${patientCode}`,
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
): Promise<PushSubscribeResult> {
  const caps = getPlatformCapabilities();
  if (!caps.hasServiceWorker || !caps.hasPushManager) {
    return { ok: false, message: 'Web Push is not supported in this browser.' };
  }

  const vapidKey = (vapidKeyOverride || VAPID_PUBLIC_KEY).trim();
  if (!vapidKey || vapidKey.startsWith('<')) {
    return {
      ok: false,
      message:
        'VITE_VAPID_PUBLIC_KEY is not configured yet. Generate VAPID keys with `npx --yes web-push generate-vapid-keys`.',
    };
  }

  const permission = await Notification.requestPermission();
  if (permission !== 'granted') {
    return { ok: false, message: 'Notification permission was denied by the user.' };
  }

  try {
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

    if (!res.ok) {
      return { ok: false, message: `Server rejected push subscription (HTTP ${res.status}).` };
    }
    return { ok: true, message: 'Clinic push alerts enabled for Referable DR cases.' };
  } catch (err) {
    return {
      ok: false,
      message: err instanceof Error ? err.message : 'Failed to enable Web Push alerts.',
    };
  }
}

export async function getCurrentPushStatus(): Promise<'granted' | 'denied' | 'default' | 'unsupported'> {
  if (typeof Notification === 'undefined') return 'unsupported';
  return Notification.permission;
}
