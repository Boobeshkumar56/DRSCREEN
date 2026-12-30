import { afterEach, expect, it, vi } from 'vitest';
import { showLocalReferableNotification, subscribeToWebPush, testWebPush } from './pushClient';

afterEach(() => vi.unstubAllGlobals());

function syntheticBrowser(standalone: boolean) {
  const showNotification = vi.fn();
  const sub = { toJSON: () => ({ endpoint: 'https://web.push.apple.com/SYNTHETIC-TEST',
    keys: { auth: 'synthetic', p256dh: 'synthetic' } }) };
  const manager = { getSubscription: vi.fn().mockResolvedValue(null), subscribe: vi.fn().mockResolvedValue(sub) };
  vi.stubGlobal('navigator', {
    userAgent: 'iPhone', standalone,
    serviceWorker: { ready: Promise.resolve({ pushManager: manager, showNotification }) },
  });
  vi.stubGlobal('matchMedia', () => ({ matches: false }));
  vi.stubGlobal('Notification', { permission: 'default', requestPermission: vi.fn().mockResolvedValue('granted') });
  vi.stubGlobal('PushManager', class {});
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, json: async () => ({ subscribed: true, accepted: true }) }));
  return { showNotification, manager, sub };
}

it('guides iPhone tabs to the Home Screen without asking for permission', async () => {
  syntheticBrowser(false);
  expect((await subscribeToWebPush('')).message).toContain('Home Screen');
  expect(Notification.requestPermission).not.toHaveBeenCalled();
});

it('requests permission on tap and reuses the installed subscription for a device-only test', async () => {
  const { manager, sub } = syntheticBrowser(true);
  const pending = subscribeToWebPush('', 'SYNTHETIC', 'BAAA');
  expect(Notification.requestPermission).toHaveBeenCalledOnce();
  expect((await pending).ok).toBe(true);
  expect(manager.subscribe).toHaveBeenCalledWith(expect.objectContaining({ userVisibleOnly: true }));
  manager.getSubscription.mockResolvedValue(sub);
  expect(await testWebPush('', 'en')).toContain('accepted');
  expect(vi.mocked(fetch).mock.calls.map(([url]) => url)).toEqual(['/api/v1/push/subscribe', '/api/v1/push/test']);
  expect(manager.subscribe).toHaveBeenCalledOnce();
});

it('fires local alerts for unified referable cases (grade >= 2 or referable=true score-only)', async () => {
  const { showNotification } = syntheticBrowser(true);
  vi.stubGlobal('Notification', { permission: 'granted' });

  // Non-referable G0 & G1 stay silent
  await showLocalReferableNotification(false, 0);
  await showLocalReferableNotification(false, 1);
  expect(showNotification).toHaveBeenCalledTimes(0);

  // Score-only referable (G1 with referable=true) MUST notify
  await showLocalReferableNotification(true, 1);
  expect(showNotification).toHaveBeenCalledTimes(1);

  // Conflicting G2 with referable=false still notifies by unified grade >= 2 union
  await showLocalReferableNotification(false, 2);
  expect(showNotification).toHaveBeenCalledTimes(2);

  // Standard G3 & G4 notify
  await showLocalReferableNotification(true, 3);
  await showLocalReferableNotification(true, 4);
  expect(showNotification).toHaveBeenCalledTimes(4);
});
