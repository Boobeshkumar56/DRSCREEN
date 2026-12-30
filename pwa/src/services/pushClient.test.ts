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

it('synthetic grades 0–4 show local alerts only at grade 2 or above', async () => {
  const { showNotification } = syntheticBrowser(true);
  vi.stubGlobal('Notification', { permission: 'granted' });
  for (const grade of [0, 1, 2, 3, 4]) {
    await showLocalReferableNotification(grade);
    expect(showNotification).toHaveBeenCalledTimes(Math.max(0, grade - 1));
  }
});
