import { expect, test } from '@playwright/test';

// Chrome supports notification permissions in headless mode on this test host.
test.use({ channel: 'chrome' });

test('synthetic push event displays a TEST notification without a screening', async ({ browserName, context, page, baseURL }) => {
  test.skip(browserName !== 'chromium', 'Uses the Chromium service worker test protocol');
  const origin = new URL(baseURL!).origin;
  await context.grantPermissions(['notifications'], { origin });
  const cdp = await context.newCDPSession(page);
  let registrationId = '';
  cdp.on('ServiceWorker.workerRegistrationUpdated', ({ registrations }) => {
    const registration = registrations.find(r => r.scopeURL === origin + '/' && !r.isDeleted);
    if (registration) registrationId = registration.registrationId;
  });
  await cdp.send('ServiceWorker.enable');
  await page.goto('/');
  await page.waitForFunction(() => !!navigator.serviceWorker.controller);
  expect(await page.evaluate(() => Notification.permission)).toBe('granted');
  const worker = context.serviceWorkers()[0];
  // Headless Chrome may dismiss notifications immediately. Record only after
  // the real showNotification promise succeeds, without replacing delivery.
  await worker.evaluate(() => {
    const scope = globalThis as unknown as ServiceWorkerGlobalScope & { shown?: object };
    const reg = scope.registration;
    const show = reg.showNotification.bind(reg);
    reg.showNotification = async (title, options) => {
      await show(title, options);
      scope.shown = { title, body: options?.body, tag: options?.tag };
    };
  });
  await expect.poll(() => registrationId).not.toBe('');
  const payload = {
    title: 'DRScreen — TEST',
    body: 'Synthetic notification only. No patient screening or result.',
    tag: 'drscreen-device-test',
  };
  await cdp.send('ServiceWorker.deliverPushMessage', {
    origin, registrationId, data: JSON.stringify(payload),
  });
  await expect.poll(() => worker.evaluate(() =>
    (globalThis as { shown?: object }).shown
  )).toEqual(payload);
  await page.evaluate(async () => {
    const reg = await navigator.serviceWorker.ready;
    (await reg.getNotifications({ tag: 'drscreen-device-test' })).forEach(n => n.close());
  });
  await page.getByText('History', { exact: true }).click();
  await expect(page.getByText('No screenings in this view')).toBeVisible();
});
