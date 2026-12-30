import { expect, test } from '@playwright/test';

test.use({ viewport: { width: 360, height: 800 } });

test('Settings shows the running build below the sticky header after scrolling and offline reload', async ({ page, context }) => {
  await page.setViewportSize({ width: 375, height: 667 });
  await page.goto('/');
  await page.waitForFunction(() => !!navigator.serviceWorker.controller);
  const version = page.getByTestId('build-version');
  const nav = page.locator('nav button');
  const scrollDown = async () => {
    await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
    await page.waitForFunction(() => window.scrollY > 100);
  };
  const checkVersion = async (label: string) => {
    await nav.last().click();
    await expect(page.getByText(label, { exact: true })).toBeInViewport({ ratio: 1 });
    await expect(version).toHaveText(/^\d{8}T\d{6}Z$/);
    await expect(version).toBeInViewport({ ratio: 1 });
    // Intersection alone misses text covered by the sticky header.
    await expect.poll(() => version.evaluate(el => {
      const box = el.getBoundingClientRect();
      return document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2) === el;
    })).toBe(true);
  };
  await scrollDown();
  await checkVersion('Build version');
  const installed = await version.innerText();
  await page.getByText('தமிழ் (TA)').click();
  await nav.first().click();
  await scrollDown();
  await checkVersion('செயலி பதிப்பு');
  await scrollDown();
  await checkVersion('செயலி பதிப்பு');
  await context.setOffline(true);
  await page.reload();
  await checkVersion('செயலி பதிப்பு');
  await expect(version).toHaveText(installed);
});

test('language changes immediately and persists across online and offline reloads', async ({ page, context }) => {
  const button = (name: string) => page.getByRole('button', { name, exact: true });
  const fits = async () => {
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  };
  await page.goto('/');
  await page.evaluate(async () => { await navigator.serviceWorker.ready; });
  await button('Settings').click();
  await button('தமிழ் (TA)').click();
  await expect(page.locator('html')).toHaveAttribute('lang', 'ta');
  await expect(page.getByText('செயலி மற்றும் அறிக்கையின் மொழி')).toBeVisible();
  await expect(button('தமிழ் (TA)')).toHaveAttribute('aria-pressed', 'true');
  await fits();
  await button('வரலாறு').click();
  await expect(page.getByText('பரிசோதனை வரலாறும் வரிசையும்')).toBeVisible();
  await fits();
  await page.reload();
  await expect(page.getByText('நோயாளர் குறியீடு')).toBeVisible();
  await expect(page.getByText('மாதிரி தயார்')).toBeVisible({ timeout: 30000 });
  await fits();
  await context.setOffline(true);
  await page.reload();
  await expect(button('படத்தொகுப்பு')).toBeVisible();
  await expect(page.getByText('இணையமில்லை', { exact: true })).toBeVisible();
  await button('அமைப்புகள்').click();
  await button('English (EN)').click();
  await expect(page.getByText('Settings & Diagnostics')).toBeVisible();
  await page.reload();
  await expect(page.locator('html')).toHaveAttribute('lang', 'en');
  await expect(page.getByText('Patient Code')).toBeVisible();
});
