import { expect, test } from '@playwright/test';

test.use({ viewport: { width: 360, height: 800 } });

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
