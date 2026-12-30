import { expect, test } from '@playwright/test';

const VIEWPORTS = [
  { name: '360x800', width: 360, height: 800 },
  { name: '412x915', width: 412, height: 915 },
];

for (const vp of VIEWPORTS) {
  test.describe(`Mobile viewport ${vp.name}`, () => {
    test.use({ viewport: { width: vp.width, height: vp.height } });

    test('layout, touch targets, manifest icons, and model ready', async ({ page }) => {
      await page.goto('/');

      // 1. Sticky header should not overlap safety banner
      const banner = page.locator('text=Screening & Triage Support Only');
      const headerTitle = page.locator('h1', { hasText: 'DRScreen' });
      await expect(banner).toBeVisible();
      await expect(headerTitle).toBeVisible();

      const bannerBox = await banner.boundingBox();
      const headerBox = await headerTitle.boundingBox();
      expect(bannerBox).not.toBeNull();
      expect(headerBox).not.toBeNull();
      if (bannerBox && headerBox) {
        expect(headerBox.y).toBeGreaterThanOrEqual(bannerBox.y + bannerBox.height - 2);
      }

      // 2. Touch targets >= 44px for OD (R) / OS (L)
      const odBtn = page.getByRole('button', { name: /OD \(R\)/i });
      const odBox = await odBtn.boundingBox();
      expect(odBox).not.toBeNull();
      if (odBox) {
        expect(odBox.height).toBeGreaterThanOrEqual(44);
      }

      // 3. Manifest has separate any and maskable icons
      const manifestRes = await page.request.get('/manifest.webmanifest');
      expect(manifestRes.ok()).toBeTruthy();
      const manifest = await manifestRes.json();
      const purposes = (manifest.icons as Array<{ purpose: string }>).map((i) => i.purpose);
      expect(purposes).toContain('any');
      expect(purposes).toContain('maskable');

      // 4. Model loads to Ready
      await expect(page.locator('text=Model Ready')).toBeVisible({ timeout: 30_000 });
    });
  });
}

test('offline cold-start reload and service worker caching', async ({ page, context }) => {
  await page.goto('/');
  await expect(page.locator('text=Model Ready')).toBeVisible({ timeout: 30_000 });

  // Wait for service worker to be active
  await page.evaluate(async () => {
    if ('serviceWorker' in navigator) {
      await navigator.serviceWorker.ready;
    }
  });

  // Go offline and reload
  await context.setOffline(true);
  await page.reload({ waitUntil: 'domcontentloaded' });
  await expect(page.locator('h1', { hasText: 'DRScreen' })).toBeVisible();
  await expect(page.locator('text=Model Ready')).toBeVisible({ timeout: 30_000 });
  await context.setOffline(false);
});
