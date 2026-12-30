/// <reference lib="webworker" />
import { clientsClaim } from 'workbox-core';
import {
  addPlugins,
  cleanupOutdatedCaches,
  createHandlerBoundToURL,
  precacheAndRoute,
} from 'workbox-precaching';
import { NavigationRoute, registerRoute } from 'workbox-routing';
import { CacheFirst, NetworkOnly } from 'workbox-strategies';

declare const self: ServiceWorkerGlobalScope & {
  __WB_MANIFEST: Array<{ url: string; revision: string | null }>;
};

// Let an existing session finish. Closed clients update naturally on next launch.
self.addEventListener('message', (event) => {
  if (event.data?.type === 'SKIP_WAITING') event.waitUntil(self.skipWaiting());
});
clientsClaim();

cleanupOutdatedCaches();
const manifest = self.__WB_MANIFEST;
const entry = manifest.map((item) => typeof item === 'string' ? item : item.url)
  .find((url) => /assets\/index-[^/]+\.js$/.test(url));
// A tunnel warning or a mixed deployment can return HTTP 200 for the wrong file.
// Reject the install before it can replace the last working offline shell.
addPlugins([{
  async cacheWillUpdate({ request, response }) {
    if (!response.ok) return null;
    const path = new URL(request.url).pathname;
    if (path === '/index.html') {
      if (entry && !(await response.clone().text()).includes(entry)) return null;
    } else if (response.headers.get('content-type')?.includes('text/html')) {
      return null;
    }
    return response;
  },
}]);
precacheAndRoute(manifest);

// Cache self-hosted ONNX models & WASM runtime aggressively for offline operation.
registerRoute(
  ({ url }) => url.pathname.startsWith('/models/') || url.pathname.startsWith('/ort/'),
  new CacheFirst({
    cacheName: 'drscreen-edge-ai-v1',
  }),
);

// Never cache backend API sync, report, push, or health endpoints.
registerRoute(
  ({ url }) => url.pathname.startsWith('/api/') || url.pathname === '/health',
  new NetworkOnly(),
  'GET',
);
registerRoute(
  ({ url }) => url.pathname.startsWith('/api/'),
  new NetworkOnly(),
  'POST',
);

// SPA navigation fallback when offline (ignore API, health, models, and ORT runtime paths).
const navHandler = createHandlerBoundToURL('/index.html');
registerRoute(
  new NavigationRoute(navHandler, {
    denylist: [/^\/api\//, /^\/health$/, /^\/models\//, /^\/ort\//],
  }),
);

interface PushPayload {
  title?: string;
  body?: string;
  tag?: string;
  url?: string;
}

self.addEventListener('push', (event: PushEvent) => {
  let payload: PushPayload = {};
  if (event.data) {
    try {
      payload = event.data.json() as PushPayload;
    } catch {
      payload = {};
    }
  }

  const title = payload?.title ?? 'DRScreen';
  const body = payload?.body ?? 'Open DRScreen to view the notification.';

  event.waitUntil(
    self.registration.showNotification(title, {
      body,
      icon: '/icons/icon-192.png',
      badge: '/icons/icon-192.png',
      tag: payload?.tag,
    }),
  );
});

self.addEventListener('notificationclick', (event: NotificationEvent) => {
  event.notification.close();

  event.waitUntil(
    self.clients.matchAll({ type: 'window', includeUncontrolled: true }).then((clients) => {
      for (const client of clients) {
        if ('focus' in client && new URL(client.url).origin === self.location.origin) {
          return client.focus();
        }
      }
      return self.clients.openWindow('/');
    }),
  );
});
