import { useSyncExternalStore } from 'react';

type Status = 'idle' | 'available' | 'applying';
let status: Status = 'idle';
let registration: ServiceWorkerRegistration | undefined;
let controllerChanged = false;
const listeners = new Set<() => void>();

function publish(next: Status) {
  status = next;
  listeners.forEach((listener) => listener());
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
}

export function useUpdateStatus() {
  return useSyncExternalStore(subscribe, () => status);
}

function inspect() {
  if (status === 'applying') return;
  const ready = registration?.active && registration.waiting?.state === 'installed';
  publish(controllerChanged || ready ? 'available' : 'idle');
}

function watchInstall() {
  const worker = registration?.installing;
  worker?.addEventListener('statechange', inspect);
  inspect();
}

export function startUpdates() {
  const sw = navigator.serviceWorker;
  let controlled = !!sw.controller;
  let checking = false;

  sw.addEventListener('controllerchange', () => {
    if (status === 'applying') {
      location.reload();
      return;
    }
    // Another window may have applied an update. Never interrupt this window.
    if (controlled) controllerChanged = true;
    controlled = !!sw.controller;
    inspect();
  });

  async function check() {
    if (checking || document.hidden) return;
    checking = true;
    try {
      if (!registration) {
        registration = await sw.register(import.meta.env.DEV ? '/dev-sw.js?dev-sw' : '/sw.js', {
          type: import.meta.env.DEV ? 'module' : 'classic',
          updateViaCache: 'none',
        });
        registration.addEventListener('updatefound', watchInstall);
        watchInstall();
      }
      inspect();
      if (navigator.onLine && !registration.installing && !registration.waiting) {
        await registration.update();
      }
    } catch {
      // Offline launches keep the current worker. Retry on resume or reconnect.
    } finally {
      checking = false;
    }
  }

  window.addEventListener('online', check);
  window.addEventListener('pageshow', check);
  document.addEventListener('visibilitychange', check);
  window.setInterval(check, 60 * 60 * 1000);
  void check();
}

export function applyUpdate() {
  if (status !== 'available') return;
  const worker = registration?.waiting;
  if (!worker) {
    if (controllerChanged) location.reload();
    else inspect();
    return;
  }
  publish('applying');
  window.setTimeout(() => {
    if (status === 'applying') {
      publish('idle');
      inspect();
    }
  }, 15000);
  worker.postMessage({ type: 'SKIP_WAITING' });
}
