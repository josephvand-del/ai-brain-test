// AI Brain Tests — service worker.
//
// What it does: on the first visit it caches the app shell AND the trained
// weights (weights.b64 + vocab.json), so after that the app opens from the
// device and does NOT re-download the AI every time. The first download
// happens once, on home wifi; after that it is on the device, and the app
// works offline.
//
// VERSIONED — bump CACHE on every release (v4, v5, ...). The browser
// re-fetches this file on each visit; when it changes, the new worker
// installs, caches the new files under the new name, activates at once
// (skipWaiting + clients.claim), and the old cache is deleted on activate.
// A new version reaches the user without him clearing anything: the open
// page is offered a reload (see registerSW in app.js), and the next open
// serves the new files.
//
// The live-training demo is a fresh tiny copy each visit by design (it
// shows training happening) — it is NOT the shipped model, and it is not
// cached. The shipped model is the trained weights in the cache below.
const CACHE = 'ai-brain-v4-9-5';
const SHELL = [
  './',
  './index.html',
  './styles.css',
  './app.js',
  './ternary.js',
  './physics.js',
  './optimizations.js',
  './testing.js',
  './sampling.js',
  './bigai.js',
  './rnn.js',
  './vocab.json',
  './weights.b64',
  './weights-ternary.json',
  './ternary-train-loss.json',
  './train-loss.json',
  './train-loss-opt-A.json',
  './train-loss-opt-A-2e3.json',
  './train-loss-opt-B.json',
  './tokenizer.json',
  './corpus-stats.json',
  './physics-training-log.json',
  './physics-weights-manifest.json',
  './demo-slice.txt',
  './manifest.json',
  './icon.svg',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE)
      .then((cache) =>
        // One file failing (e.g. a 404 while a release is still going out)
        // must not break the whole install.
        Promise.allSettled(SHELL.map((url) => cache.add(url)))
      )
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) =>
        Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k)))
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  event.respondWith(
    caches.match(event.request).then((cached) => {
      if (cached) return cached;
      return fetch(event.request).then((res) => {
        // Cache successful same-origin GETs, so a later visit works offline.
        if (res && res.ok && new URL(event.request.url).origin === self.location.origin) {
          const copy = res.clone();
          caches.open(CACHE).then((c) => c.put(event.request, copy));
        }
        return res;
      });
    })
  );
});
