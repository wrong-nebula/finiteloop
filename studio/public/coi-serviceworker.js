/* Minimal Cross-Origin Isolation Service Worker for static hosts (e.g. GitHub Pages)
 * that cannot set COOP/COEP HTTP headers required by Z3-Wasm SharedArrayBuffer. */

self.addEventListener('install', () => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') {
    return;
  }

  event.respondWith(
    fetch(req)
      .then((response) => {
        if (response.status === 0 || response.type === 'opaque') {
          return response;
        }
        const headers = new Headers(response.headers);
        headers.set('Cross-Origin-Opener-Policy', 'same-origin');
        headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
        headers.set('Cross-Origin-Resource-Policy', 'same-origin');
        return new Response(response.body, {
          status: response.status,
          statusText: response.statusText,
          headers,
        });
      })
      .catch((err) => {
        console.error('[coi-sw] fetch failed:', err);
        throw err;
      }),
  );
});
