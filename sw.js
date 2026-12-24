// Naqxikin — service worker: guarda la página y sus librerías para usarla sin internet.
// Los motores de transcripción (Whisper) los guarda la propia librería en "transformers-cache".

const VERSION = 'naqxikin-v1';
const PAGINA = [
  './',
  'index.html',
  'assets/css/app.css',
  'assets/js/app.js',
  'assets/js/offline.js',
  'assets/img/logo.svg',
  'assets/img/icon-192.png',
  'assets/img/icon-512.png',
  'manifest.webmanifest'
];
const LIBRERIAS = [
  'https://cdnjs.cloudflare.com/ajax/libs/jszip/3.10.1/jszip.min.js',
  'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3'
];
const CDNS = ['cdn.jsdelivr.net', 'cdnjs.cloudflare.com', 'fonts.googleapis.com', 'fonts.gstatic.com'];

self.addEventListener('install', function (e) {
  e.waitUntil((async function () {
    const cache = await caches.open(VERSION);
    await cache.addAll(PAGINA);
    // Las librerías externas se intentan una por una: si alguna falla, la página igual se instala.
    await Promise.all(LIBRERIAS.map(function (url) {
      return fetch(url, { mode: 'cors' }).then(function (r) { if (r.ok) return cache.put(url, r); }).catch(function () {});
    }));
    await self.skipWaiting();
  })());
});

self.addEventListener('activate', function (e) {
  e.waitUntil((async function () {
    const nombres = await caches.keys();
    await Promise.all(nombres.filter(function (n) { return n.startsWith('naqxikin-') && n !== VERSION; })
      .map(function (n) { return caches.delete(n); }));
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', function (e) {
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);

  // La página: primero internet (para tener la última versión); sin conexión, la guardada.
  if (req.mode === 'navigate') {
    e.respondWith((async function () {
      try {
        const r = await fetch(req);
        const cache = await caches.open(VERSION);
        cache.put('./', r.clone());
        return r;
      } catch (err) {
        return (await caches.match('./')) || (await caches.match('index.html')) || Response.error();
      }
    })());
    return;
  }

  // Archivos propios: se sirven al instante desde la caché y se actualizan por detrás.
  if (url.origin === self.location.origin) {
    e.respondWith((async function () {
      const cache = await caches.open(VERSION);
      const guardado = await cache.match(req, { ignoreSearch: true });
      const red = fetch(req).then(function (r) { if (r.ok) cache.put(req, r.clone()); return r; }).catch(function () { return null; });
      return guardado || (await red) || Response.error();
    })());
    return;
  }

  // Librerías, motor de cálculo (wasm) y tipografías: una vez descargadas, se usan desde la caché.
  if (CDNS.includes(url.hostname)) {
    e.respondWith((async function () {
      const cache = await caches.open(VERSION);
      const guardado = await cache.match(req);
      if (guardado) return guardado;
      try {
        const r = await fetch(req);
        if (r.ok || r.type === 'opaque') cache.put(req, r.clone());
        return r;
      } catch (err) {
        return Response.error();
      }
    })());
  }
});
