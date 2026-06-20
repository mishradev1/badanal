// Minimal service worker — enables PWA install prompt.
// No offline caching: the app requires a live WebSocket connection.
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(clients.claim()));
