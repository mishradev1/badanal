/**
 * camera.js — captures phone camera frames and sends them via WebSocket.
 *
 * Uses the rear camera (environment), captures at 720p,
 * draws each frame to an off-screen canvas, encodes as JPEG,
 * and sends over WebSocket. Adapts frame rate based on WS backpressure.
 */

const TARGET_FPS = 20;
const FRAME_INTERVAL_MS = 1000 / TARGET_FPS;
const MAX_WS_BUFFER = 256 * 1024; // 256 KB — skip frames above this
const JPEG_QUALITY = 0.80;

class CameraCapture {
  constructor({ onFrame, onError } = {}) {
    this.onFrame = onFrame || (() => {});
    this.onError = onError || console.error;
    this._stream = null;
    this._video = null;
    this._canvas = null;
    this._ctx = null;
    this._rafId = null;
    this._lastSend = 0;
    this._running = false;
  }

  async start() {
    try {
      // mediaDevices is only available on secure origins (HTTPS or localhost).
      // If the page is served over plain HTTP from a remote host, the browser
      // will leave navigator.mediaDevices undefined entirely.
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        const isSecure = location.protocol === 'https:' || location.hostname === 'localhost' || location.hostname === '127.0.0.1';
        const msg = isSecure
          ? 'Your browser does not support camera access (mediaDevices API unavailable).'
          : 'Camera access requires a secure connection (HTTPS). ' +
            'Please open this page via HTTPS or use localhost instead of an IP address.';
        throw new DOMException(msg, 'NotSupportedError');
      }

      const constraints = {
        video: {
          facingMode: { ideal: 'environment' }, // rear camera
          width:  { ideal: 1280 },
          height: { ideal: 720  },
          frameRate: { ideal: TARGET_FPS },
        },
        audio: false,
      };

      this._stream = await navigator.mediaDevices.getUserMedia(constraints);

      // Hidden video element to receive the stream
      this._video = document.createElement('video');
      this._video.srcObject = this._stream;
      this._video.playsInline = true;
      this._video.muted = true;
      await this._video.play();

      // Capture canvas
      const track = this._stream.getVideoTracks()[0];
      const settings = track.getSettings();
      this._canvas = document.createElement('canvas');
      this._canvas.width  = settings.width  || 1280;
      this._canvas.height = settings.height || 720;
      this._ctx = this._canvas.getContext('2d');

      this._running = true;
      this._loop();
      return true;
    } catch (err) {
      this.onError(err);
      return false;
    }
  }

  _loop() {
    if (!this._running) return;

    const now = performance.now();
    if (now - this._lastSend >= FRAME_INTERVAL_MS) {
      this._captureFrame();
      this._lastSend = now;
    }
    this._rafId = requestAnimationFrame(() => this._loop());
  }

  _captureFrame() {
    if (!this._video || this._video.readyState < 2) return;
    this._ctx.drawImage(this._video, 0, 0);
    this._canvas.toBlob(
      (blob) => { if (blob) this.onFrame(blob); },
      'image/jpeg',
      JPEG_QUALITY
    );
  }

  /** Mirror the camera feed to a visible <video> or <img> element for local preview */
  attachPreview(el) {
    if (el.tagName === 'VIDEO') {
      el.srcObject = this._stream;
      el.playsInline = true;
      el.muted = true;
      el.play().catch(() => {});
    }
  }

  stop() {
    this._running = false;
    if (this._rafId) cancelAnimationFrame(this._rafId);
    if (this._stream) this._stream.getTracks().forEach(t => t.stop());
    if (this._video)  this._video.srcObject = null;
  }
}

export { CameraCapture, MAX_WS_BUFFER, TARGET_FPS };
