/**
 * stream.js — manages the WebSocket connection to the backend.
 *
 * Sends JPEG blobs from CameraCapture.
 * Receives:
 *   - binary ArrayBuffer → annotated JPEG frame
 *   - text JSON          → HUD data / session events
 *
 * Emits custom DOM events so hud.js and other modules can react.
 */

import { MAX_WS_BUFFER } from './camera.js';

const WS_RECONNECT_DELAY = 2000; // ms

class StreamClient extends EventTarget {
  constructor(wsUrl) {
    super();
    this.wsUrl = wsUrl;
    this._ws = null;
    this._sessionId = null;
    this._connected = false;
    this._reconnecting = false;
    this._frameDisplay = null;   // <img> element to update with annotated frames
    this._prevObjectUrl = null;
  }

  /** Set the <img> element that receives annotated frames */
  setDisplay(imgEl) {
    this._frameDisplay = imgEl;
  }

  connect() {
    if (this._ws && this._ws.readyState === WebSocket.OPEN) return;

    this._ws = new WebSocket(this.wsUrl);
    this._ws.binaryType = 'arraybuffer';

    this._ws.onopen = () => {
      this._connected = true;
      this._reconnecting = false;
      this.dispatchEvent(new CustomEvent('connected'));
      console.log('[Stream] WebSocket connected');
    };

    this._ws.onclose = () => {
      this._connected = false;
      this.dispatchEvent(new CustomEvent('disconnected'));
      if (!this._reconnecting) {
        this._reconnecting = true;
        setTimeout(() => this.connect(), WS_RECONNECT_DELAY);
      }
    };

    this._ws.onerror = (e) => {
      console.error('[Stream] WS error', e);
    };

    this._ws.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) {
        // Annotated JPEG frame
        this._displayFrame(event.data);
      } else if (typeof event.data === 'string') {
        try {
          const msg = JSON.parse(event.data);
          if (msg.type === 'session_start') {
            this._sessionId = msg.session_id;
            this.dispatchEvent(new CustomEvent('session_start', { detail: msg }));
          } else if (msg.type === 'hud') {
            this.dispatchEvent(new CustomEvent('hud', { detail: msg }));
          }
        } catch (e) {
          console.warn('[Stream] Bad JSON message', e);
        }
      }
    };
  }

  _displayFrame(buffer) {
    if (!this._frameDisplay) return;
    const blob = new Blob([buffer], { type: 'image/jpeg' });
    const url = URL.createObjectURL(blob);
    this._frameDisplay.src = url;
    if (this._prevObjectUrl) URL.revokeObjectURL(this._prevObjectUrl);
    this._prevObjectUrl = url;
  }

  /**
   * Send a JPEG Blob to the server.
   * Skips if WS buffer is over threshold to avoid latency build-up.
   */
  sendFrame(blob) {
    if (!this._ws || this._ws.readyState !== WebSocket.OPEN) return;
    if (this._ws.bufferedAmount > MAX_WS_BUFFER) return; // backpressure
    this._ws.send(blob);
  }

  disconnect() {
    this._reconnecting = true; // prevent auto-reconnect
    if (this._ws) this._ws.close();
  }

  get connected() { return this._connected; }
  get sessionId()  { return this._sessionId; }
}

export { StreamClient };
