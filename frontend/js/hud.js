/**
 * hud.js — wires up the live HUD panels and integrates camera + stream.
 *
 * Entry point for index.html.
 * Handles: start/stop session, HUD updates, shot flash, connection banner.
 */

import { CameraCapture } from './camera.js';
import { StreamClient } from './stream.js';

// ── DOM refs ─────────────────────────────────────────────────────────────────
const startBtn      = document.getElementById('startBtn');
const stopBtn       = document.getElementById('stopBtn');
const calibBtn      = document.getElementById('calibBtn');
const frameDisplay  = document.getElementById('frameDisplay');
const placeholder   = document.getElementById('videoPlaceholder');
const shotFlash     = document.getElementById('shotFlash');
const connBanner    = document.getElementById('connBanner');
const connDot       = document.getElementById('connDot');
const connText      = document.getElementById('connText');

// HUD value elements
const hudSpeed      = document.getElementById('hudSpeed');
const hudShot       = document.getElementById('hudShot');
const hudShotEmoji  = document.getElementById('hudShotEmoji');
const hudDistance   = document.getElementById('hudDistance');
const hudRally      = document.getElementById('hudRally');
const hudPose       = document.getElementById('hudPose');
const hudShuttle    = document.getElementById('hudShuttle');

// ── Config ────────────────────────────────────────────────────────────────────
const WS_URL = (() => {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  return `${proto}://${location.host}/ws/stream`;
})();

// ── State ─────────────────────────────────────────────────────────────────────
let camera = null;
let stream = null;
let isRunning = false;
let shotFlashTimer = null;
let rallyInterval = null;
let rallySeconds = 0;

// ── Stream client setup ────────────────────────────────────────────────────────
stream = new StreamClient(WS_URL);
stream.setDisplay(frameDisplay);

stream.addEventListener('connected', () => {
  setConnBanner('connected', '● Connected');
  connDot.className = 'status-dot connected';
});
stream.addEventListener('disconnected', () => {
  setConnBanner('disconnected', '○ Reconnecting…');
  connDot.className = 'status-dot';
});
stream.addEventListener('session_start', (e) => {
  console.log('[HUD] Session started:', e.detail.session_id);
});

stream.addEventListener('hud', (e) => {
  const d = e.detail;
  updateHUD(d);
});

stream.connect();

// ── Controls ──────────────────────────────────────────────────────────────────
startBtn.addEventListener('click', startSession);
stopBtn.addEventListener('click', stopSession);

async function startSession() {
  if (isRunning) return;

  camera = new CameraCapture({
    onFrame: (blob) => stream.sendFrame(blob),
    onError: (err)  => {
      console.error('[Camera] Error:', err);
      setConnBanner('error', '⚠ Camera error: ' + err.message);
    },
  });

  const ok = await camera.start();
  if (!ok) return;

  isRunning = true;
  placeholder.classList.add('hidden');
  frameDisplay.classList.remove('hidden');
  startBtn.disabled = true;
  stopBtn.disabled  = false;

  // Rally timer
  rallySeconds = 0;
  rallyInterval = setInterval(() => {
    rallySeconds++;
    const m = String(Math.floor(rallySeconds / 60)).padStart(2, '0');
    const s = String(rallySeconds % 60).padStart(2, '0');
    if (hudRally) hudRally.textContent = `${m}:${s}`;
  }, 1000);
}

function stopSession() {
  if (!isRunning) return;
  camera && camera.stop();
  clearInterval(rallyInterval);
  isRunning = false;
  startBtn.disabled = false;
  stopBtn.disabled  = true;
  frameDisplay.classList.add('hidden');
  placeholder.classList.remove('hidden');
}

// ── HUD update ────────────────────────────────────────────────────────────────
let lastShot = null;

function updateHUD(d) {
  if (hudSpeed)    hudSpeed.textContent   = d.speed ? `${d.speed}` : '—';
  if (hudDistance) hudDistance.textContent = d.distance != null ? `${d.distance}m` : '—';

  if (d.shot && d.shot !== '—' && d.shot !== lastShot) {
    lastShot = d.shot;
    if (hudShot)      hudShot.textContent      = d.shot;
    if (hudShotEmoji) hudShotEmoji.textContent  = d.shot_emoji || '';
    showShotFlash(d.shot_emoji + ' ' + d.shot);
  }

  if (hudPose)    hudPose.textContent    = d.pose_detected    ? '✓' : '—';
  if (hudShuttle) hudShuttle.textContent = d.shuttle_detected ? '✓' : '—';

  // Impact flash on speed card
  if (d.is_impact && hudSpeed) {
    hudSpeed.closest('.hud-panel')?.classList.add('impact-flash');
    setTimeout(() => {
      hudSpeed.closest('.hud-panel')?.classList.remove('impact-flash');
    }, 500);
  }
}

function showShotFlash(text) {
  if (!shotFlash) return;
  shotFlash.textContent = text;
  shotFlash.classList.add('visible');
  clearTimeout(shotFlashTimer);
  shotFlashTimer = setTimeout(() => {
    shotFlash.classList.remove('visible');
  }, 2000);
}

// ── Connection banner ─────────────────────────────────────────────────────────
let bannerTimer = null;
function setConnBanner(state, text) {
  if (!connBanner) return;
  connBanner.classList.remove('hidden');
  if (connText) connText.textContent = text;
  clearTimeout(bannerTimer);
  if (state === 'connected') {
    bannerTimer = setTimeout(() => connBanner.classList.add('hidden'), 2500);
  }
}

// Hide spinner once page is ready
document.addEventListener('DOMContentLoaded', () => {
  const spinner = document.getElementById('initSpinner');
  if (spinner) spinner.remove();
});
