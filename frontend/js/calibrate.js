/**
 * calibrate.js — court calibration click/tap UI.
 *
 * Flow:
 *  1. Fetch a snapshot frame from the backend (GET /api/calibration/snapshot)
 *     or use a photo from the device camera roll.
 *  2. User taps 4 court corners (TL → TR → BR → BL) then 2 net posts.
 *  3. Points are sent to POST /api/calibration.
 *  4. Success → redirect to index.html.
 */

const canvas       = document.getElementById('calibCanvas');
const ctx          = canvas.getContext('2d');
const stepEls      = document.querySelectorAll('.calib-step');
const undoBtn      = document.getElementById('undoBtn');
const saveBtn      = document.getElementById('saveBtn');
const statusEl     = document.getElementById('calibStatus');
const uploadBtn    = document.getElementById('uploadImageBtn');
const fileInput    = document.getElementById('fileInput');

const STEPS = [
  { label: 'Top-Left corner',  color: '#00e5a0' },
  { label: 'Top-Right corner', color: '#00e5a0' },
  { label: 'Bottom-Right corner', color: '#00e5a0' },
  { label: 'Bottom-Left corner',  color: '#00e5a0' },
  { label: 'Left net post',  color: '#ff6b35' },
  { label: 'Right net post', color: '#ff6b35' },
];

let points = [];   // [{x, y}] in canvas-space
let bgImage = null;

// ── Image loading ─────────────────────────────────────────────────────────────
uploadBtn.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  loadImage(url);
});

function loadImage(src) {
  const img = new Image();
  img.onload = () => {
    bgImage = img;
    canvas.width  = img.naturalWidth;
    canvas.height = img.naturalHeight;
    canvas.style.maxHeight = '60dvh';
    canvas.style.objectFit = 'contain';
    redraw();
    setStatus('Tap the 4 court corners, then the 2 net posts.', 'info');
  };
  img.src = src;
}

// Try to load a snapshot from the backend camera
async function tryLoadSnapshot() {
  try {
    const resp = await fetch('/api/calibration/snapshot');
    if (resp.ok) {
      const blob = await resp.blob();
      loadImage(URL.createObjectURL(blob));
    }
  } catch (_) { /* no snapshot available */ }
}
tryLoadSnapshot();

// ── Canvas interaction ────────────────────────────────────────────────────────
canvas.addEventListener('click',     handleTap);
canvas.addEventListener('touchend',  handleTap, { passive: false });

function handleTap(e) {
  e.preventDefault();
  if (points.length >= STEPS.length || !bgImage) return;

  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width  / rect.width;
  const scaleY = canvas.height / rect.height;

  const clientX = e.touches ? e.changedTouches[0].clientX : e.clientX;
  const clientY = e.touches ? e.changedTouches[0].clientY : e.clientY;

  const x = (clientX - rect.left) * scaleX;
  const y = (clientY - rect.top)  * scaleY;

  points.push({ x, y });
  redraw();
  updateSteps();

  if (points.length === STEPS.length) {
    setStatus('All points set. Tap Save to calibrate.', 'success');
    saveBtn.disabled = false;
  } else {
    setStatus(`Tap ${STEPS[points.length].label}`, 'info');
  }
}

undoBtn.addEventListener('click', () => {
  points.pop();
  redraw();
  updateSteps();
  saveBtn.disabled = true;
  setStatus(points.length < STEPS.length
    ? `Tap ${STEPS[points.length].label}` : '', 'info');
});

// ── Draw ──────────────────────────────────────────────────────────────────────
function redraw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (bgImage) ctx.drawImage(bgImage, 0, 0);

  // Draw lines connecting corners
  if (points.length >= 2) {
    ctx.strokeStyle = 'rgba(0,229,160,0.5)';
    ctx.lineWidth = 2;
    ctx.setLineDash([8, 4]);
    ctx.beginPath();
    // Connect corners as quad
    const cornerPts = points.slice(0, Math.min(4, points.length));
    if (cornerPts.length > 1) {
      ctx.moveTo(cornerPts[0].x, cornerPts[0].y);
      cornerPts.slice(1).forEach(p => ctx.lineTo(p.x, p.y));
      if (cornerPts.length === 4) ctx.closePath();
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Net line between posts
  if (points.length === 6) {
    ctx.strokeStyle = 'rgba(255,107,53,0.7)';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(points[4].x, points[4].y);
    ctx.lineTo(points[5].x, points[5].y);
    ctx.stroke();
  }

  // Draw each point
  points.forEach((pt, i) => {
    const step = STEPS[i];
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 10, 0, Math.PI * 2);
    ctx.fillStyle = step.color;
    ctx.fill();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 2;
    ctx.stroke();

    // Label
    ctx.fillStyle = '#fff';
    ctx.font = 'bold 14px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(String(i + 1), pt.x, pt.y + 5);
  });
}

function updateSteps() {
  stepEls.forEach((el, i) => {
    el.classList.remove('active', 'done');
    if (i < points.length)      el.classList.add('done');
    else if (i === points.length) el.classList.add('active');
  });
}

// ── Save ──────────────────────────────────────────────────────────────────────
saveBtn.addEventListener('click', async () => {
  if (points.length < 6) return;
  saveBtn.disabled = true;
  saveBtn.textContent = 'Saving…';

  const corner_pts = points.slice(0, 4).map(p => [p.x, p.y]);
  const net_pts    = points.slice(4, 6).map(p => [p.x, p.y]);

  try {
    const resp = await fetch('/api/calibration', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ corner_pts, net_pts }),
    });
    const data = await resp.json();
    if (resp.ok) {
      setStatus(`✓ Calibrated! ${data.pixels_per_metre?.toFixed(1)} px/m`, 'success');
      setTimeout(() => window.location.href = '/', 1500);
    } else {
      setStatus('Error: ' + (data.detail || 'unknown'), 'error');
      saveBtn.disabled = false;
      saveBtn.textContent = 'Save Calibration';
    }
  } catch (err) {
    setStatus('Network error: ' + err.message, 'error');
    saveBtn.disabled = false;
    saveBtn.textContent = 'Save Calibration';
  }
});

function setStatus(msg, type) {
  if (!statusEl) return;
  statusEl.textContent = msg;
  statusEl.className = 'calib-status ' + type;
}

// Init
updateSteps();
setStatus('Upload a court photo or wait for camera snapshot.', 'info');
saveBtn.disabled = true;
