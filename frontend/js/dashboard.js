/**
 * dashboard.js — post-match review page.
 *
 * Loads session stats from /api/sessions/{id}/stats and renders:
 *   - Shot breakdown bar chart (Chart.js)
 *   - Speed distribution histogram
 *   - Court heatmap (fetched as PNG from backend)
 *   - Annotated video player
 */

// Session selector
const sessionSelect = document.getElementById('sessionSelect');
const loadBtn       = document.getElementById('loadSessionBtn');
const renderBtn     = document.getElementById('renderBtn');
const dashSection   = document.getElementById('dashSection');
const videoPlayer   = document.getElementById('annotatedVideo');
const renderStatus  = document.getElementById('renderStatus');

// Metric tiles
const mSpeed    = document.getElementById('mSpeed');
const mDistance = document.getElementById('mDistance');
const mFrames   = document.getElementById('mFrames');

// Chart canvases
const shotChartEl  = document.getElementById('shotChart');
const speedChartEl = document.getElementById('speedChart');
const heatmapImg   = document.getElementById('heatmapImg');

let shotChart  = null;
let speedChart = null;
let currentSession = null;

// ── Load session list ─────────────────────────────────────────────────────────
async function loadSessions() {
  try {
    const resp = await fetch('/api/sessions/');
    const sessions = await resp.json();
    sessionSelect.innerHTML = sessions.length
      ? sessions.map(s => {
          const d = new Date(s.started_at);
          const label = d.toLocaleDateString() + ' ' + d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
          return `<option value="${s.id}">${label} — ${s.mode}</option>`;
        }).join('')
      : '<option disabled>No sessions found</option>';
    loadBtn.disabled = sessions.length === 0;
  } catch (err) {
    console.error('[Dashboard] Failed to load sessions', err);
  }
}

// ── Load session stats ────────────────────────────────────────────────────────
loadBtn.addEventListener('click', async () => {
  const id = sessionSelect.value;
  if (!id) return;
  await loadStats(id);
});

async function loadStats(sessionId) {
  currentSession = sessionId;
  dashSection.classList.remove('hidden');

  try {
    const resp = await fetch(`/api/sessions/${sessionId}/stats`);
    const { session, stats } = await resp.json();

    // Metric tiles
    mSpeed.textContent    = stats.max_speed    ? `${Math.round(stats.max_speed)} km/h` : '—';
    mDistance.textContent = stats.distance_m   ? `${stats.distance_m} m`               : '—';
    mFrames.textContent   = stats.frame_count  ? `${stats.frame_count} frames`         : '—';

    // Shot chart
    renderShotChart(stats.shot_counts || {});

    // Speed histogram
    renderSpeedHistogram(stats.speeds || []);

    // Heatmap
    heatmapImg.src = `/api/sessions/${sessionId}/heatmap?t=${Date.now()}`;
    heatmapImg.onerror = () => { heatmapImg.style.display = 'none'; };

    // Video
    const videoUrl = `/api/sessions/${sessionId}/video`;
    const vResp = await fetch(videoUrl, { method: 'HEAD' });
    if (vResp.ok) {
      videoPlayer.src = videoUrl;
      videoPlayer.parentElement.classList.remove('hidden');
    }

  } catch (err) {
    console.error('[Dashboard] Stats load failed', err);
  }
}

// ── Shot breakdown chart ──────────────────────────────────────────────────────
function renderShotChart(shotCounts) {
  const labels = Object.keys(shotCounts);
  const data   = Object.values(shotCounts);
  const colors = labels.map(l => SHOT_COLORS[l] || '#6b7f8e');

  if (shotChart) shotChart.destroy();
  shotChart = new Chart(shotChartEl, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'Shots',
        data,
        backgroundColor: colors.map(c => c + '99'),
        borderColor: colors,
        borderWidth: 2,
        borderRadius: 6,
      }],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: '#6b7f8e' }, grid: { color: '#ffffff08' } },
        y: { ticks: { color: '#6b7f8e', precision: 0 }, grid: { color: '#ffffff08' } },
      },
    },
  });
}

const SHOT_COLORS = {
  SMASH: '#ff3366', CLEAR: '#00e5a0', DROP: '#ff6b35',
  NET:   '#4db8ff', DRIVE: '#ffd93d', SERVE: '#a29bfe', UNKNOWN: '#6b7f8e',
};

// ── Speed histogram ───────────────────────────────────────────────────────────
function renderSpeedHistogram(speeds) {
  if (!speeds.length) return;

  // Bucket into 10 km/h bins
  const maxSpeed = Math.max(...speeds);
  const binCount = Math.max(8, Math.ceil(maxSpeed / 10));
  const binSize  = maxSpeed / binCount;
  const bins     = new Array(binCount).fill(0);
  speeds.forEach(s => {
    const i = Math.min(Math.floor(s / binSize), binCount - 1);
    bins[i]++;
  });
  const labels = bins.map((_, i) => `${Math.round(i * binSize)}–${Math.round((i + 1) * binSize)}`);

  if (speedChart) speedChart.destroy();
  speedChart = new Chart(speedChartEl, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'Frames',
        data: bins,
        backgroundColor: 'rgba(0,229,160,0.35)',
        borderColor: '#00e5a0',
        borderWidth: 2,
        borderRadius: 4,
      }],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: '#6b7f8e', maxRotation: 45 }, grid: { color: '#ffffff08' } },
        y: { ticks: { color: '#6b7f8e', precision: 0 }, grid: { color: '#ffffff08' } },
      },
    },
  });
}

// ── Render MP4 ────────────────────────────────────────────────────────────────
renderBtn.addEventListener('click', async () => {
  if (!currentSession) return;
  renderBtn.disabled = true;
  renderStatus.textContent = 'Rendering… this may take a minute.';
  renderStatus.className = 'badge badge-orange';

  try {
    const resp = await fetch(`/api/sessions/${currentSession}/render`, { method: 'POST' });
    const data = await resp.json();
    renderStatus.textContent = data.status === 'rendering'
      ? '⏳ Rendering in background…' : 'Done!';
    if (data.status === 'rendering') {
      // Poll every 5 seconds
      const poll = setInterval(async () => {
        const check = await fetch(`/api/sessions/${currentSession}/video`, { method: 'HEAD' });
        if (check.ok) {
          clearInterval(poll);
          renderStatus.textContent = '✓ Video ready!';
          renderStatus.className = 'badge badge-accent';
          videoPlayer.src = `/api/sessions/${currentSession}/video?t=${Date.now()}`;
          renderBtn.disabled = false;
        }
      }, 5000);
    }
  } catch (err) {
    renderStatus.textContent = 'Error: ' + err.message;
    renderBtn.disabled = false;
  }
});

// ── Init ─────────────────────────────────────────────────────────────────────
loadSessions();

// Auto-load if session_id is in URL params
const urlParams = new URLSearchParams(location.search);
const preselect = urlParams.get('session');
if (preselect) {
  sessionSelect.value = preselect;
  loadStats(preselect);
}
