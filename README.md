# BadAnal — Badminton Analytics

Real-time badminton performance analyser accessible from your phone via a web browser.

## What it does
- 🦴 **Skeleton overlay** — MediaPipe 33-keypoint pose, drawn on every frame
- 🚀 **Shuttle speed** — pixel displacement → km/h with EMA smoothing
- 🎯 **Shot classification** — SMASH / CLEAR / DROP / NET / DRIVE / SERVE (rule engine + optional ML)
- 🗺 **Court heatmap** — 6×13 grid of dwell time after calibration
- 🏃 **Distance covered** — cumulative court position per rally
- 📊 **Post-match review** — shot chart, speed histogram, heatmap, annotated MP4

---

## Quick Start (local development)

### 1. Install dependencies
```bash
cd backend
pip install -r requirements.txt
```

### 2. Run the backend
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Open on your phone
Visit `http://<your-local-ip>:8000` on your phone (must be on same WiFi).

---

## Deploying to your VPS

### 1. Clone the repo on your VPS
```bash
git clone <your-repo> badanal && cd badanal
```

### 2. Set up SSL (Let's Encrypt)
```bash
# Point your domain A record to the VPS IP first, then:
docker compose run --rm certbot certonly \
  --webroot --webroot-path=/var/www/certbot \
  --email you@example.com --agree-tos -d yourdomain.com
```
Then update `nginx.conf` — uncomment the Let's Encrypt certificate lines and comment out the self-signed lines.

### 3. Launch
```bash
docker compose up -d
```

Your app will be live at `https://yourdomain.com`.

---

## First-time calibration

1. Take a photo of the court from your recording position (phone on tripod)
2. Go to `https://yourdomain.com/calibrate.html`
3. Upload the photo
4. Tap the 4 court corners (TL → TR → BR → BL) then the 2 net posts
5. Tap **Save Calibration** — this is stored permanently on the server

---

## Project structure

```
badanal/
├── backend/
│   ├── main.py              # FastAPI entry point
│   ├── routers/             # stream, sessions, calibration API
│   ├── tracking/            # pose, shuttle, homography
│   ├── analysis/            # speed, movement, shot classifier
│   └── data/db.py           # SQLite + background frame writer
├── frontend/
│   ├── index.html           # Live mode PWA
│   ├── review.html          # Post-match stats
│   ├── calibrate.html       # Court calibration
│   ├── css/style.css        # Dark mobile-first design
│   └── js/                  # camera, stream, hud, calibrate, dashboard
├── models/
│   └── tracknet_weights/    # Optional: place TrackNetV2 .pt files here
├── Dockerfile
├── docker-compose.yml
└── nginx.conf
```

---

## Optional: TrackNetV2 shuttle tracking

For more accurate shuttle detection, download the pretrained weights:
```bash
# From the official repo: github.com/Chang-Chia-Chi/TrackNet
# Place the .pt file in:
mkdir -p models/tracknet_weights
cp TrackNet_best.pt models/tracknet_weights/
```
The system auto-detects weights on startup. Without them it uses a built-in MOG2 blob detector.

---

## Train the shot classifier
After accumulating several sessions of data:
```bash
# Via API (POST from any HTTP client)
curl -X POST http://localhost:8000/api/sessions/<id>/train
```
Or run locally:
```bash
python -m backend.analysis.shot_classifier
```
