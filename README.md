<!-- Purpose: Overview of the Dynamic Video Anonymizer project, its architecture, and how to run the backend and frontend locally. -->
# Dynamic Video Anonymizer

Real-time, selective privacy layer for webcam or recorded video.
Detects faces, documents and license plates, then redacts them with
pixelation, background inpainting or edge-only outlines. Detection runs every N frames;
Lucas-Kanade optical flow tracks regions in between to avoid flicker and save CPU.

```
video-anonymizer/
├── backend/                  Python · FastAPI · OpenCV · NumPy
│   ├── app/
│   │   ├── main.py           REST + WebSocket endpoints
│   │   ├── config.py         Pydantic settings model (shader, toggles, intervals)
│   │   ├── detectors.py      Multi-threshold contour quads, Haar faces & plates
│   │   ├── tracker.py        Lucas-Kanade tracker + IoU matching + smoothing
│   │   ├── shaders.py        Pixelate / inpaint / outline / solid
│   │   └── pipeline.py       Detect -> track -> redact orchestration
│   ├── tests/test_shaders.py
│   └── requirements.txt
└── frontend/                 React 18 · JavaScript · Vite
    └── src/
        ├── App.jsx
        ├── api/client.js
        ├── hooks/useAnonymizerStream.js
        └── components/{VideoStage,ControlPanel,UploadPanel}.jsx
```

## Run

Backend (Python 3.10+):
```
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

Frontend (Node 18+), in a second terminal:
```
cd frontend
npm install
npm run dev
```
Open http://localhost:5173, allow camera access, press **Start webcam**.
Vite proxies `/api` and `/ws` to port 8000.
Click a detected region in the live output or use its **Keep unredacted** button to
leave that individual object visible for the rest of the live session, including
temporary detection gaps; click again to resume redaction.
While the webcam is running, choose **Record redacted video**, allow microphone access,
then **Stop recording** to finish. Download the resulting WebM recording with audio;
only the redacted preview is saved, without region outlines or labels.

## How it works
1. Browser captures webcam frames, sends JPEGs over `/ws/stream`; waits for each reply before sending the next (natural backpressure).
2. Backend keeps one `Anonymizer` per connection: detect every `detect_interval` frames, track in between, redact, return JPEG plus JSON stats.
3. Settings changes are sent live as JSON messages on the same socket.
4. `POST /api/process-video` redacts an uploaded file and returns an MP4 (mp4v codec).
5. For uploaded videos, scrub to an object and drag a box over it to add a manual redaction. Manual boxes are tracked forward from their selected timestamp to the end of the clip.

## Notes
- Plate detection uses OpenCV's bundled Haar plate cascade (trained on Russian plates); swap in a better model in `detectors.py` for production.
- Document detection is geometric (multi-threshold edges + quadrilaterals), not an object-recognition model. It handles more contrast and tilted-page cases than a single Canny pass, but clutter or weak edges can still cause misses or false positives. Tune **Minimum document size** in the Tracking settings.
- Face and plate detection use OpenCV Haar cascades; these can miss small, angled or poorly lit subjects. Plate detection is especially limited by the bundled cascade.
- Tracked regions are shifted by the median motion of features inside them (translation only).
