# YOLOv8 Real-Time Object Detection & Multi-Object Tracking

**Course:** Computer Vision — Lab Final SP 2026
**Tools:** YOLOv8 · OpenCV · Ultralytics · Flask · Python

---

## Overview

Started as a real-time YOLOv8 object detection pipeline (80 COCO classes,
webcam + video file input) and was extended into a full **multi-object
tracking and analytics system**, adding:

- **Persistent object tracking** (ByteTrack) — the same object keeps the
  same ID across frames, instead of being re-detected from scratch every
  frame
- **Motion trails** — a fading path drawn behind each tracked object
- **Dwell-time tracking** — how long each object has been visible
- **Zone occupancy & entry counting** — a monitored region of the frame
  that reports how many objects are inside it right now, and how many
  distinct objects have ever entered it (loitering/crowd-monitoring style
  analytics)
- **CSV session logging** — every tracked detection, per frame, with
  position, dwell time, and zone membership, exportable for analysis
- **Live web dashboard** (Flask) — browser-based UI with live video
  stream, detection charts, a live tracked-objects table, and drag-and-drop
  video upload, in addition to the original desktop OpenCV window

---

## Project Structure

```
yolo_detection/
├── config.py        # All settings (model, source, colors, thresholds, zone)
├── detector.py       # Loads YOLOv8, runs inference + tracking, returns detections
├── video_source.py   # Abstracts webcam / video file input
├── display.py         # Draws boxes, labels, trails, dwell time, zone, HUD
├── logger.py          # CSV session logger (per-frame tracked detections)
├── main.py            # Desktop entry point — orchestrates the tracking loop
├── app.py              # Flask web dashboard (live stream + stats + upload)
└── requirements.txt
```

---

## Setup

```bash
pip install -r requirements.txt
```

The model (`yolov8n.pt`) downloads automatically on first run (~6 MB).

---

## Run — Desktop version

```bash
python main.py
```

You'll be prompted to choose **Webcam** or **Video File** at startup.

**Controls while running:**

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `S` | Toggle saving annotated video to `output.avi` |
| `L` | Toggle CSV session logging to `track_log.csv` |

---

## Run — Web dashboard version

```bash
python app.py
```

Then open `http://localhost:5000` in a browser. From there you can:
- Choose Webcam or Video File as the source
- **Upload a video directly from your browser** (no need to place it in
  the project folder manually)
- Adjust confidence/IoU thresholds live
- Watch the live annotated stream, detection-class chart, current-frame
  detections table, and the live tracked-objects table (Track ID, class,
  confidence, dwell time)
- See live sidebar stats: Total Frames Processed, Average FPS, Active
  Tracks, Zone Occupancy, Zone Total Entries

---

## Configuration (`config.py`)

| Setting | Default | Description |
|---------|---------|-------------|
| `MODEL_NAME` | `yolov8n.pt` | Model size: n < s < m < l < x |
| `SOURCE` | `0` | `0` = webcam, `"file.mp4"` = video |
| `CONFIDENCE_THRESHOLD` | `0.35` | Min confidence to show a detection |
| `IOU_THRESHOLD` | `0.5` | NMS overlap threshold |
| `SHOW_FPS` | `True` | Overlay FPS counter |
| `SHOW_COUNT` | `True` | Show object count per frame |
| `SHOW_ZONE` | `True` | Draw the monitored zone + occupancy/entry counter |
| `ZONE_RECT` | `(x1, y1, x2, y2)` | Pixel coordinates of the monitored zone — **must fit your actual video/webcam resolution** |
| `ZONE_COLOR` | amber | BGR color of the zone box/label |
| `SAVE_OUTPUT` | `False` | Write annotated video to disk by default |

---

## How It Works

```
Frame → [detector.py: detect() or track()] → detections → [display.py: draw()] → annotated frame
  ↑                                                              ↓
[video_source.py]                                    trails · dwell time · zone check
  ↑                                                              ↓
[config.py] drives all parameters                    [logger.py] → track_log.csv (if enabled)
```

1. `VideoSource` reads frames from webcam or file via `cv2.VideoCapture`.
2. `ObjectDetector.track()` runs YOLOv8 inference **with ByteTrack**
   (`model.track(..., persist=True, tracker="bytetrack.yaml")`), so each
   detected object is assigned a persistent `track_id` that survives
   across frames.
3. A correction/filter chain (in `detector.py`) fixes common
   misclassifications specific to this setup (e.g. phone-vs-remote,
   chair-vs-phone, false person detections from hands/arms) before
   returning final detections.
4. `FrameRenderer.draw()`:
   - draws bounding boxes + `ID:<n> <class> <confidence> | <dwell>s` labels
   - maintains a short motion trail per track ID
   - checks each object's center point against the configured zone
     rectangle, updating live occupancy and total-unique-entries counts
   - draws a fixed HUD (FPS, object count, zone stats) that never
     overlaps object labels, even for objects whose box reaches near the
     top of the frame
5. If logging is enabled (`L` key, or always-on in the web dashboard),
   `TrackLogger` writes one CSV row per tracked object per frame:
   frame number, timestamp, track ID, class, confidence, position,
   dwell time, and whether it was inside the monitored zone.
6. `main.py` loops until `Q`/`ESC` or end of source; `app.py` streams the
   same pipeline over HTTP via Flask for the web dashboard.

---

## Known Limitations

- **Track ID switching on occlusion/re-acquisition**: ByteTrack can assign
  a new ID to the same physical object after a brief occlusion or large
  pose change (e.g. looking away then back at the camera), particularly
  for a single subject at close range. This means zone "total entries"
  can overcount when the same object is repeatedly re-acquired, rather
  than genuinely re-entering. A documented, well-known limitation of
  IoU/motion-based trackers like ByteTrack, not a bug in the counting
  logic itself.
- **Web dashboard FPS is lower than the desktop app** (~4–5 FPS vs
  ~12–20 FPS) due to JPEG-encoding and HTTP-streaming overhead in Flask.
  For FPS benchmarking, use the desktop `main.py` figures.

---

## Technical Requirements Met

| Requirement | How |
|-------------|-----|
| ≥ 15 object classes | YOLOv8 detects 80 COCO classes out-of-the-box |
| ≥ 15 FPS on CPU | YOLOv8n achieves ~12–20+ FPS on CPU (desktop app) |
| Bounding boxes + labels + confidence | `display.py` |
| Live webcam + video file | `video_source.py` with `config.SOURCE` |
| 3 frameworks | YOLOv8 (Ultralytics), OpenCV, PyTorch (YOLOv8 backend) |
| Real dataset | COCO (pre-trained weights, 80 categories, 330K images) |
| **Multi-object tracking** | ByteTrack via `model.track()`, persistent IDs |
| **Behavioral/temporal analytics** | Dwell time, zone occupancy, entry counting |
| **Structured data export** | CSV session logging (`logger.py`) |
| **Web-based interface** | Flask dashboard (`app.py`) with live stats + upload |

---

## Dataset

Pre-trained on **COCO** (Common Objects in Context):
- 330,000 images, 80 object categories
- Categories include: person, car, bicycle, dog, cat, laptop, phone,
  chair, bottle, fire hydrant, and 70 more.
