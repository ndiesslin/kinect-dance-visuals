# Kinect V2 Dance — Project Context

## Overview
Real-time visual effects for pizza acrobatics using Kinect v2 or webcam. 6 Python projects sharing common modules. Cross-platform: Linux (Kinect + webcam) and macOS (webcam, optional Kinect).

## Project Structure
```
shared/                     # Shared modules used by all projects
  kinect.py                 # CameraSource — unified Kinect/webcam abstraction (lazy-loads pylibfreenect2)
  body_tracker.py           # BodyTracker — MediaPipe Tasks API pose detection (33 joints)
  effects.py                # TrailRenderer, ParticleSystem, apply_glow, palettes, etc.
  depth.py                  # VolumetricMapper, DoughDetector, DepthSegmenter (Kinect depth)
  audio.py                  # BeatDetector — music file + mic beat detection
  models/                   # MediaPipe model files (.task)

00-kinect-setup/            # Test viewer — camera + skeleton verification
01-motion-trail-painter/    # Colorful motion trails following hands
02-particle-explosion/      # Particles burst from joints based on speed
03-silhouette-art/          # Artistic body silhouettes with neon edges
04-rhythm-sync/             # Beat-synced visual effects
05-performance-recorder/    # Record sessions, replay with effects, export MP4
```

## Key Conventions

### Camera
- `CameraSource` in `shared/kinect.py` handles all camera access
- **Lazy loading**: `pylibfreenect2` is only imported when `open()` is called, NOT at module import time — this prevents the Kinect USB driver from interfering with OpenCV's Qt display backend
- Returns `(rgb, depth)` tuples — `depth` is `None` when using webcam
- Default resolution: **640×480** (required for performance on older hardware)

### Body Tracking
- Uses **MediaPipe Tasks API** (`mediapipe.tasks.vision.PoseLandmarker`), NOT the deprecated `mp.solutions` API
- Model: `pose_landmarker_lite.task` (default, 5.7MB) — `pose_landmarker_heavy.task` available for `model_complexity=2`
- Default `model_complexity=0` (lite) for performance
- **Frame skipping**: Detection runs every 3rd frame (`frame_num % 3 == 0`) to maintain responsive display
- Pizza acrobatics detection: `tracker.is_spinning()` and `tracker.is_tossing()` return `(bool, hand_name)`

### Display
- Use `np.maximum(rgb, canvas)` for trail/effect overlay on camera feed — NOT `cv2.addWeighted` which darkens the image
- Avoid `apply_glow()` on webcam mode (too CPU-intensive for older machines)
- Window names must be **ASCII only** (no emojis) to avoid Qt rendering issues
- Always call `cv2.waitKey(1)` every loop iteration to keep the window responsive

### Depth Features (Kinect Only)
- `VolumetricMapper` — maps depth to scale/brightness/fog
- `DepthSegmenter` — pixel-perfect body segmentation from depth data
- `DoughDetector` — detects flying pizza dough via depth blobs
- All depth features gracefully degrade when `depth is None`

## Setup
```bash
# Linux
./setup.sh && source venv/bin/activate

# macOS (webcam only)
bash setup_mac.sh && source venv/bin/activate

# macOS (with Kinect v2)
bash setup_mac.sh --kinect && source venv/bin/activate
```

## Running Projects
```bash
source venv/bin/activate
python 01-motion-trail-painter/trail_painter.py
python 02-particle-explosion/particle_viz.py
# etc.
```

## Dependencies
- Python 3.8+, OpenCV, MediaPipe, NumPy, setuptools<81
- `pylibfreenect2` + `libfreenect2` (optional, for Kinect v2)

## Common Pitfalls
1. **Black screen**: Usually caused by `pylibfreenect2` loading at import time — always use lazy loading via `CameraSource`
2. **"Not responding" window**: MediaPipe detection too slow — use `model_complexity=0` and frame skipping
3. **`pkg_resources` error**: Need `setuptools<81` (v82+ removed `pkg_resources` which `pylibfreenect2` needs)
4. **`mp.solutions` AttributeError**: MediaPipe 0.10.31+ removed the solutions API — use Tasks API instead
