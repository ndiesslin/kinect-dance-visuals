# Kinect V2 Dance — Artistic Visuals for Pizza Acrobatics 🍕🎨

A collection of 6 Python projects that use the **Xbox Kinect v2** (or any webcam) to generate stunning real-time visual effects during pizza acrobatics performances. Works on **Linux** and **macOS (M1/M2/Intel)**.

![Python](https://img.shields.io/badge/Python-3.8+-blue) ![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green) ![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose-orange) ![License](https://img.shields.io/badge/License-MIT-yellow)

---

## ✨ Features

- **33-joint body tracking** via MediaPipe Pose — works in real time
- **Pizza acrobatics detection** — recognizes dough tosses and spins
- **6 color palettes** — neon, fire, ice, pizza 🍕, aurora, midnight
- **Kinect v2 + webcam support** — auto-detects hardware, falls back gracefully
- **Beat-synced visuals** — sync effects to music files or live microphone input
- **Record & replay** — capture sessions and export to MP4

---

## 🚀 Quick Start

### Linux (with optional Kinect v2)
```bash
cd ~/projects/kinect-v2-dance
./setup.sh                              # Builds libfreenect2 + installs deps
source venv/bin/activate
python 01-motion-trail-painter/trail_painter.py
```

### macOS (M1/M2/Intel — webcam)
```bash
cd ~/projects/kinect-v2-dance
bash setup_mac.sh                       # Installs deps (no Kinect needed)
source venv/bin/activate
python 01-motion-trail-painter/trail_painter.py
```

> **Note:** All projects work with a regular webcam. Kinect v2 adds depth features on Linux only.

---

## 🎨 The Projects

### 0. Test Viewer — `00-kinect-setup/test_viewer.py`

Camera and body tracking verification tool. Shows your live feed with a skeleton overlay, FPS counter, and real-time detection of pizza tosses and dough spinning.

**Controls:** `S` skeleton · `D` depth view · `F` FPS · `Q` quit

---

### 1. Motion Trail Painter — `01-motion-trail-painter/trail_painter.py`

Paints colorful, fading rainbow trails behind your hands as you move. Trail thickness reacts to movement speed — fast pizza tosses create bold streaks. Detects circular dough-spinning motions and triggers spiral trail effects.

**Controls:** `1-6` color theme · `C` clear · `S` save screenshot · `B` background · `T` toggle speed-reactive · `+/-` trail length · `Q` quit

---

### 2. Particle Explosion — `02-particle-explosion/particle_viz.py`

Particles burst from your body joints, with intensity proportional to how fast you're moving. Pizza tosses trigger upward **particle fountains**; spinning creates **spiral particle rings**.

**Controls:** `1-6` theme · `P` particle style (circle/spark/square) · `G` gravity · `+/-` intensity · `S` save · `Q` quit

---

### 3. Silhouette Art — `03-silhouette-art/silhouette.py`

Creates artistic body silhouettes using MediaPipe's segmentation mask (or Kinect depth for pixel-perfect cutouts). Six render modes and automatic dramatic-pose capture when you extend your arms wide.

| Mode | Key | Effect |
|------|-----|--------|
| Neon Outline | `1` | Multi-layered glowing edges |
| Filled Gradient | `2` | Color gradient fills the silhouette |
| Mirror | `3` | Neon outline with mirror reflection |
| Kaleidoscope | `4` | 4-way mirrored pattern |
| Double Exposure | `5` | Camera feed fills the silhouette with color shift |
| Depth Silhouette | `6` | **Kinect exclusive** — depth-colored body fill (closer=warm, far=cool) |

**Controls:** `M` mirror · `B` background style · `P` poster capture · `S` save · `Q` quit

---

### 4. Rhythm Sync — `04-rhythm-sync/rhythm_viz.py`

Syncs visual effects to music for competition routines. Load an audio file for pre-analyzed beats, use your microphone, or let it generate synthetic beats at 120 BPM.

```bash
# With a music file
python 04-rhythm-sync/rhythm_viz.py --music ~/Music/routine_song.mp3

# With microphone beat detection
python 04-rhythm-sync/rhythm_viz.py --mic
```

**Modes:** `1` pulse rings · `2` beat particles · `3` rhythm trails · `4` combo

**Controls:** `SPACE` play/pause · `M` mic detection · `+/-` sensitivity · `Q` quit

---

### 5. Performance Recorder — `05-performance-recorder/recorder.py`

Record your pizza acrobatics sessions (video + skeleton data), then replay them with any visual effect layered on top. Export the final result to MP4 for social media.

**Recording:** Press `R` to start/stop recording.

**Replay:** After recording, choose an effect overlay:
- `0` raw footage · `1` trails · `2` particles · `3` silhouette · `4` combo
- `SPACE` pause · `←/→` seek · `E` export to MP4

---

## 📁 Project Structure

```
kinect-v2-dance/
├── setup.sh                  # One-click system + Python setup
├── requirements.txt          # Python dependencies
├── shared/                   # Shared utility library
│   ├── kinect.py             # Camera abstraction (Kinect v2 / webcam)
│   ├── body_tracker.py       # MediaPipe Pose + pizza move detection
│   ├── effects.py            # Particles, trails, glow, palettes
│   ├── depth.py              # Kinect depth: segmentation, dough detection, volumetric
│   └── audio.py              # Beat detection + music playback
├── 00-kinect-setup/          # Test viewer
├── 01-motion-trail-painter/  # Motion trails
├── 02-particle-explosion/    # Particle effects
├── 03-silhouette-art/        # Silhouette art
├── 04-rhythm-sync/           # Beat-synced visuals
└── 05-performance-recorder/  # Record + replay + export
```

---

## 🔧 Requirements

### Hardware
- **Camera**: Any USB webcam works. For depth data, use an Xbox Kinect v2 (Xbox One model) with a USB 3.0 port and Kinect power adapter.

### Software
- **OS**: Linux Mint / Ubuntu 20.04+
- **Python**: 3.8+
- **Key libraries**: OpenCV, MediaPipe, pygame, librosa, numpy

The `setup.sh` script handles all installation automatically, including:
- System packages (`cmake`, `libusb`, `ffmpeg`, etc.)
- `libfreenect2` (Kinect v2 driver, built from source)
- Udev rules (for Kinect access without root)
- Python virtual environment + pip packages

---

## 🎯 Pizza Acrobatics Detection

The body tracker includes custom algorithms for detecting pizza acrobatics moves:

| Move | Detection Method | Visual Response |
|------|-----------------|-----------------
| **Toss** | Rapid upward hand velocity | Particle fountain, vertical trail streak |
| **Spin** | Circular hand motion (cross-product analysis) | Spiral trails, ring particles |
| **Catch** | Sudden deceleration after toss | Radial particle burst |
| **Wide pose** | Arms extended > 2.5× shoulder width | Auto screenshot capture |

---

## 🔮 Kinect Depth Enhancements

When a Kinect v2 is connected, all projects unlock **depth-powered features** not possible with a regular webcam:

| Feature | Webcam | Kinect v2 |
|---------|--------|-----------|
| Body tracking | ✅ MediaPipe (33 joints) | ✅ MediaPipe + depth |
| Body segmentation | ⚠️ ML estimate | ✅ Pixel-perfect depth cutout |
| 3D particle sizing | ❌ | ✅ Closer = bigger/brighter |
| Dough detection | ❌ | ✅ Spots dough in the air |
| Depth fog | ❌ | ✅ Atmospheric distance haze |
| Works in darkness | ❌ | ✅ IR depth sensor |

- **3D Particles** (Project 2) — particle size scales with real depth; flying dough triggers spiral effects
- **Depth Silhouettes** (Project 3, key `6`) — body filled with depth-mapped colors
- **Volumetric Trails** (Project 1) — closer hands = thicker, more vivid trails
- **Dough Detection** (Projects 0 & 2) — spots circular depth blobs separating from your body

---

## 🎵 Audio Support

| Source | How to Use | Beat Detection |
|--------|-----------|----------------|
| Music file | `--music path/to/song.mp3` | Pre-analyzed with librosa |
| Microphone | `--mic` or press `M` | Real-time onset detection |
| Synthetic | Default (no args) | Generated at 120 BPM |

Supported audio formats: MP3, WAV, OGG, FLAC

---

## 📸 Screenshots & Exports

- Press `S` in any project to save a screenshot (PNG)
- Use the Performance Recorder to export full routines to MP4
- Screenshots are saved in each project's directory

---

## 🤝 Tips for Pizza Acrobatics

1. **Good lighting** helps body tracking accuracy — face a window or lamp
2. **Stand 6-8 feet** from the camera for full body tracking
3. **Wear contrasting clothes** against your background
4. **Start with the Test Viewer** to calibrate your setup
5. **Practice with a silicone disc** before using real dough near electronics!

---

## License

MIT
