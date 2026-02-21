#!/usr/bin/env python3
"""
Project 5: Performance Recorder & Replay 🎬
=============================================
Records your pizza acrobatics sessions with skeleton data,
then replays them with any visual effect overlay.
Export to MP4 for social media sharing.

Controls (RECORDING mode):
    R       — Start / Stop recording
    Q / ESC — Quit

Controls (REPLAY mode):
    SPACE   — Play / Pause
    LEFT    — Rewind 2 seconds
    RIGHT   — Forward 2 seconds
    1-4     — Apply effect (trails / particles / silhouette / rhythm)
    0       — No effect (raw footage)
    E       — Export current replay to MP4
    Q / ESC — Back to recording mode
"""

import sys
import os
import time
import json
import pickle

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from shared.kinect import CameraSource
from shared.body_tracker import BodyTracker
from shared.effects import (
    ParticleSystem, TrailRenderer, apply_glow, apply_edge_glow,
    fade_frame, cycle_color, get_palette, PALETTES
)

WINDOW_NAME = "Performance Recorder"
WIDTH, HEIGHT = 640, 480
RECORDINGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recordings")


class PerformanceRecorder:
    """Records and replays pizza acrobatics performances with effect overlays."""

    def __init__(self):
        self.cam = CameraSource(prefer_kinect=True, width=WIDTH, height=HEIGHT)
        self.tracker = BodyTracker(model_complexity=0)

        self.recording = False
        self.replaying = False
        self.paused = False

        # Record buffers
        self.frames = []
        self.skeleton_data = []
        self.timestamps = []

        # Replay state
        self.replay_idx = 0
        self.replay_effect = "none"
        self.replay_particles = ParticleSystem(max_particles=1000, palette="aurora")
        self.replay_trail = TrailRenderer(max_length=60)

        self.fps = 0
        self.frame_count = 0
        self.fps_time = time.time()
        self.time_val = 0

        self.session_count = 0

        os.makedirs(RECORDINGS_DIR, exist_ok=True)

    def run(self):
        print("=" * 60)
        print("  🎬 Performance Recorder & Replay")
        print("  Record your pizza acrobatics!")
        print("=" * 60)

        if not self.cam.open():
            print("ERROR: Could not open camera!")
            return

        print(f"Camera: {self.cam.source_name}")
        print("Press R to start recording, Q to quit\n")

        while True:
            if self.replaying:
                if not self._replay_loop():
                    self.replaying = False
                    continue
            else:
                if not self._record_loop():
                    break

        self.tracker.close()
        self.cam.close()
        cv2.destroyAllWindows()

    def _record_loop(self):
        """Main recording loop. Returns False to quit."""
        rgb, depth = self.cam.get_frame()
        if rgb is None:
            return False

        self.time_val += 0.016
        self.frame_count += 1
        if self.frame_count % 3 == 0:
            self.tracker.detect(rgb)

        display = rgb.copy()

        # Draw skeleton
        if self.tracker.detected:
            self.tracker.draw_skeleton(display)

        # If recording, store frame data
        if self.recording:
            self.frames.append(rgb.copy())
            if self.tracker.detected:
                skeleton = []
                for lm in self.tracker.landmarks:
                    skeleton.append({
                        'x': lm.x, 'y': lm.y, 'z': lm.z,
                        'visibility': lm.visibility,
                        'speed': lm.speed, 'vx': lm.vx, 'vy': lm.vy
                    })
            else:
                skeleton = None
            self.skeleton_data.append(skeleton)
            self.timestamps.append(time.time())

            # Recording indicator
            elapsed = len(self.frames) / 30.0  # approx duration
            rec_color = (0, 0, 255) if int(self.time_val * 3) % 2 == 0 else (0, 0, 180)
            cv2.circle(display, (30, 30), 12, rec_color, -1)
            cv2.putText(display, f"REC {elapsed:.1f}s ({len(self.frames)} frames)",
                        (50, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

        # FPS
        self.frame_count += 1
        if time.time() - self.fps_time >= 1.0:
            self.fps = self.frame_count / (time.time() - self.fps_time)
            self.frame_count = 0
            self.fps_time = time.time()

        # UI
        self._draw_record_ui(display)
        cv2.imshow(WINDOW_NAME, display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            if self.recording:
                self._stop_recording()
            return False
        elif key in (ord('r'), ord('R')):
            if not self.recording:
                self._start_recording()
            else:
                self._stop_recording()
                self.replaying = True
        elif key in (ord('p'), ord('P')):
            # List and load a previous recording
            self._list_recordings()

        return True

    def _replay_loop(self):
        """Replay loop with effect overlays. Returns False to exit replay."""
        if not self.frames:
            print("No frames to replay!")
            return False

        if not self.paused:
            self.replay_idx += 1
            if self.replay_idx >= len(self.frames):
                self.replay_idx = 0  # Loop

        self.time_val += 0.016

        # Get recorded frame and skeleton
        frame = self.frames[self.replay_idx].copy()
        skeleton = self.skeleton_data[self.replay_idx]

        # Apply selected effect
        display = self._apply_replay_effect(frame, skeleton)

        # Progress bar
        h, w = display.shape[:2]
        progress = self.replay_idx / max(1, len(self.frames) - 1)
        bar_y = h - 40
        cv2.rectangle(display, (20, bar_y), (w - 20, bar_y + 8), (50, 50, 50), -1)
        cv2.rectangle(display, (20, bar_y), (20 + int((w - 40) * progress), bar_y + 8),
                      (0, 255, 200), -1)

        # Replay UI
        time_str = f"{self.replay_idx / 30:.1f}s / {len(self.frames) / 30:.1f}s"
        status = "PAUSED" if self.paused else "PLAYING"
        cv2.putText(display, f"REPLAY [{status}] {time_str} | Effect: {self.replay_effect}",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        controls = "[SPACE]Pause [</>]Seek [1-4]Effect [0]None [E]xport [Q]Back"
        cv2.putText(display, controls, (20, h - 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 120, 120), 1, cv2.LINE_AA)

        cv2.imshow(WINDOW_NAME, display)

        key = cv2.waitKey(33) & 0xFF  # ~30fps playback
        if key in (ord('q'), ord('Q'), 27):
            self.replay_trail.clear()
            self.replay_particles.particles.clear()
            return False
        elif key == ord(' '):
            self.paused = not self.paused
        elif key == 81 or key == ord(','):  # LEFT arrow or comma
            self.replay_idx = max(0, self.replay_idx - 60)
            self.replay_trail.clear()
        elif key == 83 or key == ord('.'):  # RIGHT arrow or period
            self.replay_idx = min(len(self.frames) - 1, self.replay_idx + 60)
        elif key == ord('0'):
            self.replay_effect = "none"
            self.replay_trail.clear()
            self.replay_particles.particles.clear()
        elif key == ord('1'):
            self.replay_effect = "trails"
            self.replay_trail.clear()
        elif key == ord('2'):
            self.replay_effect = "particles"
            self.replay_particles.particles.clear()
        elif key == ord('3'):
            self.replay_effect = "silhouette"
        elif key == ord('4'):
            self.replay_effect = "combo"
            self.replay_trail.clear()
            self.replay_particles.particles.clear()
        elif key in (ord('e'), ord('E')):
            self._export_mp4()

        return True

    def _apply_replay_effect(self, frame, skeleton):
        """Apply visual effect to a replay frame."""
        if self.replay_effect == "none":
            # Just draw skeleton
            if skeleton:
                self._draw_skeleton_from_data(frame, skeleton)
            return frame

        elif self.replay_effect == "trails":
            canvas = np.zeros_like(frame)
            canvas = fade_frame(canvas, 0.95) if hasattr(self, '_trail_canvas') else canvas
            if skeleton:
                self._update_trail_from_data(skeleton, frame.shape[1], frame.shape[0])
            self.replay_trail.draw(canvas)
            self._trail_canvas = canvas
            return np.maximum(frame, canvas)

        elif self.replay_effect == "particles":
            if skeleton:
                self._emit_particles_from_data(skeleton, frame.shape[1], frame.shape[0])
            self.replay_particles.update()
            canvas = frame.copy()
            self.replay_particles.draw(canvas)
            return apply_glow(canvas, intensity=0.3)

        elif self.replay_effect == "silhouette":
            # Edge detection on the body area
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            kernel = np.ones((3, 3), np.uint8)
            edges = cv2.dilate(edges, kernel, iterations=1)

            canvas = np.zeros_like(frame)
            palette = get_palette("aurora")
            color = cycle_color(palette, self.time_val * 0.3)
            canvas[edges > 0] = color

            canvas = apply_glow(canvas, intensity=0.8)
            if skeleton:
                self._draw_skeleton_from_data(canvas, skeleton, color=(0, 255, 200))
            return canvas

        elif self.replay_effect == "combo":
            canvas = np.zeros_like(frame)
            if skeleton:
                self._update_trail_from_data(skeleton, frame.shape[1], frame.shape[0])
                self._emit_particles_from_data(skeleton, frame.shape[1], frame.shape[0])
            self.replay_trail.draw(canvas)
            self.replay_particles.update()
            self.replay_particles.draw(canvas)
            canvas = apply_glow(canvas, intensity=0.4)
            return np.maximum(frame, canvas)

        return frame

    def _draw_skeleton_from_data(self, frame, skeleton, color=(0, 255, 200)):
        """Draw skeleton from saved data."""
        h, w = frame.shape[:2]
        from shared.body_tracker import SKELETON_CONNECTIONS

        for (j1, j2) in SKELETON_CONNECTIONS:
            if j1 < len(skeleton) and j2 < len(skeleton):
                s1, s2 = skeleton[j1], skeleton[j2]
                if s1 and s2 and s1['visibility'] > 0.3 and s2['visibility'] > 0.3:
                    p1 = (int(s1['x'] * w), int(s1['y'] * h))
                    p2 = (int(s2['x'] * w), int(s2['y'] * h))
                    cv2.line(frame, p1, p2, color, 2, cv2.LINE_AA)

    def _update_trail_from_data(self, skeleton, w, h):
        """Update trails from saved skeleton data."""
        palette = get_palette("aurora")
        for jid, name in [(15, "left"), (16, "right")]:
            if jid < len(skeleton) and skeleton[jid]:
                s = skeleton[jid]
                if s['visibility'] > 0.4:
                    pos = (int(s['x'] * w), int(s['y'] * h))
                    color = cycle_color(palette, self.time_val * 0.3 + jid * 0.5)
                    self.replay_trail.add_point(name, pos, color, s['speed'])

    def _emit_particles_from_data(self, skeleton, w, h):
        """Emit particles from saved skeleton data."""
        for jid in [15, 16]:
            if jid < len(skeleton) and skeleton[jid]:
                s = skeleton[jid]
                if s['visibility'] > 0.4 and s['speed'] > 0.3:
                    px, py = int(s['x'] * w), int(s['y'] * h)
                    count = max(1, int(s['speed'] * 3))
                    self.replay_particles.emit(
                        px, py,
                        vx=s.get('vx', 0) * 30,
                        vy=s.get('vy', 0) * 30,
                        count=count, speed=4, size=4, life=1.5
                    )

    def _start_recording(self):
        """Start a new recording session."""
        self.recording = True
        self.frames = []
        self.skeleton_data = []
        self.timestamps = []
        print("🔴 Recording started!")

    def _stop_recording(self):
        """Stop recording and save to disk."""
        self.recording = False
        if not self.frames:
            print("No frames recorded.")
            return

        duration = len(self.frames) / 30.0
        print(f"⏹ Recording stopped — {len(self.frames)} frames ({duration:.1f}s)")

        # Save recording
        session_name = f"session_{self.session_count:04d}"
        session_dir = os.path.join(RECORDINGS_DIR, session_name)
        os.makedirs(session_dir, exist_ok=True)

        # Save skeleton data
        skeleton_path = os.path.join(session_dir, "skeleton.pkl")
        with open(skeleton_path, 'wb') as f:
            pickle.dump({
                'skeleton_data': self.skeleton_data,
                'timestamps': self.timestamps,
                'frame_count': len(self.frames),
                'width': WIDTH,
                'height': HEIGHT,
            }, f)

        # Save video
        video_path = os.path.join(session_dir, "raw_video.avi")
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        writer = cv2.VideoWriter(video_path, fourcc, 30.0, (WIDTH, HEIGHT))
        for frame in self.frames:
            writer.write(frame)
        writer.release()

        self.session_count += 1
        print(f"💾 Saved to: {session_dir}")
        print(f"   Video: {video_path}")
        print(f"   Skeleton: {skeleton_path}")

    def _export_mp4(self):
        """Export current replay with effects to MP4."""
        if not self.frames:
            print("Nothing to export!")
            return

        export_name = f"export_{self.replay_effect}_{int(time.time())}.mp4"
        export_path = os.path.join(RECORDINGS_DIR, export_name)

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(export_path, fourcc, 30.0, (WIDTH, HEIGHT))

        print(f"📹 Exporting {len(self.frames)} frames with '{self.replay_effect}' effect...")

        # Reset effect state for clean export
        self.replay_trail.clear()
        self.replay_particles.particles.clear()

        for i, (frame, skeleton) in enumerate(zip(self.frames, self.skeleton_data)):
            self.time_val = i * 0.033
            display = self._apply_replay_effect(frame.copy(), skeleton)
            writer.write(display)

            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(self.frames)} frames...")

        writer.release()
        print(f"✅ Exported: {export_path}")

    def _list_recordings(self):
        """List available recordings."""
        if not os.path.exists(RECORDINGS_DIR):
            print("No recordings found.")
            return

        sessions = sorted(os.listdir(RECORDINGS_DIR))
        if not sessions:
            print("No recordings found.")
            return

        print("\nAvailable recordings:")
        for s in sessions:
            session_dir = os.path.join(RECORDINGS_DIR, s)
            if os.path.isdir(session_dir):
                pkl = os.path.join(session_dir, "skeleton.pkl")
                if os.path.exists(pkl):
                    with open(pkl, 'rb') as f:
                        data = pickle.load(f)
                    frames = data['frame_count']
                    dur = frames / 30.0
                    print(f"  {s}: {frames} frames ({dur:.1f}s)")
        print()

    def _draw_record_ui(self, frame):
        h, w = frame.shape[:2]
        if not self.recording:
            cv2.putText(frame, "Press [R] to record, [P] to list recordings",
                        (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(frame, f"FPS: {self.fps:.0f}", (w - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)
        controls = "[R]ecord [P]revious [Q]uit"
        cv2.putText(frame, controls, (20, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1, cv2.LINE_AA)


def main():
    app = PerformanceRecorder()
    app.run()


if __name__ == "__main__":
    main()
