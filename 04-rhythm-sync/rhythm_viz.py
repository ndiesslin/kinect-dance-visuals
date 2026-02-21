#!/usr/bin/env python3
"""
Project 4: Rhythm Sync Visualizer 🎵
======================================
Syncs visual effects to music beats for pizza acrobatics routines.
Combines trails, particles, and silhouette effects that pulse with the rhythm.

Controls:
    Q / ESC — Quit
    L       — Load music file (prints file dialog path)
    SPACE   — Play / Pause music
    M       — Toggle microphone beat detection
    1-4     — Visual mode (pulse rings / beat particles / rhythm trails / combo)
    5-6     — Color palette
    B       — Toggle background
    +/-     — Adjust beat sensitivity
    S       — Save screenshot
"""

import sys
import os
import time
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from shared.kinect import CameraSource
from shared.body_tracker import BodyTracker
from shared.effects import (
    ParticleSystem, TrailRenderer, apply_glow, fade_frame,
    cycle_color, get_palette, generate_rings, PALETTES
)
from shared.audio import BeatDetector

WINDOW_NAME = "Rhythm Sync Visualizer"
WIDTH, HEIGHT = 640, 480


class RhythmViz:
    """Rhythm-synced visual effects for pizza acrobatics."""

    MODES = ["pulse_rings", "beat_particles", "rhythm_trails", "combo"]

    def __init__(self):
        self.cam = CameraSource(prefer_kinect=True, width=WIDTH, height=HEIGHT)
        self.tracker = BodyTracker(model_complexity=0)
        self.beat = BeatDetector()
        self.particles = ParticleSystem(max_particles=1500, palette="aurora")
        self.trail = TrailRenderer(max_length=50)

        self.mode = "combo"
        self.palette_name = "aurora"
        self.palette_names = list(PALETTES.keys())
        self.black_bg = True
        self.use_mic = False

        self.canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.fps = 0
        self.frame_count = 0
        self.fps_time = time.time()
        self.time_val = 0
        self.screenshot_count = 0

        # Beat visualization state
        self.beat_flash = 0.0
        self.ring_radius = 0
        self.beat_count = 0
        self.sensitivity = 1.0

        # Music file
        self.music_loaded = False

    def run(self):
        print("=" * 60)
        print("  🎵 Rhythm Sync Visualizer")
        print("  Dance to the beat!")
        print("=" * 60)
        print("\nTip: Load a music file with 'L' or use mic detection with 'M'")
        print("Without music, beats are generated at 120 BPM\n")

        if not self.cam.open():
            print("ERROR: Could not open camera!")
            return

        print(f"Camera: {self.cam.source_name}\n")

        while True:
            rgb, depth = self.cam.get_frame()
            if rgb is None:
                break

            self.time_val += 0.016

            # Detect body (every 3rd frame)
            if self.frame_count % 3 == 0:
                self.tracker.detect(rgb)

            # Check beats
            is_beat = False
            if self.use_mic:
                is_beat = self.beat.is_mic_beat()
            else:
                is_beat = self.beat.is_beat()

            beat_intensity = self.beat.beat_intensity() * self.sensitivity

            if is_beat:
                self.beat_flash = 1.0
                self.ring_radius = 0
                self.beat_count += 1

            # Fade canvas
            fade = 0.85 + beat_intensity * 0.1
            self.canvas = fade_frame(self.canvas, factor=fade)

            # Render based on mode
            if self.mode == "pulse_rings" or self.mode == "combo":
                self._render_pulse_rings(beat_intensity)
            if self.mode == "beat_particles" or self.mode == "combo":
                self._render_beat_particles(rgb, is_beat, beat_intensity)
            if self.mode == "rhythm_trails" or self.mode == "combo":
                self._render_rhythm_trails(rgb, beat_intensity)

            # Update particles
            self.particles.update()
            self.particles.draw(self.canvas)

            # Compose display
            if self.black_bg:
                display = self.canvas.copy()
            else:
                alpha = 0.3 + beat_intensity * 0.2
                display = np.maximum(rgb, self.canvas)

            # Beat flash overlay
            if self.beat_flash > 0:
                palette = get_palette(self.palette_name)
                flash_color = cycle_color(palette, self.beat_count * 0.3)
                flash = np.full((HEIGHT, WIDTH, 3), flash_color, dtype=np.uint8)
                display = cv2.addWeighted(display, 1.0, flash, self.beat_flash * 0.15, 0)
                self.beat_flash = max(0, self.beat_flash - 0.08)

            display = apply_glow(display, intensity=0.3 + beat_intensity * 0.4)
            self._draw_ui(display, beat_intensity)

            # FPS
            self.frame_count += 1
            if time.time() - self.fps_time >= 1.0:
                self.fps = self.frame_count / (time.time() - self.fps_time)
                self.frame_count = 0
                self.fps_time = time.time()

            cv2.imshow(WINDOW_NAME, display)
            if not self._handle_input():
                break

        self.beat.close()
        self.tracker.close()
        self.cam.close()
        cv2.destroyAllWindows()

    def _render_pulse_rings(self, beat_intensity):
        """Expanding concentric rings that pulse on beats."""
        palette = get_palette(self.palette_name)
        cx, cy = WIDTH // 2, HEIGHT // 2

        # If body detected, center on body
        if self.tracker.detected:
            nose = self.tracker.get_joint(0)
            if nose and nose.visibility > 0.5:
                cx, cy = nose.pixel_pos(WIDTH, HEIGHT)

        # Draw expanding rings
        self.ring_radius += 3 + beat_intensity * 8
        num_rings = 5

        for i in range(num_rings):
            r = int((self.ring_radius + i * 50) % max(WIDTH, HEIGHT))
            if r > 0:
                alpha = max(0, 1.0 - r / max(WIDTH, HEIGHT))
                color = cycle_color(palette, self.time_val * 0.2 + i * 0.2)
                color = tuple(int(c * alpha * (0.5 + beat_intensity * 0.5)) for c in color)
                thickness = max(1, int(2 + beat_intensity * 3))
                cv2.circle(self.canvas, (cx, cy), r, color, thickness, cv2.LINE_AA)

    def _render_beat_particles(self, frame, is_beat, beat_intensity):
        """Emit particles that react to beats."""
        if not self.tracker.detected:
            return

        h, w = frame.shape[:2]
        hand_joints = [15, 16]

        for jid in hand_joints:
            lm = self.tracker.get_joint(jid)
            if lm and lm.visibility > 0.4:
                px, py = lm.pixel_pos(w, h)

                # Continuous emission based on movement
                if lm.speed > 0.3:
                    count = max(1, int(lm.speed * 2 * beat_intensity * 3))
                    self.particles.emit(
                        px, py,
                        count=count,
                        speed=3 + beat_intensity * 5,
                        size=3 + beat_intensity * 4,
                        life=1.0 + beat_intensity,
                        style="circle"
                    )

                # Burst on beat
                if is_beat and lm.speed > 0.2:
                    self.particles.emit_burst(
                        px, py,
                        count=int(25 * self.sensitivity),
                        speed=8.0,
                        size=5,
                        life=2.0
                    )

    def _render_rhythm_trails(self, frame, beat_intensity):
        """Trails that intensify on beats."""
        if not self.tracker.detected:
            return

        h, w = frame.shape[:2]
        palette = get_palette(self.palette_name)

        tracked = {15: "left_hand", 16: "right_hand", 13: "left_elbow", 14: "right_elbow"}

        for jid, name in tracked.items():
            lm = self.tracker.get_joint(jid)
            if lm and lm.visibility > 0.4:
                pos = lm.pixel_pos(w, h)
                color = cycle_color(palette, self.time_val * 0.3 + jid * 0.2)
                # Scale color brightness with beat
                color = tuple(int(c * (0.4 + beat_intensity * 0.6)) for c in color)
                speed = lm.speed * (1 + beat_intensity * 2)
                self.trail.add_point(name, pos, color=color, speed=speed)

        self.trail.draw(self.canvas)

    def _draw_ui(self, frame, beat_intensity):
        h, w = frame.shape[:2]

        # BPM display
        bpm_text = f"BPM: {self.beat.bpm:.0f}"
        source_text = "MIC" if self.use_mic else ("FILE" if self.music_loaded else "SYNTH")
        cv2.putText(frame, f"{bpm_text} [{source_text}] | Mode: {self.mode}",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        # Beat indicator
        indicator_size = int(10 + beat_intensity * 20)
        indicator_color = (0, 255, 0) if beat_intensity > 0.5 else (0, 100, 0)
        cv2.circle(frame, (w - 30, 25), indicator_size, indicator_color, -1)

        cv2.putText(frame, f"FPS: {self.fps:.0f}", (w - 120, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

        controls = "[SPACE]Play [M]ic [L]oad [1-4]Mode [+/-]Sensitivity [Q]uit"
        cv2.putText(frame, controls, (20, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 120, 120), 1, cv2.LINE_AA)

    def _handle_input(self):
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            return False
        elif key == ord(' '):
            if self.music_loaded:
                if self.beat.playing:
                    self.beat.stop()
                    print("Paused")
                else:
                    self.beat.play()
                    print("Playing")
            else:
                print("No music loaded — press L to load, or M for mic detection")
        elif key in (ord('l'), ord('L')):
            print("\nTo load music, run this script with: --music <path_to_file>")
            print("Supported: MP3, WAV, OGG, FLAC")
            print("Example: python rhythm_viz.py --music ~/Music/routine_song.mp3\n")
        elif key in (ord('m'), ord('M')):
            if not self.use_mic:
                if self.beat.start_mic_detection():
                    self.use_mic = True
                    print("Microphone beat detection ON")
                else:
                    print("Could not start mic detection")
            else:
                self.use_mic = False
                print("Microphone beat detection OFF")
        elif ord('1') <= key <= ord('4'):
            self.mode = self.MODES[key - ord('1')]
            print(f"Mode: {self.mode}")
        elif ord('5') <= key <= ord('6'):
            idx = key - ord('5')
            if idx < len(self.palette_names):
                self.palette_name = self.palette_names[idx]
                self.particles.palette = self.palette_name
                print(f"Theme: {self.palette_name}")
        elif key in (ord('b'), ord('B')):
            self.black_bg = not self.black_bg
        elif key in (ord('s'), ord('S')):
            fn = f"rhythm_{self.screenshot_count:04d}.png"
            fp = os.path.join(os.path.dirname(os.path.abspath(__file__)), fn)
            self.screenshot_count += 1
            print(f"Screenshot: {fp}")
        elif key == ord('+') or key == ord('='):
            self.sensitivity = min(3.0, self.sensitivity + 0.25)
            print(f"Sensitivity: {self.sensitivity:.2f}")
        elif key == ord('-'):
            self.sensitivity = max(0.25, self.sensitivity - 0.25)
            print(f"Sensitivity: {self.sensitivity:.2f}")
        return True


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Rhythm Sync Visualizer")
    parser.add_argument("--music", type=str, help="Path to music file")
    parser.add_argument("--mic", action="store_true", help="Use microphone for beat detection")
    args = parser.parse_args()

    app = RhythmViz()

    if args.music:
        if app.beat.load_file(args.music):
            app.music_loaded = True
            app.beat.play()

    if args.mic:
        app.beat.start_mic_detection()
        app.use_mic = True

    app.run()


if __name__ == "__main__":
    main()
