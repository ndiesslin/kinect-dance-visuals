#!/usr/bin/env python3
"""
Project 2: Particle Explosion Visualizer 💥
=============================================
Particles burst from your body joints, reacting to movement velocity.
Fast pizza tosses trigger upward particle fountains; catches create radial bursts.

Controls:
    Q / ESC — Quit
    1-6     — Change color palette (neon/fire/ice/pizza/aurora/midnight)
    P       — Change particle style (circle/spark/square)
    G       — Toggle gravity
    B       — Toggle black background vs camera
    +/-     — Adjust particle count multiplier
    S       — Save screenshot
    C       — Clear all particles
"""

import sys
import os
import time
import math
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from shared.kinect import CameraSource
from shared.body_tracker import BodyTracker, HAND_JOINTS, ARM_JOINTS, ALL_TRACKED
from shared.effects import (
    ParticleSystem, apply_glow, fade_frame, get_palette,
    cycle_color, PALETTES
)
from shared.depth import (
    VolumetricMapper, DoughDetector, DepthSegmenter,
    get_depth_at_point
)

WINDOW_NAME = "Particle Explosion Visualizer"
WIDTH, HEIGHT = 640, 480


class ParticleViz:
    """Particle system that reacts to body movement."""

    def __init__(self):
        self.cam = CameraSource(prefer_kinect=True, width=WIDTH, height=HEIGHT)
        self.tracker = BodyTracker(model_complexity=0)
        self.particles = ParticleSystem(max_particles=2000, palette="neon")

        self.palette_name = "neon"
        self.palette_names = list(PALETTES.keys())
        self.particle_style = "circle"
        self.styles = ["circle", "spark", "square"]
        self.style_idx = 0
        self.use_gravity = True
        self.black_bg = True
        self.multiplier = 1.0

        self.canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.fps = 0
        self.frame_count = 0
        self.fps_time = time.time()
        self.time_val = 0
        self.screenshot_count = 0

        # Depth features (activated when Kinect provides depth)
        self.volumetric = VolumetricMapper(near=800, far=3500)
        self.dough_detector = DoughDetector(min_blob_area=400, max_blob_area=20000)
        self.depth_segmenter = DepthSegmenter()
        self._has_depth = False
        self._current_depth = None

        # Cooldowns for special effects
        self._toss_cooldown = 0
        self._catch_cooldown = 0

    def run(self):
        print("=" * 60)
        print("  💥 Particle Explosion Visualizer")
        print("  Move to create particle effects!")
        print("=" * 60)

        if not self.cam.open():
            print("ERROR: Could not open camera!")
            return

        print(f"Camera: {self.cam.source_name}\n")

        while True:
            rgb, depth = self.cam.get_frame()
            if rgb is None:
                break

            self.time_val += 0.016
            self._frame_num = getattr(self, '_frame_num', 0) + 1
            if self._frame_num % 3 == 0:
                self.tracker.detect(rgb)

            # Track depth availability
            self._has_depth = depth is not None
            self._current_depth = depth

            # Fade canvas
            self.canvas = fade_frame(self.canvas, factor=0.93)

            if self.tracker.detected:
                self._emit_from_joints(rgb, depth)
                self._check_pizza_moves(rgb, depth)

            # Detect and emit from flying dough (Kinect depth only)
            if self._has_depth:
                body_mask = self.depth_segmenter.segment(depth)
                dough_blobs = self.dough_detector.detect(depth, body_mask)
                for blob in dough_blobs:
                    if blob.circularity > 0.4:
                        self.particles.emit_spiral(
                            blob.cx, blob.cy,
                            count=int(15 * self.multiplier),
                            radius=int(blob.area ** 0.5 / 2),
                            speed=4.0, life=1.5
                        )

            # Update and draw particles
            gravity = 0.15 if self.use_gravity else 0.0
            for p in self.particles.particles:
                p.gravity = gravity
            self.particles.update()
            self.particles.draw(self.canvas)

            # Compose display
            if self.black_bg:
                display = self.canvas.copy()
            else:
                display = cv2.addWeighted(rgb, 0.3, self.canvas, 0.9, 0)

            display = apply_glow(display, intensity=0.4, blur_size=11)
            self._draw_ui(display)

            # FPS
            self.frame_count += 1
            if time.time() - self.fps_time >= 1.0:
                self.fps = self.frame_count / (time.time() - self.fps_time)
                self.frame_count = 0
                self.fps_time = time.time()

            cv2.imshow(WINDOW_NAME, display)
            if not self._handle_input():
                break

        self.tracker.close()
        self.cam.close()
        cv2.destroyAllWindows()

    def _emit_from_joints(self, frame, depth=None):
        """Emit particles from joints based on their movement speed."""
        h, w = frame.shape[:2]

        # Emit from key joints — more particles when moving faster
        emit_joints = {
            15: 3.0,   # left wrist (high sensitivity)
            16: 3.0,   # right wrist
            19: 2.0,   # left index
            20: 2.0,   # right index
            13: 1.0,   # left elbow
            14: 1.0,   # right elbow
        }

        for joint_id, sensitivity in emit_joints.items():
            lm = self.tracker.get_joint(joint_id)
            if lm and lm.visibility > 0.4 and lm.speed > 0.3:
                px, py = lm.pixel_pos(w, h)
                count = int(lm.speed * sensitivity * self.multiplier)
                count = min(count, 15)

                # 3D depth-aware sizing: closer = bigger particles
                base_size = 3 + lm.speed * 2
                if depth is not None:
                    joint_depth = get_depth_at_point(depth, px, py)
                    if joint_depth > 0:
                        scale = self.volumetric.depth_to_scale(joint_depth,
                                                               min_scale=0.6, max_scale=2.0)
                        base_size *= scale
                        count = int(count * scale)

                self.particles.emit(
                    px, py,
                    vx=lm.vx * 50, vy=lm.vy * 50,
                    count=max(1, count),
                    speed=lm.speed * 3,
                    size=base_size,
                    life=1.5 + lm.speed * 0.5,
                    gravity=0.15 if self.use_gravity else 0.0,
                    style=self.particle_style,
                )

    def _check_pizza_moves(self, frame, depth=None):
        """Special effects for pizza acrobatics moves."""
        h, w = frame.shape[:2]

        # Decrement cooldowns
        self._toss_cooldown = max(0, self._toss_cooldown - 1)
        self._catch_cooldown = max(0, self._catch_cooldown - 1)

        # Pizza toss — upward fountain
        is_toss, hand = self.tracker.is_tossing(threshold=1.8)
        if is_toss and self._toss_cooldown == 0:
            joint_id = 15 if hand == 'left' else 16
            lm = self.tracker.get_joint(joint_id)
            if lm:
                px, py = lm.pixel_pos(w, h)
                self.particles.emit_fountain(
                    px, py, count=int(40 * self.multiplier),
                    speed=10.0, size=5, life=3.0
                )
                self._toss_cooldown = 15  # ~0.25s cooldown
                print("🍕 TOSS!")

        # Spinning — spiral particles
        is_spin, hand = self.tracker.is_spinning()
        if is_spin:
            joint_id = 15 if hand == 'left' else 16
            lm = self.tracker.get_joint(joint_id)
            if lm:
                px, py = lm.pixel_pos(w, h)
                self.particles.emit_spiral(
                    px, py, count=int(12 * self.multiplier),
                    radius=40, speed=4.0, life=1.5
                )

    def _draw_ui(self, frame):
        """Draw minimal UI."""
        h, w = frame.shape[:2]
        depth_str = " | DEPTH 3D" if self._has_depth else ""
        cv2.putText(frame, f"Theme: {self.palette_name} | Style: {self.particle_style}{depth_str}",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Particles: {self.particles.count}", (20, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(frame, f"FPS: {self.fps:.0f}", (w - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)
        controls = "[C]lear [P]article [G]ravity [B]ackground [1-6]Theme [Q]uit"
        cv2.putText(frame, controls, (20, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 120, 120), 1, cv2.LINE_AA)

    def _handle_input(self):
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            return False
        elif key in (ord('c'), ord('C')):
            self.particles.particles.clear()
            self.canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        elif key in (ord('p'), ord('P')):
            self.style_idx = (self.style_idx + 1) % len(self.styles)
            self.particle_style = self.styles[self.style_idx]
            print(f"Particle style: {self.particle_style}")
        elif key in (ord('g'), ord('G')):
            self.use_gravity = not self.use_gravity
            print(f"Gravity: {'ON' if self.use_gravity else 'OFF'}")
        elif key in (ord('b'), ord('B')):
            self.black_bg = not self.black_bg
        elif key in (ord('s'), ord('S')):
            fn = f"particles_{self.screenshot_count:04d}.png"
            fp = os.path.join(os.path.dirname(os.path.abspath(__file__)), fn)
            cv2.imwrite(fp, self.canvas)
            self.screenshot_count += 1
            print(f"Screenshot: {fp}")
        elif ord('1') <= key <= ord('6'):
            idx = key - ord('1')
            if idx < len(self.palette_names):
                self.palette_name = self.palette_names[idx]
                self.particles.palette = self.palette_name
                print(f"Theme: {self.palette_name}")
        elif key == ord('+') or key == ord('='):
            self.multiplier = min(3.0, self.multiplier + 0.25)
            print(f"Multiplier: {self.multiplier:.2f}")
        elif key == ord('-'):
            self.multiplier = max(0.25, self.multiplier - 0.25)
            print(f"Multiplier: {self.multiplier:.2f}")
        return True


def main():
    app = ParticleViz()
    app.run()


if __name__ == "__main__":
    main()
