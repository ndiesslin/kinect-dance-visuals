#!/usr/bin/env python3
"""
Project 1: Motion Trail Painter
====================================
Paints colorful, fading trails that follow your hands and body as you move.
Purpose-built for pizza acrobatics — detects circular dough-spinning motions
and triggers special spiral trail effects.

Controls:
    Q / ESC — Quit
    C       — Clear canvas
    S       — Save screenshot
    1-6     — Change color theme (neon/fire/ice/pizza/aurora/midnight)
    T       — Toggle trail thickness mode (speed-reactive vs. fixed)
    B       — Toggle black background vs. live camera feed
    +/-     — Adjust trail length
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
    TrailRenderer, get_palette, cycle_color, PALETTES
)
from shared.depth import VolumetricMapper, get_depth_at_point

WIDTH, HEIGHT = 640, 480


def main():
    cam = CameraSource(prefer_kinect=True, width=WIDTH, height=HEIGHT)

    if not cam.open():
        print("ERROR: Could not open camera!")
        sys.exit(1)

    print("=" * 60)
    print("  Motion Trail Painter")
    print("  Wave your hands to paint with light!")
    print("=" * 60)
    print(f"Camera: {cam.source_name}")
    print("Press Q to quit, C to clear, S to save screenshot\n")

    tracker = BodyTracker(model_complexity=0)
    volumetric = VolumetricMapper(near=800, far=3500)

    # Trail settings
    trail = TrailRenderer(max_length=80, fade=True, thickness_range=(2, 14))
    palette_name = "neon"
    palette_names = list(PALETTES.keys())
    speed_reactive = True
    black_bg = False
    trail_length = 80

    # Canvas for persistent painting
    canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    # State
    spiral_active = False
    spiral_angle = 0
    fps = 0
    frame_count = 0
    fps_time = time.time()
    time_val = 0
    screenshot_count = 0
    frame_num = 0

    while True:
        rgb, depth = cam.get_frame()
        if rgb is None:
            break

        h, w = rgb.shape[:2]
        frame_num += 1
        time_val += 0.016

        has_depth = depth is not None

        # Ensure canvas matches frame size
        if canvas.shape[:2] != (h, w):
            canvas = np.zeros((h, w, 3), dtype=np.uint8)

        # Only run pose detection every 3rd frame for performance
        if frame_num % 3 == 0:
            tracker.detect(rgb)

        # Fade trails
        canvas = (canvas.astype(np.float32) * 0.97).astype(np.uint8)

        # Update trail points from tracked joints
        if tracker.detected:
            palette = get_palette(palette_name)
            tracked_joints = {
                15: ("left_wrist", 0),
                16: ("right_wrist", 1),
                19: ("left_index", 2),
                20: ("right_index", 3),
                13: ("left_elbow", 4),
                14: ("right_elbow", 5),
            }

            for joint_id, (name, color_idx) in tracked_joints.items():
                lm = tracker.get_joint(joint_id)
                if lm and lm.visibility > 0.4:
                    pos = lm.pixel_pos(w, h)
                    color = cycle_color(palette, time_val + color_idx * 0.5, speed=0.3)
                    speed = lm.speed if speed_reactive else 1.0

                    # Depth-aware: closer = brighter + thicker trails
                    if depth is not None:
                        joint_depth = get_depth_at_point(depth, pos[0], pos[1])
                        if joint_depth > 0:
                            brightness = volumetric.depth_to_brightness(
                                joint_depth, min_bright=0.4, max_bright=1.0)
                            color = tuple(int(c * brightness) for c in color)
                            speed *= volumetric.depth_to_scale(
                                joint_depth, min_scale=0.7, max_scale=1.8)

                    trail.add_point(name, pos, color=color, speed=speed)

            # Spinning detection
            is_spin, hand = tracker.is_spinning()
            if is_spin:
                spiral_active = True
                joint_id = 15 if hand == 'left' else 16
                lm = tracker.get_joint(joint_id)
                if lm:
                    cx, cy = lm.pixel_pos(w, h)
                    for i in range(8):
                        angle = spiral_angle + i * math.pi / 4
                        radius = 30 + i * 8
                        px = int(cx + math.cos(angle) * radius)
                        py = int(cy + math.sin(angle) * radius)
                        color = cycle_color(palette, time_val + i * 0.2)
                        cv2.circle(canvas, (px, py), 3, color, -1)
                    spiral_angle += 0.15
            else:
                spiral_active = False

            # Toss detection
            is_toss, hand = tracker.is_tossing()
            if is_toss:
                joint_id = 15 if hand == 'left' else 16
                lm = tracker.get_joint(joint_id)
                if lm:
                    px, py = lm.pixel_pos(w, h)
                    for i in range(20):
                        y_offset = int(i * 15)
                        color = cycle_color(palette, time_val + i * 0.1)
                        size = max(1, 6 - i // 4)
                        cv2.circle(canvas, (px + np.random.randint(-5, 5),
                                            py - y_offset), size, color, -1)

        # Draw trails onto canvas
        trail.draw(canvas)

        # Compose display
        if black_bg:
            display = canvas.copy()
        else:
            if has_depth:
                fogged = volumetric.create_depth_fog(
                    rgb, depth, fog_color=(15, 5, 25), fog_strength=0.3)
                display = np.maximum(fogged, canvas)
            else:
                display = np.maximum(rgb, canvas)

        # UI overlay
        depth_str = " | DEPTH 3D" if has_depth else ""
        cv2.putText(display, f"Theme: {palette_name}{depth_str}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

        if spiral_active:
            cv2.putText(display, "SPINNING!", (w // 2 - 80, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2, cv2.LINE_AA)

        frame_count += 1
        elapsed = time.time() - fps_time
        if elapsed >= 1.0:
            fps = frame_count / elapsed
            frame_count = 0
            fps_time = time.time()

        cv2.putText(display, f"FPS: {fps:.0f}", (w - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)
        status = "TRACKING" if tracker.detected else "No body"
        cv2.putText(display, status, (w - 120, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
        controls = "[C]lear [S]ave [1-6]Theme [B]ackground [T]hickness [Q]uit"
        cv2.putText(display, controls, (20, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1, cv2.LINE_AA)

        cv2.imshow("Motion Trail Painter", display)

        # Handle input
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            break
        elif key in (ord('c'), ord('C')):
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            trail.clear()
            print("Canvas cleared!")
        elif key in (ord('s'), ord('S')):
            filename = f"trail_painting_{screenshot_count:04d}.png"
            filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
            cv2.imwrite(filepath, canvas)
            screenshot_count += 1
            print(f"Screenshot saved: {filepath}")
        elif key in (ord('b'), ord('B')):
            black_bg = not black_bg
            print(f"Background: {'Black' if black_bg else 'Camera'}")
        elif key in (ord('t'), ord('T')):
            speed_reactive = not speed_reactive
            print(f"Speed-reactive trails: {'ON' if speed_reactive else 'OFF'}")
        elif ord('1') <= key <= ord('6'):
            idx = key - ord('1')
            if idx < len(palette_names):
                palette_name = palette_names[idx]
                print(f"Theme: {palette_name}")
        elif key == ord('+') or key == ord('='):
            trail_length = min(200, trail_length + 10)
            trail.max_length = trail_length
            print(f"Trail length: {trail_length}")
        elif key == ord('-'):
            trail_length = max(10, trail_length - 10)
            trail.max_length = trail_length
            print(f"Trail length: {trail_length}")

    cam.close()
    tracker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
