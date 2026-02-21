#!/usr/bin/env python3
"""
Project 0: Kinect V2 / Webcam Test Viewer
==========================================
Verifies camera and body tracking are working.
Displays RGB feed with skeleton overlay, FPS counter, and joint info.

Controls:
    Q / ESC — Quit
    S       — Toggle skeleton drawing
    D       — Toggle depth view (Kinect only)
    F       — Toggle FPS display
"""

import sys
import os
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from shared.kinect import CameraSource
from shared.body_tracker import BodyTracker, HAND_JOINTS, ALL_TRACKED
from shared.depth import DoughDetector, DepthSegmenter, VolumetricMapper, get_body_depth_stats

# ── Window Config ──────────────────────────────────────────────────────────
WINDOW_NAME = "Kinect V2 Dance - Test Viewer"
WIDTH, HEIGHT = 640, 480


def draw_info_panel(frame, cam, tracker, fps, show_fps):
    """Draw an info overlay in the top-left corner."""
    h, w = frame.shape[:2]
    panel_h = 140
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (400, panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    y = 35
    cv2.putText(frame, "KINECT V2 DANCE — TEST VIEWER", (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 200), 1, cv2.LINE_AA)

    y += 25
    cv2.putText(frame, f"Source: {cam.source_name}", (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

    y += 25
    status = "Body DETECTED" if tracker.detected else "No body detected"
    color = (0, 255, 0) if tracker.detected else (0, 0, 255)
    cv2.putText(frame, status, (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    if tracker.detected:
        y += 25
        left_speed, right_speed = tracker.get_hand_speeds()
        cv2.putText(frame, f"Hand speed L:{left_speed:.1f}  R:{right_speed:.1f}", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        # Pizza acrobatics detection
        is_toss, toss_hand = tracker.is_tossing()
        is_spin, spin_hand = tracker.is_spinning()

        if is_toss:
            cv2.putText(frame, f"PIZZA TOSS! ({toss_hand})", (w // 2 - 120, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
        if is_spin:
            cv2.putText(frame, f"SPINNING! ({spin_hand})", (w // 2 - 100, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 255), 2, cv2.LINE_AA)

    if show_fps:
        cv2.putText(frame, f"FPS: {fps:.0f}", (w - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

    # Controls help at bottom
    help_text = "[Q] Quit  [S] Skeleton  [D] Depth  [F] FPS"
    cv2.putText(frame, help_text, (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)

    return frame


def main():
    print("=" * 60)
    print("  Kinect V2 Dance — Test Viewer")
    print("  Verifying camera and body tracking")
    print("=" * 60)

    cam = CameraSource(prefer_kinect=True, width=WIDTH, height=HEIGHT)
    if not cam.open():
        print("ERROR: Could not open any camera!")
        sys.exit(1)

    tracker = BodyTracker(model_complexity=0)
    dough_detector = DoughDetector()
    depth_segmenter = DepthSegmenter()
    volumetric = VolumetricMapper()

    show_skeleton = True
    show_depth = False
    show_fps = True
    fps = 0
    frame_count = 0
    fps_time = time.time()

    print(f"\nCamera: {cam.source_name}")
    print("Press Q to quit\n")

    while True:
        rgb, depth = cam.get_frame()
        if rgb is None:
            break

        # Track body (every 3rd frame for performance)
        if frame_count % 3 == 0:
            landmarks = tracker.detect(rgb)

        # Draw skeleton
        display = rgb.copy()
        if show_skeleton and tracker.detected:
            tracker.draw_skeleton(display)

        # Dough detection with Kinect depth
        if depth is not None:
            body_mask = depth_segmenter.segment(depth)
            dough_blobs = dough_detector.detect(depth, body_mask)
            if dough_blobs:
                dough_detector.draw_detections(display, dough_blobs)

        # Draw info panel
        display = draw_info_panel(display, cam, tracker, fps, show_fps)

        # Show depth if available
        if show_depth and depth is not None:
            depth_colored = volumetric.depth_colormap(depth)
            depth_small = cv2.resize(depth_colored, (320, 180))
            # Picture-in-picture
            display[HEIGHT - 190:HEIGHT - 10, WIDTH - 330:WIDTH - 10] = depth_small

        # Calculate FPS
        frame_count += 1
        elapsed = time.time() - fps_time
        if elapsed >= 1.0:
            fps = frame_count / elapsed
            frame_count = 0
            fps_time = time.time()

        cv2.imshow(WINDOW_NAME, display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            break
        elif key in (ord('s'), ord('S')):
            show_skeleton = not show_skeleton
            print(f"Skeleton: {'ON' if show_skeleton else 'OFF'}")
        elif key in (ord('d'), ord('D')):
            show_depth = not show_depth
            print(f"Depth view: {'ON' if show_depth else 'OFF'}")
        elif key in (ord('f'), ord('F')):
            show_fps = not show_fps

    tracker.close()
    cam.close()
    cv2.destroyAllWindows()
    print("Test viewer closed.")


if __name__ == "__main__":
    main()
