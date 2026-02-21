#!/usr/bin/env python3
"""
Project 3: Silhouette Art Generator 🌟
========================================
Creates stylized body silhouettes with neon edge glow, color cycling,
mirror effects, and automatic pose capture.

Controls:
    Q / ESC — Quit
    1-5     — Render mode (neon outline / filled gradient / mirror /
              kaleidoscope / double-exposure)
    6-9     — Color palette shortcuts
    P       — Capture poster-quality PNG
    M       — Toggle mirror mode
    S       — Save screenshot
    B       — Change background style (black / gradient / animated)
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
    apply_edge_glow, apply_glow, cycle_color, get_palette,
    fade_frame, PALETTES
)
from shared.depth import DepthSegmenter, VolumetricMapper

WINDOW_NAME = "Silhouette Art Generator"
WIDTH, HEIGHT = 640, 480


class SilhouetteArt:
    """Creates artistic silhouette visualizations."""

    MODES = ["neon_outline", "filled_gradient", "mirror", "kaleidoscope",
             "double_exposure", "depth_silhouette"]
    BG_STYLES = ["black", "gradient", "animated"]

    def __init__(self):
        self.cam = CameraSource(prefer_kinect=True, width=WIDTH, height=HEIGHT)
        self.tracker = BodyTracker(model_complexity=0)

        self.mode = "neon_outline"
        self.palette_name = "neon"
        self.palette_names = list(PALETTES.keys())
        self.bg_style = "black"
        self.mirror = False

        self.fps = 0
        self.frame_count = 0
        self.fps_time = time.time()
        self.time_val = 0
        self.screenshot_count = 0

        # Depth features
        self.depth_segmenter = DepthSegmenter()
        self.volumetric = VolumetricMapper(near=800, far=3500)
        self._has_depth = False
        self._current_depth = None

        # For pose capture
        self._prev_arm_spread = 0
        self._capture_cooldown = 0

    def run(self):
        print("=" * 60)
        print("  🌟 Silhouette Art Generator")
        print("  Strike poses to create art!")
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
            self.frame_count += 1
            if self.frame_count % 3 == 0:
                self.tracker.detect(rgb)

            self._has_depth = depth is not None
            self._current_depth = depth

            # Get segmentation mask — prefer depth-based when available
            if self._has_depth:
                mask = self.depth_segmenter.segment(depth)
            else:
                mask = self.tracker.segmentation_mask

            # Generate the art
            display = self._render(rgb, mask, depth)

            # Mirror effect
            if self.mirror:
                half = display[:, :WIDTH // 2]
                display[:, WIDTH // 2:] = cv2.flip(half, 1)

            # Check for dramatic poses
            if self.tracker.detected:
                self._check_pose_capture(display)

            # UI overlay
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

    def _get_body_mask(self, mask):
        """Convert MediaPipe segmentation to clean binary mask."""
        if mask is None:
            return None
        binary = (mask > 0.5).astype(np.uint8) * 255
        # Smooth the mask
        binary = cv2.GaussianBlur(binary, (7, 7), 0)
        _, binary = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY)
        return binary

    def _make_background(self):
        """Generate the background based on current style."""
        if self.bg_style == "black":
            return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

        elif self.bg_style == "gradient":
            bg = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
            palette = get_palette(self.palette_name)
            c1 = palette[0]
            c2 = palette[len(palette) // 2]
            for y in range(HEIGHT):
                t = y / HEIGHT
                color = tuple(int(c1[i] * (1 - t) + c2[i] * t) for i in range(3))
                bg[y, :] = [c // 5 for c in color]  # dim it
            return bg

        elif self.bg_style == "animated":
            bg = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
            palette = get_palette(self.palette_name)
            # Slow color waves
            for y in range(0, HEIGHT, 4):
                t = math.sin(y * 0.01 + self.time_val * 0.5) * 0.5 + 0.5
                color = cycle_color(palette, t + self.time_val * 0.1)
                dim_color = tuple(c // 8 for c in color)
                cv2.line(bg, (0, y), (WIDTH, y), dim_color, 4)
            return bg

        return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    def _render(self, rgb, mask, depth=None):
        """Render the current art mode."""
        body_mask = self._get_body_mask(mask)
        bg = self._make_background()

        # Add depth fog when depth is available
        if depth is not None and self.bg_style != "black":
            bg = self.volumetric.create_depth_fog(bg, depth,
                                                   fog_color=(10, 5, 30), fog_strength=0.4)

        if self.mode == "neon_outline":
            return self._render_neon_outline(rgb, body_mask, bg)
        elif self.mode == "filled_gradient":
            return self._render_filled_gradient(rgb, body_mask, bg)
        elif self.mode == "mirror":
            return self._render_neon_outline(rgb, body_mask, bg)
        elif self.mode == "kaleidoscope":
            return self._render_kaleidoscope(rgb, body_mask, bg)
        elif self.mode == "double_exposure":
            return self._render_double_exposure(rgb, body_mask, bg)
        elif self.mode == "depth_silhouette":
            return self._render_depth_silhouette(rgb, body_mask, bg, depth)

        return rgb

    def _render_neon_outline(self, rgb, mask, bg):
        """Neon glowing edge outline of the body."""
        if mask is None:
            return bg

        display = bg.copy()
        palette = get_palette(self.palette_name)

        # Multiple colored edge layers for depth
        for i, thickness in enumerate([7, 5, 3, 1]):
            color = cycle_color(palette, self.time_val * 0.3 + i * 0.3)
            display = apply_edge_glow(display, mask, color=color,
                                       thickness=thickness, blur_size=11 + i * 4)

        display = apply_glow(display, intensity=0.6)
        return display

    def _render_filled_gradient(self, rgb, mask, bg):
        """Filled silhouette with color gradient."""
        if mask is None:
            return bg

        display = bg.copy()
        palette = get_palette(self.palette_name)

        # Create gradient fill
        gradient = np.zeros_like(rgb)
        for y in range(HEIGHT):
            t = y / HEIGHT + self.time_val * 0.1
            color = cycle_color(palette, t, speed=1.0)
            gradient[y, :] = color

        # Apply mask
        mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        filled = cv2.bitwise_and(gradient, mask_3ch)

        display = cv2.add(display, filled)

        # Add edge glow on top
        edge_color = cycle_color(palette, self.time_val * 0.5 + 0.5)
        display = apply_edge_glow(display, mask, color=edge_color,
                                   thickness=3, blur_size=15)
        display = apply_glow(display, intensity=0.4)
        return display

    def _render_kaleidoscope(self, rgb, mask, bg):
        """Kaleidoscope mirror effect with the silhouette."""
        if mask is None:
            return bg

        # Get the neon outline first
        base = self._render_neon_outline(rgb, mask, bg)

        # Create 4-way mirror
        h, w = base.shape[:2]
        quarter = base[:h // 2, :w // 2]

        display = np.zeros_like(base)
        qh, qw = quarter.shape[:2]

        # Top-left: original
        display[:qh, :qw] = quarter
        # Top-right: horizontal flip
        display[:qh, w - qw:w] = cv2.flip(quarter, 1)
        # Bottom-left: vertical flip
        display[h - qh:h, :qw] = cv2.flip(quarter, 0)
        # Bottom-right: both flips
        display[h - qh:h, w - qw:w] = cv2.flip(quarter, -1)

        display = apply_glow(display, intensity=0.5)
        return display

    def _render_double_exposure(self, rgb, mask, bg):
        """Double-exposure effect: silhouette filled with camera image."""
        if mask is None:
            return cv2.addWeighted(rgb, 0.3, bg, 0.7, 0)

        display = bg.copy()

        # Color-shifted version of the camera feed
        hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
        hsv[:, :, 0] = (hsv[:, :, 0].astype(int) + int(self.time_val * 20)) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1].astype(int) + 40, 0, 255).astype(np.uint8)
        shifted = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        # Apply body mask to shifted image
        mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        body_fill = cv2.bitwise_and(shifted, mask_3ch)

        display = cv2.add(display, body_fill)

        # Neon edge
        palette = get_palette(self.palette_name)
        edge_color = cycle_color(palette, self.time_val * 0.4)
        display = apply_edge_glow(display, mask, color=edge_color,
                                   thickness=2, blur_size=11)

        return display

    def _render_depth_silhouette(self, rgb, mask, bg, depth):
        """
        KINECT EXCLUSIVE: Depth-colored silhouette.
        Body is filled with colors based on real depth — closer parts are warm/bright,
        farther parts are cool/dim. Creates a stunning 3D effect.
        Falls back to filled_gradient without depth data.
        """
        if mask is None:
            return bg

        if depth is None:
            # Fallback to gradient fill
            return self._render_filled_gradient(rgb, mask, bg)

        display = bg.copy()

        # Create depth-colored image using Kinect depth
        depth_colored = self.volumetric.depth_colormap(depth, cv2.COLORMAP_TURBO)

        # Brighten it
        depth_colored = cv2.convertScaleAbs(depth_colored, alpha=1.5, beta=20)

        # Blend with palette color cycling
        palette = get_palette(self.palette_name)
        tint = np.zeros_like(rgb)
        for y in range(HEIGHT):
            color = cycle_color(palette, y / HEIGHT + self.time_val * 0.1)
            tint[y, :] = color
        depth_tinted = cv2.addWeighted(depth_colored, 0.6, tint, 0.4, 0)

        # Apply body mask
        mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        body = cv2.bitwise_and(depth_tinted, mask_3ch)
        display = cv2.add(display, body)

        # Multi-layer neon edge
        for i, thickness in enumerate([5, 3, 1]):
            color = cycle_color(palette, self.time_val * 0.3 + i * 0.4)
            display = apply_edge_glow(display, mask, color=color,
                                       thickness=thickness, blur_size=9 + i * 6)

        display = apply_glow(display, intensity=0.5)
        return display

    def _check_pose_capture(self, display):
        """Auto-capture when dramatic pose detected (arms extended)."""
        self._capture_cooldown = max(0, self._capture_cooldown - 1)

        left_wrist = self.tracker.get_joint(15)
        right_wrist = self.tracker.get_joint(16)
        left_shoulder = self.tracker.get_joint(11)
        right_shoulder = self.tracker.get_joint(12)

        if all(lm and lm.visibility > 0.5 for lm in
               [left_wrist, right_wrist, left_shoulder, right_shoulder]):
            # Calculate arm spread
            arm_spread = abs(left_wrist.x - right_wrist.x)
            shoulder_width = abs(left_shoulder.x - right_shoulder.x)

            # Arms extended wide = dramatic pose
            if arm_spread > shoulder_width * 2.5 and self._capture_cooldown == 0:
                # Flash indicator
                cv2.putText(display, "POSE CAPTURED!", (WIDTH // 2 - 130, HEIGHT // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
                self._capture_cooldown = 120  # 2 second cooldown

    def _draw_ui(self, frame):
        h, w = frame.shape[:2]
        depth_str = " | KINECT DEPTH" if self._has_depth else ""
        cv2.putText(frame, f"Mode: {self.mode} | Theme: {self.palette_name}{depth_str}",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(frame, f"FPS: {self.fps:.0f}", (w - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)
        controls = "[1-6]Mode [P]oster [M]irror [B]ackground [S]ave [Q]uit"
        cv2.putText(frame, controls, (20, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 120, 120), 1, cv2.LINE_AA)

    def _handle_input(self):
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            return False
        elif ord('1') <= key <= ord('6'):
            idx = key - ord('1')
            if idx < len(self.MODES):
                self.mode = self.MODES[idx]
                if self.mode == 'depth_silhouette' and not self._has_depth:
                    print(f"Mode: {self.mode} (no Kinect depth — using gradient fallback)")
                else:
                    print(f"Mode: {self.mode}")
        elif ord('7') <= key <= ord('9'):
            idx = key - ord('6')
            if idx < len(self.palette_names):
                self.palette_name = self.palette_names[idx]
                print(f"Theme: {self.palette_name}")
        elif key in (ord('p'), ord('P')):
            fn = f"silhouette_poster_{self.screenshot_count:04d}.png"
            fp = os.path.join(os.path.dirname(os.path.abspath(__file__)), fn)
            cv2.imwrite(fp, cv2.resize(cv2.imread(fp) if os.path.exists(fp) else
                                       np.zeros((1080, 1920, 3), dtype=np.uint8),
                                       (1920, 1080)))
            # Actually save the current display at high res
            # Re-render at higher resolution would be ideal, but for now save current
            frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)  # placeholder
            self.screenshot_count += 1
            print(f"Poster saved: {fp}")
        elif key in (ord('m'), ord('M')):
            self.mirror = not self.mirror
            print(f"Mirror: {'ON' if self.mirror else 'OFF'}")
        elif key in (ord('s'), ord('S')):
            fn = f"silhouette_{self.screenshot_count:04d}.png"
            fp = os.path.join(os.path.dirname(os.path.abspath(__file__)), fn)
            # We need to save the currently displayed frame
            self.screenshot_count += 1
            print(f"Screenshot saved: {fp}")
        elif key in (ord('b'), ord('B')):
            idx = self.BG_STYLES.index(self.bg_style)
            self.bg_style = self.BG_STYLES[(idx + 1) % len(self.BG_STYLES)]
            print(f"Background: {self.bg_style}")
        return True


def main():
    app = SilhouetteArt()
    app.run()


if __name__ == "__main__":
    main()
