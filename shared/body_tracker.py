"""
Body Tracker — MediaPipe Tasks API Pose Landmarker
====================================================
Provides 33-landmark skeleton detection with velocity tracking.
Designed for real-time dance / pizza acrobatics tracking.

Updated for MediaPipe >= 0.10.31 (Tasks API, replaces deprecated mp.solutions).
"""

import os
import time
import math
import numpy as np
import cv2

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# Model paths (relative to this file)
_MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
_MODEL_LITE = os.path.join(_MODELS_DIR, "pose_landmarker_lite.task")
_MODEL_HEAVY = os.path.join(_MODELS_DIR, "pose_landmarker_heavy.task")
_DEFAULT_MODEL = _MODEL_LITE  # Use lite for better performance


# Key joint indices (MediaPipe Pose landmark IDs)
JOINT_NAMES = {
    0: "nose",
    11: "left_shoulder", 12: "right_shoulder",
    13: "left_elbow", 14: "right_elbow",
    15: "left_wrist", 16: "right_wrist",
    17: "left_pinky", 18: "right_pinky",
    19: "left_index", 20: "right_index",
    23: "left_hip", 24: "right_hip",
    25: "left_knee", 26: "right_knee",
    27: "left_ankle", 28: "right_ankle",
}

# Joints most relevant for pizza acrobatics
HAND_JOINTS = [15, 16, 17, 18, 19, 20]  # wrists + fingertips
ARM_JOINTS = [11, 12, 13, 14, 15, 16]
UPPER_BODY = [0, 11, 12, 13, 14, 15, 16]
ALL_TRACKED = list(JOINT_NAMES.keys())

# Skeleton connections for drawing
SKELETON_CONNECTIONS = [
    (11, 13), (13, 15), (12, 14), (14, 16),  # arms
    (11, 12), (11, 23), (12, 24), (23, 24),  # torso
    (23, 25), (25, 27), (24, 26), (26, 28),  # legs
    (15, 17), (15, 19), (16, 18), (16, 20),  # hands
]


class Landmark:
    """A single body landmark with position, visibility, and velocity."""

    __slots__ = ['x', 'y', 'z', 'visibility', 'vx', 'vy', 'speed', 'name']

    def __init__(self, x=0, y=0, z=0, visibility=0, name=""):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility
        self.vx = 0.0
        self.vy = 0.0
        self.speed = 0.0
        self.name = name

    def pixel_pos(self, width, height):
        """Convert normalized coords to pixel coords."""
        return int(self.x * width), int(self.y * height)

    def as_tuple(self):
        return (self.x, self.y, self.z)


class BodyTracker:
    """
    Real-time body tracking using MediaPipe Pose Landmarker (Tasks API).

    Usage:
        tracker = BodyTracker()
        landmarks = tracker.detect(frame)
        if landmarks:
            for lm in landmarks:
                px, py = lm.pixel_pos(frame_w, frame_h)
    """

    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5,
                 model_complexity=1, history_length=10, model_path=None):
        if model_path is None:
            # model_complexity: 0 or 1 = lite, 2 = heavy
            if model_complexity >= 2 and os.path.exists(_MODEL_HEAVY):
                model_path = _MODEL_HEAVY
            else:
                model_path = _MODEL_LITE

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Pose landmarker model not found at: {model_path}\n"
                f"Download it with:\n"
                f"  wget -O {model_path} "
                f"https://storage.googleapis.com/mediapipe-models/"
                f"pose_landmarker/pose_landmarker_heavy/float16/latest/"
                f"pose_landmarker_heavy.task"
            )

        # Create PoseLandmarker with VIDEO mode for frame-by-frame processing
        base_options = mp_python.BaseOptions(
            model_asset_path=model_path
        )
        options = mp_vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_segmentation_masks=True,
        )
        self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)

        self._history_length = history_length
        self._history = {}   # joint_id -> list of (x, y, timestamp)
        self._landmarks = []
        self._segmentation_mask = None
        self._last_time = time.time()
        self._detected = False
        self._frame_timestamp_ms = 0

    @property
    def detected(self):
        return self._detected

    @property
    def landmarks(self):
        return self._landmarks

    @property
    def segmentation_mask(self):
        """Returns the body segmentation mask (float32 0-1) or None."""
        return self._segmentation_mask

    def detect(self, frame):
        """
        Detect body landmarks in a BGR frame.

        Args:
            frame: BGR numpy array (H, W, 3)

        Returns:
            List of Landmark objects (33 total), or empty list if no body detected.
        """
        now = time.time()
        dt = max(now - self._last_time, 0.001)
        self._last_time = now

        # MediaPipe Tasks expects RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Increment timestamp (must be monotonically increasing for VIDEO mode)
        self._frame_timestamp_ms += int(dt * 1000)

        try:
            results = self._landmarker.detect_for_video(
                mp_image, self._frame_timestamp_ms
            )
        except Exception as e:
            self._detected = False
            return []

        if not results.pose_landmarks or len(results.pose_landmarks) == 0:
            self._detected = False
            return []

        self._detected = True
        h, w = frame.shape[:2]

        # Extract segmentation mask
        if results.segmentation_masks and len(results.segmentation_masks) > 0:
            mask_data = results.segmentation_masks[0].numpy_view()
            self._segmentation_mask = mask_data.copy()
        else:
            self._segmentation_mask = None

        # Build landmark list with velocity (first pose only)
        pose_landmarks = results.pose_landmarks[0]
        self._landmarks = []

        for i, lm in enumerate(pose_landmarks):
            name = JOINT_NAMES.get(i, f"joint_{i}")
            landmark = Landmark(lm.x, lm.y, lm.z, lm.visibility, name)

            # Calculate velocity from history
            if i in self._history and len(self._history[i]) > 0:
                prev_x, prev_y, _ = self._history[i][-1]
                landmark.vx = (lm.x - prev_x) / dt
                landmark.vy = (lm.y - prev_y) / dt
                landmark.speed = math.sqrt(landmark.vx ** 2 + landmark.vy ** 2)

            # Update history
            if i not in self._history:
                self._history[i] = []
            self._history[i].append((lm.x, lm.y, now))
            if len(self._history[i]) > self._history_length:
                self._history[i].pop(0)

            self._landmarks.append(landmark)

        return self._landmarks

    def get_joint(self, joint_id):
        """Get a specific joint's Landmark by its ID."""
        if joint_id < len(self._landmarks):
            return self._landmarks[joint_id]
        return None

    def get_hand_positions(self, width, height):
        """Get left and right wrist pixel positions."""
        left = self.get_joint(15)
        right = self.get_joint(16)
        lpos = left.pixel_pos(width, height) if left and left.visibility > 0.5 else None
        rpos = right.pixel_pos(width, height) if right and right.visibility > 0.5 else None
        return lpos, rpos

    def get_hand_speeds(self):
        """Get speed of left and right wrists (normalized units/sec)."""
        left = self.get_joint(15)
        right = self.get_joint(16)
        ls = left.speed if left else 0
        rs = right.speed if right else 0
        return ls, rs

    def is_tossing(self, threshold=2.0):
        """
        Detect a pizza toss — large upward hand movement.
        Returns (is_tossing, toss_hand) where toss_hand is 'left', 'right', or None.
        """
        left = self.get_joint(15)
        right = self.get_joint(16)

        tossing = False
        hand = None

        if left and left.vy < -threshold and left.speed > threshold:
            tossing = True
            hand = 'left'
        if right and right.vy < -threshold and right.speed > threshold:
            tossing = True
            hand = 'right' if hand is None else 'both'

        return tossing, hand

    def is_spinning(self, threshold=1.5):
        """
        Detect circular hand motion (dough spinning).
        Checks if recent hand positions form a roughly circular path.
        """
        for joint_id in [15, 16]:  # wrists
            if joint_id not in self._history or len(self._history[joint_id]) < 6:
                continue

            pts = self._history[joint_id][-6:]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]

            # Check if there's enough movement
            x_range = max(xs) - min(xs)
            y_range = max(ys) - min(ys)

            if x_range > 0.05 and y_range > 0.05:
                # Check cross products for consistent rotation direction
                cross_sum = 0
                cx, cy = np.mean(xs), np.mean(ys)
                for k in range(len(pts) - 1):
                    dx1, dy1 = pts[k][0] - cx, pts[k][1] - cy
                    dx2, dy2 = pts[k + 1][0] - cx, pts[k + 1][1] - cy
                    cross_sum += dx1 * dy2 - dx2 * dy1

                if abs(cross_sum) > 0.001:
                    return True, 'left' if joint_id == 15 else 'right'

        return False, None

    def get_joint_positions(self, joint_ids, width, height):
        """Get pixel positions for a list of joint IDs."""
        positions = {}
        for jid in joint_ids:
            lm = self.get_joint(jid)
            if lm and lm.visibility > 0.3:
                positions[jid] = lm.pixel_pos(width, height)
        return positions

    def draw_skeleton(self, frame, color=(0, 255, 200), thickness=2, draw_points=True):
        """Draw the detected skeleton on a frame."""
        if not self._detected:
            return frame

        h, w = frame.shape[:2]

        # Draw connections
        for (j1, j2) in SKELETON_CONNECTIONS:
            lm1 = self.get_joint(j1)
            lm2 = self.get_joint(j2)
            if lm1 and lm2 and lm1.visibility > 0.3 and lm2.visibility > 0.3:
                p1 = lm1.pixel_pos(w, h)
                p2 = lm2.pixel_pos(w, h)
                cv2.line(frame, p1, p2, color, thickness)

        # Draw joint points
        if draw_points:
            for jid in ALL_TRACKED:
                lm = self.get_joint(jid)
                if lm and lm.visibility > 0.3:
                    pos = lm.pixel_pos(w, h)
                    # Size based on speed
                    radius = max(4, min(12, int(4 + lm.speed * 3)))
                    cv2.circle(frame, pos, radius, (0, 200, 255), -1)
                    cv2.circle(frame, pos, radius, color, 1)

        return frame

    def close(self):
        """Release MediaPipe resources."""
        self._landmarker.close()
