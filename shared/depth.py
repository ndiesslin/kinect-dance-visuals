"""
Depth Utilities — Kinect V2 Depth Processing
==============================================
Depth-based features that leverage the Kinect v2's real depth sensor:
- Depth-based body segmentation (pixel-perfect, works in darkness)
- Flying dough / object detection (depth blobs separating from body)
- Volumetric mapping (distance → visual intensity)
- 3D coordinate helpers
"""

import numpy as np
import cv2


# ============================================================================
# Depth Segmentation (replaces ML segmentation when depth is available)
# ============================================================================

class DepthSegmenter:
    """
    Pixel-perfect body segmentation using real depth data.
    Far superior to ML-based segmentation — works in darkness,
    handles edges cleanly, and has zero latency.

    Usage:
        seg = DepthSegmenter(min_depth=500, max_depth=4000)
        mask = seg.segment(depth_frame)
    """

    def __init__(self, min_depth=400, max_depth=4500, smoothing=3):
        """
        Args:
            min_depth: Minimum depth in mm (ignore anything closer, e.g. noise)
            max_depth: Maximum depth in mm (ignore background beyond this)
            smoothing: Morphological kernel size for cleaning the mask
        """
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.smoothing = smoothing
        self._bg_model = None
        self._bg_samples = 0
        self._bg_learning_frames = 30

    def learn_background(self, depth):
        """
        Learn a static background model from depth frames.
        Call this for ~30 frames while the scene is empty.
        Then any new objects (person, dough) are detected as foreground.
        """
        valid = (depth > self.min_depth) & (depth < self.max_depth)
        if self._bg_model is None:
            self._bg_model = np.where(valid, depth, 0).astype(np.float64)
            self._bg_samples = np.where(valid, 1, 0).astype(np.float64)
        else:
            self._bg_model += np.where(valid, depth, 0)
            self._bg_samples += np.where(valid, 1, 0)

        self._bg_learning_frames -= 1
        if self._bg_learning_frames <= 0:
            # Average
            safe_samples = np.maximum(self._bg_samples, 1)
            self._bg_model = (self._bg_model / safe_samples).astype(np.float32)
            return True
        return False

    @property
    def has_background(self):
        return self._bg_learning_frames <= 0 and self._bg_model is not None

    def segment(self, depth, threshold=150):
        """
        Segment foreground from background using depth.

        Args:
            depth: float32 depth frame in mm (H, W)
            threshold: how many mm closer than background counts as foreground

        Returns:
            Binary mask (uint8, 0 or 255)
        """
        valid = (depth > self.min_depth) & (depth < self.max_depth)

        if self.has_background:
            # Foreground = significantly closer than learned background
            diff = self._bg_model - depth
            foreground = valid & (diff > threshold)
        else:
            # Simple range-based segmentation
            foreground = valid

        mask = (foreground * 255).astype(np.uint8)

        # Clean up with morphology
        if self.smoothing > 1:
            kernel = np.ones((self.smoothing, self.smoothing), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        return mask

    def segment_range(self, depth, near, far):
        """
        Segment a specific depth range (e.g., just the dough zone).

        Args:
            depth: float32 depth frame in mm
            near: near boundary in mm
            far: far boundary in mm

        Returns:
            Binary mask (uint8, 0 or 255)
        """
        valid = (depth > near) & (depth < far)
        mask = (valid * 255).astype(np.uint8)

        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        return mask


# ============================================================================
# Flying Dough Detector
# ============================================================================

class DoughDetector:
    """
    Detects pizza dough flying through the air using depth data.
    Looks for isolated depth blobs that separate from the body.

    Usage:
        detector = DoughDetector()
        blobs = detector.detect(depth_frame, body_mask)
        for blob in blobs:
            print(f"Dough at ({blob.cx}, {blob.cy}), depth={blob.depth}mm")
    """

    def __init__(self, min_blob_area=500, max_blob_area=25000):
        self.min_blob_area = min_blob_area
        self.max_blob_area = max_blob_area
        self._prev_blobs = []
        self._trajectory = []  # list of (cx, cy, depth, time)

    def detect(self, depth, body_mask=None, search_range=(400, 3000)):
        """
        Detect flying objects (dough) in the depth frame.

        Args:
            depth: float32 depth frame in mm
            body_mask: optional binary mask of the body to exclude
            search_range: (near, far) depth range in mm to search

        Returns:
            List of DoughBlob objects
        """
        near, far = search_range

        # Get valid depth range
        valid = (depth > near) & (depth < far)
        mask = (valid * 255).astype(np.uint8)

        # Exclude the body
        if body_mask is not None:
            # Dilate body mask slightly to avoid edge overlap
            kernel = np.ones((15, 15), np.uint8)
            body_expanded = cv2.dilate(body_mask, kernel, iterations=2)
            mask = cv2.bitwise_and(mask, cv2.bitwise_not(body_expanded))

        # Clean and find contours
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)

        blobs = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.min_blob_area <= area <= self.max_blob_area:
                M = cv2.moments(contour)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])

                    # Get average depth of the blob
                    blob_mask = np.zeros_like(mask)
                    cv2.drawContours(blob_mask, [contour], -1, 255, -1)
                    blob_depths = depth[blob_mask > 0]
                    avg_depth = float(np.mean(blob_depths)) if len(blob_depths) > 0 else 0

                    # Circularity check (dough is roughly circular)
                    perimeter = cv2.arcLength(contour, True)
                    circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0

                    blob = DoughBlob(
                        cx=cx, cy=cy,
                        depth=avg_depth,
                        area=area,
                        circularity=circularity,
                        contour=contour
                    )
                    blobs.append(blob)

        # Sort by circularity (most circular = most likely dough)
        blobs.sort(key=lambda b: b.circularity, reverse=True)

        self._prev_blobs = blobs
        return blobs

    def draw_detections(self, frame, blobs, color=(0, 255, 255)):
        """Draw detected dough blobs on a frame."""
        for blob in blobs:
            # Draw contour
            cv2.drawContours(frame, [blob.contour], -1, color, 2)
            # Draw center
            cv2.circle(frame, (blob.cx, blob.cy), 6, (0, 0, 255), -1)
            # Label
            label = f"Dough {blob.depth:.0f}mm ({blob.circularity:.2f})"
            cv2.putText(frame, label, (blob.cx - 50, blob.cy - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return frame


class DoughBlob:
    """Represents a detected dough blob."""
    __slots__ = ['cx', 'cy', 'depth', 'area', 'circularity', 'contour']

    def __init__(self, cx, cy, depth, area, circularity, contour):
        self.cx = cx
        self.cy = cy
        self.depth = depth           # average depth in mm
        self.area = area             # pixel area
        self.circularity = circularity  # 0-1, 1 = perfect circle
        self.contour = contour


# ============================================================================
# Volumetric Mapping
# ============================================================================

class VolumetricMapper:
    """
    Maps depth values to visual properties.
    Closer objects appear larger, brighter, and more saturated.

    Usage:
        mapper = VolumetricMapper(near=800, far=3500)
        scale = mapper.depth_to_scale(depth_mm)     # 0.5 to 2.0
        brightness = mapper.depth_to_brightness(depth_mm)  # 0.3 to 1.0
        color = mapper.depth_to_color(depth_mm, base_color)
    """

    def __init__(self, near=800, far=3500):
        """
        Args:
            near: nearest expected distance in mm (max scale)
            far: farthest expected distance in mm (min scale)
        """
        self.near = near
        self.far = far

    def _normalize(self, depth):
        """Normalize depth to 0-1 range (0 = near, 1 = far)."""
        return np.clip((depth - self.near) / (self.far - self.near), 0, 1)

    def depth_to_scale(self, depth, min_scale=0.5, max_scale=2.5):
        """
        Convert depth to a size scale factor.
        Closer = bigger.
        """
        t = self._normalize(depth)
        return max_scale - t * (max_scale - min_scale)

    def depth_to_brightness(self, depth, min_bright=0.2, max_bright=1.0):
        """
        Convert depth to brightness multiplier.
        Closer = brighter (inverse square approximation).
        """
        t = self._normalize(depth)
        return max_bright - t * (max_bright - min_bright)

    def depth_to_color(self, depth, base_color):
        """
        Modify a color based on depth — closer objects are more vivid,
        farther objects fade toward a dim version.
        """
        brightness = self.depth_to_brightness(depth)
        return tuple(int(c * brightness) for c in base_color)

    def depth_colormap(self, depth_frame, colormap=cv2.COLORMAP_TURBO):
        """
        Create a colored visualization of a depth frame.

        Args:
            depth_frame: float32 depth in mm (H, W)
            colormap: OpenCV colormap

        Returns:
            BGR uint8 image (H, W, 3)
        """
        # Normalize to 0-255
        norm = self._normalize(depth_frame)
        gray = (norm * 255).astype(np.uint8)
        colored = cv2.applyColorMap(gray, colormap)
        # Zero out invalid pixels
        colored[depth_frame < self.near] = 0
        colored[depth_frame > self.far] = 0
        return colored

    def create_depth_fog(self, frame, depth, fog_color=(40, 20, 60), fog_strength=0.7):
        """
        Add atmospheric depth fog — far objects fade into a fog color.

        Args:
            frame: BGR image
            depth: float32 depth frame in mm
            fog_color: color of the fog (BGR)
            fog_strength: maximum fog opacity (0-1)

        Returns:
            Fogged BGR frame
        """
        t = self._normalize(depth)
        fog_alpha = (t * fog_strength).astype(np.float32)

        # Expand to 3 channels
        fog_alpha_3ch = np.stack([fog_alpha] * 3, axis=-1)
        fog = np.full_like(frame, fog_color, dtype=np.float32)

        result = frame.astype(np.float32) * (1 - fog_alpha_3ch) + fog * fog_alpha_3ch
        return np.clip(result, 0, 255).astype(np.uint8)


# ============================================================================
# Depth-aware utilities
# ============================================================================

def depth_to_meters(depth_mm):
    """Convert depth from mm to meters."""
    return depth_mm / 1000.0


def get_depth_at_point(depth, x, y, radius=3):
    """
    Get the average depth value at a pixel position.
    Uses a small neighborhood to avoid noise.

    Args:
        depth: float32 depth frame (H, W)
        x, y: pixel coordinates
        radius: averaging radius

    Returns:
        Depth in mm, or 0 if invalid
    """
    h, w = depth.shape
    x1 = max(0, x - radius)
    x2 = min(w, x + radius + 1)
    y1 = max(0, y - radius)
    y2 = min(h, y + radius + 1)

    patch = depth[y1:y2, x1:x2]
    valid = patch[(patch > 100) & (patch < 6000)]

    if len(valid) > 0:
        return float(np.median(valid))
    return 0.0


def get_body_depth_stats(depth, body_mask):
    """
    Get depth statistics of the body region.

    Returns:
        dict with 'mean', 'min', 'max', 'median' depth in mm, or None.
    """
    if body_mask is None:
        return None

    body_depths = depth[body_mask > 0]
    valid = body_depths[(body_depths > 100) & (body_depths < 6000)]

    if len(valid) < 10:
        return None

    return {
        'mean': float(np.mean(valid)),
        'min': float(np.min(valid)),
        'max': float(np.max(valid)),
        'median': float(np.median(valid)),
    }
