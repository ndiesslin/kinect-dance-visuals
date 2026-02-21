"""
Kinect V2 / Webcam Camera Abstraction Layer
============================================
Tries to use the Kinect v2 via pylibfreenect2, falls back to a regular webcam.
Provides a unified interface for all downstream projects.

IMPORTANT: pylibfreenect2 is loaded lazily (only when Kinect is requested)
to avoid poisoning OpenCV's display backend on systems where the Kinect
driver conflicts with Qt rendering.
"""

import sys
import os
import platform
import numpy as np
import cv2

IS_LINUX = platform.system() == "Linux"


class CameraSource:
    """
    Unified camera source that abstracts over Kinect v2 and regular webcams.

    Usage:
        cam = CameraSource(prefer_kinect=True, width=640, height=480)
        cam.open()
        while True:
            rgb, depth = cam.get_frame()
            if rgb is None:
                break
            # ... process frames ...
        cam.close()
    """

    def __init__(self, prefer_kinect=True, width=640, height=480, camera_index=0):
        self.prefer_kinect = prefer_kinect
        self.width = width
        self.height = height
        self.camera_index = camera_index

        self._using_kinect = False
        self._cap = None  # OpenCV capture
        self._fn2 = None  # Freenect2 context
        self._device = None
        self._listener = None
        self._registration = None
        self._freenect2_module = None  # Lazy-loaded module

    @property
    def is_kinect(self):
        return self._using_kinect

    @property
    def source_name(self):
        return "Kinect v2" if self._using_kinect else f"Webcam (index {self.camera_index})"

    def _load_freenect2(self):
        """Lazy-load pylibfreenect2 to avoid polluting the process."""
        if self._freenect2_module is not None:
            return True

        # Set library path first
        lib_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "third_party", "libfreenect2", "install", "lib"
        )
        if os.path.isdir(lib_dir):
            existing = os.environ.get("LD_LIBRARY_PATH", "")
            if lib_dir not in existing:
                os.environ["LD_LIBRARY_PATH"] = lib_dir + (":" + existing if existing else "")
                import ctypes
                try:
                    ctypes.CDLL(os.path.join(lib_dir, "libfreenect2.so"))
                except OSError:
                    pass

        try:
            import pylibfreenect2
            self._freenect2_module = pylibfreenect2
            return True
        except ImportError as e:
            print(f"[CameraSource] pylibfreenect2 not available: {e}")
            return False
        except Exception as e:
            print(f"[CameraSource] pylibfreenect2 error: {e}")
            return False

    def open(self):
        """Open the camera source. Returns True on success."""
        if self.prefer_kinect:
            if self._load_freenect2():
                try:
                    return self._open_kinect()
                except Exception as e:
                    print(f"[CameraSource] Kinect v2 failed: {e}")
                    print("[CameraSource] Falling back to webcam...")
            else:
                print("[CameraSource] Kinect driver not available, using webcam...")

        return self._open_webcam()

    def _open_kinect(self):
        """Attempt to open the Kinect v2."""
        fn2 = self._freenect2_module

        logger = fn2.createConsoleLogger(fn2.LoggerLevel.Warning)
        fn2.setGlobalLogger(logger)

        self._fn2 = fn2.Freenect2()
        num_devices = self._fn2.enumerateDevices()
        if num_devices == 0:
            raise RuntimeError("No Kinect v2 devices found")

        serial = self._fn2.getDeviceSerialNumber(0)
        self._device = self._fn2.openDevice(serial)

        self._listener = fn2.SyncMultiFrameListener(
            fn2.FrameType.Color | fn2.FrameType.Depth | fn2.FrameType.Ir
        )
        self._device.setColorFrameListener(self._listener)
        self._device.setIrAndDepthFrameListener(self._listener)
        self._device.start()

        self._registration = fn2.Registration(
            self._device.getIrCameraParams(),
            self._device.getColorCameraParams()
        )

        self._using_kinect = True
        print(f"[CameraSource] Kinect v2 opened (serial: {serial})")
        return True

    def _open_webcam(self):
        """Open a regular webcam via OpenCV."""
        self._cap = cv2.VideoCapture(self.camera_index)
        if not self._cap.isOpened():
            print(f"[CameraSource] Could not open webcam at index {self.camera_index}")
            return False

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._using_kinect = False
        print(f"[CameraSource] Webcam opened at {actual_w}x{actual_h}")
        return True

    def get_frame(self):
        """
        Grab the next frame.

        Returns:
            (rgb, depth) — rgb is a BGR numpy array (H, W, 3),
                           depth is a float32 numpy array (H, W) in mm, or None.
        """
        if self._using_kinect:
            return self._get_kinect_frame()
        else:
            return self._get_webcam_frame()

    def _get_kinect_frame(self):
        fn2 = self._freenect2_module
        frames = self._listener.waitForNewFrame()
        color = frames[fn2.FrameType.Color]
        depth = frames[fn2.FrameType.Depth]

        # Color is BGRX, 1920x1080
        rgb = color.asarray(np.uint8)[:, :, :3].copy()
        rgb = cv2.resize(rgb, (self.width, self.height))

        # Depth is float32, 512x424, values in mm
        depth_arr = depth.asarray(np.float32).copy()
        depth_arr = cv2.resize(depth_arr, (self.width, self.height))

        self._listener.release(frames)
        return rgb, depth_arr

    def _get_webcam_frame(self):
        ret, frame = self._cap.read()
        if not ret:
            return None, None
        frame = cv2.resize(frame, (self.width, self.height))
        return frame, None

    def close(self):
        """Release all resources."""
        if self._using_kinect and self._device is not None:
            self._device.stop()
            self._device.close()
            self._device = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *args):
        self.close()
