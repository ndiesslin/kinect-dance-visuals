"""
Audio Utilities — Beat Detection & Music Playback
===================================================
Real-time beat detection for rhythm-synced visual effects.
"""

import time
import threading
import numpy as np

try:
    import librosa
    _HAS_LIBROSA = True
except ImportError:
    _HAS_LIBROSA = False

try:
    import sounddevice as sd
    _HAS_SOUNDDEVICE = True
except ImportError:
    _HAS_SOUNDDEVICE = False

try:
    import pygame.mixer as mixer
    _HAS_PYGAME_MIXER = True
except ImportError:
    _HAS_PYGAME_MIXER = False


class BeatDetector:
    """
    Detects beats in an audio file for rhythm-synced effects.

    Can work in two modes:
    1. Pre-analyzed: Load an audio file, detect all beats upfront
    2. Real-time: Capture from microphone and detect beats live

    Usage:
        bd = BeatDetector()
        bd.load_file("music.mp3")
        bd.play()
        while True:
            if bd.is_beat():
                # trigger visual effect
    """

    def __init__(self):
        self._beats = []      # list of beat timestamps in seconds
        self._bpm = 120.0
        self._start_time = None
        self._beat_index = 0
        self._last_beat_time = 0
        self._beat_threshold = 0.05  # tolerance in seconds
        self._audio_file = None
        self._playing = False

        # Real-time detection state
        self._rt_buffer = []
        self._rt_stream = None
        self._rt_last_onset = 0
        self._rt_beat_flag = False

    @property
    def bpm(self):
        return self._bpm

    @property
    def playing(self):
        return self._playing

    def load_file(self, filepath):
        """
        Load an audio file and pre-compute beat positions.
        Supports MP3, WAV, OGG, FLAC.
        """
        if not _HAS_LIBROSA:
            print("[BeatDetector] librosa not installed — beat detection unavailable")
            return False

        try:
            print(f"[BeatDetector] Analyzing: {filepath}")
            y, sr = librosa.load(filepath, sr=22050)

            # Detect tempo and beats
            tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
            self._beats = librosa.frames_to_time(beat_frames, sr=sr).tolist()

            # Handle tempo being an array
            if hasattr(tempo, '__len__'):
                self._bpm = float(tempo[0]) if len(tempo) > 0 else 120.0
            else:
                self._bpm = float(tempo)

            self._audio_file = filepath
            self._beat_index = 0
            print(f"[BeatDetector] BPM: {self._bpm:.1f}, Beats: {len(self._beats)}")
            return True

        except Exception as e:
            print(f"[BeatDetector] Error loading file: {e}")
            return False

    def play(self):
        """Start playing the loaded audio file."""
        if not self._audio_file:
            print("[BeatDetector] No audio file loaded")
            return

        if _HAS_PYGAME_MIXER:
            try:
                mixer.init()
                mixer.music.load(self._audio_file)
                mixer.music.play()
                self._start_time = time.time()
                self._playing = True
                self._beat_index = 0
                print("[BeatDetector] Playback started")
            except Exception as e:
                print(f"[BeatDetector] Playback error: {e}")
        else:
            print("[BeatDetector] pygame.mixer not available for playback")
            # Still allow beat tracking without audio
            self._start_time = time.time()
            self._playing = True

    def stop(self):
        """Stop playback."""
        if _HAS_PYGAME_MIXER:
            try:
                mixer.music.stop()
            except Exception:
                pass
        self._playing = False
        self._start_time = None

    def is_beat(self):
        """
        Check if the current moment is on a beat.
        Call this each frame — returns True only on the frame closest to a beat.
        """
        if not self._start_time or not self._beats:
            # Fallback: generate beats from BPM
            return self._synthetic_beat()

        elapsed = time.time() - self._start_time

        while (self._beat_index < len(self._beats) and
               self._beats[self._beat_index] < elapsed - self._beat_threshold):
            self._beat_index += 1

        if self._beat_index < len(self._beats):
            beat_time = self._beats[self._beat_index]
            if abs(elapsed - beat_time) < self._beat_threshold:
                if beat_time != self._last_beat_time:
                    self._last_beat_time = beat_time
                    self._beat_index += 1
                    return True

        return False

    def _synthetic_beat(self):
        """Generate synthetic beats from BPM when no audio analysis available."""
        now = time.time()
        beat_interval = 60.0 / self._bpm
        if now - self._rt_last_onset >= beat_interval:
            self._rt_last_onset = now
            return True
        return False

    def beat_intensity(self):
        """
        Get a 0-1 value of how close we are to a beat.
        1.0 = right on the beat, 0.0 = between beats.
        """
        if not self._start_time or not self._beats:
            # Synthetic intensity
            now = time.time()
            beat_interval = 60.0 / self._bpm
            phase = (now % beat_interval) / beat_interval
            return max(0, 1.0 - phase * 4) if phase < 0.25 else 0.0

        elapsed = time.time() - self._start_time

        # Find closest beat
        min_dist = float('inf')
        for bt in self._beats:
            dist = abs(elapsed - bt)
            if dist < min_dist:
                min_dist = dist

        # Map distance to intensity (0-1)
        window = 60.0 / self._bpm * 0.3  # 30% of beat interval
        if min_dist < window:
            return 1.0 - (min_dist / window)
        return 0.0

    def get_elapsed(self):
        """Get elapsed time since playback started."""
        if self._start_time:
            return time.time() - self._start_time
        return 0.0

    def start_mic_detection(self, device=None):
        """
        Start real-time beat detection from microphone input.
        Uses onset detection on live audio.
        """
        if not _HAS_SOUNDDEVICE:
            print("[BeatDetector] sounddevice not installed — mic detection unavailable")
            return False

        def audio_callback(indata, frames, time_info, status):
            # Simple energy-based onset detection
            energy = np.mean(np.abs(indata))
            now = time.time()
            if energy > 0.02 and now - self._rt_last_onset > 0.15:
                self._rt_last_onset = now
                self._rt_beat_flag = True

        try:
            self._rt_stream = sd.InputStream(
                callback=audio_callback,
                channels=1,
                samplerate=22050,
                blocksize=1024,
                device=device
            )
            self._rt_stream.start()
            self._start_time = time.time()
            self._playing = True
            print("[BeatDetector] Microphone detection started")
            return True
        except Exception as e:
            print(f"[BeatDetector] Mic error: {e}")
            return False

    def is_mic_beat(self):
        """Check if a beat was detected from microphone input."""
        if self._rt_beat_flag:
            self._rt_beat_flag = False
            return True
        return False

    def close(self):
        """Clean up resources."""
        self.stop()
        if self._rt_stream:
            self._rt_stream.stop()
            self._rt_stream.close()
            self._rt_stream = None
        if _HAS_PYGAME_MIXER:
            try:
                mixer.quit()
            except Exception:
                pass
