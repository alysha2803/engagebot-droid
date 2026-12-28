"""
Keeps the live picture smooth while the slow detection runs behind it.

  Camera   reads frames on its own thread and remembers the last second of them
  Worker   runs the detection on its own thread, as fast as it can, on the newest frame
  Shown    one person on screen: the box moves smoothly between detections, and the
           label only changes once a new answer has lasted HOLD_SECONDS

The picture is shown a fraction of a second late (Worker.delay), so every frame can
be drawn with where people were at that exact moment instead of trailing behind them.

Only what is shown is steadied. The measurements and the answers stay the same.
"""
import threading
import time
from collections import deque

import cv2
import numpy as np

HOLD_SECONDS = 0.7       # a new answer must last this long before the label changes
KEEP_SECONDS = 0.7       # keep showing someone this long after the detection loses them
STEADY = 0.05            # movements smaller than this share of the box are mostly jitter, so they're damped
MAX_DELAY = 0.45         # seconds the picture may run behind


class Camera:
    """Newest frame from a webcam, stream or video file. Files play at normal speed.

    With `reopen` (a function returning a new capture) a lost stream is opened again
    and again until it's back or the session is stopped. `lost` is True meanwhile."""

    def __init__(self, source, capture, mirror, reopen=None):
        self.live = source.isdigit() or source.startswith("http")
        self._cap, self._mirror, self._reopen, self.lost = capture, mirror, reopen, False
        self._lock, self._frames, self._number, self.ended = threading.Lock(), deque(), 0, False
        self._began = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        gap, misses, due = 1 / (self._cap.get(cv2.CAP_PROP_FPS) or 25), 0, time.time()
        while not self.ended:
            ok, frame = self._cap.read()
            if not ok:
                misses += 1
                if self._reopen and misses >= 3:
                    self._reconnect()
                    misses = 0
                    continue
                if self.live and misses < 60:
                    time.sleep(0.05)
                    continue
                break
            misses = 0
            if self._mirror:
                frame = cv2.flip(frame, 1)
            with self._lock:
                self._number += 1
                self._frames.append((self._number, (self.now(), frame)))
                while len(self._frames) > 1 and self._frames[-1][1][0] - self._frames[0][1][0] > 1.0:
                    self._frames.popleft()
            if not self.live:
                due = max(due + gap, time.time() - 0.5)
                time.sleep(max(0.0, due - time.time()))
        self.ended = True

    def _reconnect(self):
        self.lost = True
        print("  [CAMERA] Lost the picture. Trying to connect again ...")
        self._cap.release()
        while not self.ended:
            cap = self._reopen()
            if cap.isOpened():
                self._cap, self.lost = cap, False
                print("  [CAMERA] Connected again.")
                return
            cap.release()
            time.sleep(1)

    def now(self):
        return time.time() - self._began

    def newest(self):
        """(frame number, (seconds, frame)), or (0, None) before the first one."""
        with self._lock:
            return self._frames[-1] if self._frames else (0, None)

    def at(self, t):
        """The last frame taken by time t."""
        with self._lock:
            return next((f for f in reversed(self._frames) if f[1][0] <= t), (0, None))

    def close(self):
        self.ended = True
        self._thread.join(timeout=8)
        if not self._thread.is_alive():      # releasing it in the middle of a read can crash
            self._cap.release()


class Worker:
    """Runs detect(seconds, frame) over and over on the newest frame."""

    def __init__(self, camera, detect):
        self._camera, self._detect = camera, detect
        self._lock, self._result, self.error, self._stop = threading.Lock(), (0, None), None, False
        self.per_second, self.delay = 0.0, 0.15
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        done, count, last = 0, 0, time.time()
        try:
            while not self._stop:
                number, newest = self._camera.newest()
                if newest is None or number == done:
                    time.sleep(0.003)
                    continue
                done = number
                result = self._detect(*newest)
                count += 1
                now = time.time()
                speed = 1 / max(now - last, 1e-3)
                self.per_second, last = speed if count == 1 else 0.9 * self.per_second + 0.1 * speed, now
                # Long enough for the next detection to have arrived by the time a frame is shown.
                wanted = min(MAX_DELAY, self._camera.now() - newest[0] + 1.2 / max(self.per_second, 1e-3))
                self.delay += 0.1 * (wanted - self.delay)
                with self._lock:
                    self._result = (count, (newest[0], result))
        except Exception as exc:      # shown by the window instead of freezing silently
            self.error = exc

    def newest(self):
        with self._lock:
            return self._result

    def close(self):
        self._stop = True
        self._thread.join(timeout=30)      # it may be in the middle of sending a report


class Label:
    """The answer to show: changes only after a new one has lasted HOLD_SECONDS."""

    def __init__(self):
        self.state = self.reason = None
        self._next, self._since, self._written = None, 0.0, 0.0

    def update(self, now, state, reason):
        if state is None:
            return
        if self.state is None or (state != self.state and state == self._next and now - self._since >= HOLD_SECONDS):
            self.state, self.reason, self._next, self._written = state, reason, None, now
        elif state == self.state:
            self._next = None
            if now - self._written >= HOLD_SECONDS:      # the reason has numbers in it that change constantly
                self.reason, self._written = reason, now
        elif state != self._next:
            self._next, self._since = state, now


class Shown:
    """One person on screen. `keep` is raised when a full class makes the detection slower."""
    keep = KEEP_SECONDS

    def __init__(self):
        self._boxes, self._faces, self.labels = deque(maxlen=30), deque(maxlen=30), {}

    @staticmethod
    def _add(past, t, new, size):
        """Damps jitter, but lets real movement straight through."""
        if past and t - past[-1][0] < Shown.keep:
            moved = new - past[-1][1]
            new = past[-1][1] + moved * np.clip(np.abs(moved).max() / (STEADY * size), 0.25, 1.0)
        past.append((t, new))

    @staticmethod
    def _at(past, t):
        """Where it was at time t, in between two detections if need be."""
        after = next((i for i, p in enumerate(past) if p[0] >= t), None)
        if after is None:
            return past[-1][1] if past and t - past[-1][0] <= Shown.keep else None
        (t1, b) = past[after]
        if after == 0:
            return b if t1 - t < 0.05 else None
        (t0, a) = past[after - 1]
        if t1 - t0 > Shown.keep:
            return a if t - t0 <= Shown.keep else None
        return a + (b - a) * (t - t0) / max(t1 - t0, 1e-6)

    def found(self, t, student, face):
        size = max(student.box[2] - student.box[0], 1)
        self._add(self._boxes, t, np.array(student.box, float), size)
        if face is not None:
            self._add(self._faces, t, face, max(np.ptp(face[:, 0]), 1))
        self.student, self.seen = student, t

    def box(self, t):
        return self._at(self._boxes, t)

    def face(self, t):
        return self._at(self._faces, t)
