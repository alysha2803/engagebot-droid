"""
Finds every student in a frame and measures their posture and face.

MediaPipe Face Mesh on the whole frame only finds large, close faces. In wide
classroom shots it missed most of the students facing the camera. So this looks
for people first (YOLOv8-Pose), then zooms in on each head and runs Face Mesh
on that enlarged crop.

A student whose face can't be read (far away, head on the desk, turned away) is
still returned, with their body keypoints and landmarks=None.

Used by both the live session and the video tests, so what is tested is what runs.
"""
import os
import queue
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from body_cues import (
    L_EAR, L_ELBOW, L_EYE, L_SHOULDER, L_WRIST, MIN_KP_CONF, NOSE, R_EAR, R_ELBOW, R_EYE, R_SHOULDER, R_WRIST,
)
from droid import _LEFT_EYE, _RIGHT_EYE, _ear, _head_pose, _mar

HERE = os.path.dirname(os.path.abspath(__file__))
POSE_WEIGHTS = os.path.join(HERE, "yolov8n-pose.pt")
PHONE_WEIGHTS = os.path.join(HERE, "yolov8n.pt")
PHONE_CONF = 0.35
PERSON_CONF = float(os.getenv("PERSON_CONF", "0.35"))
FACE_CROP_SIZE = 256        # Face Mesh misses small faces, so head crops are enlarged to this
NOT_THEIR_FACE = 0.4        # own faces sit within 0.2 face widths of the head points, a neighbour's 0.6 or more
FACE_READERS = 4            # faces read at the same time
PHONE_CHECKS = 3            # per picture at most: each takes about 0.08 s, too slow for a full class at once
MIN_HEAD_PIXELS = 12        # smaller heads hold nothing worth enlarging

Point = namedtuple("Point", "x y z")     # same fields as a MediaPipe landmark

# (left, right) pairs that swap when a picture is mirrored
_PAIRS = [(L_EYE, R_EYE), (L_EAR, R_EAR), (L_SHOULDER, R_SHOULDER), (L_ELBOW, R_ELBOW), (L_WRIST, R_WRIST)]
_FEATURE_POINTS = [NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST]


@dataclass
class Student:
    box: tuple                          # person box in pixels (x0, y0, x1, y1)
    keypoints: np.ndarray               # (17, 3): x, y, confidence
    landmarks: Optional[list] = None    # 478 face points as fractions of the whole frame
    pitch: Optional[float] = None       # degrees, positive = looking down
    yaw: Optional[float] = None         # degrees, 0 = facing the camera
    ear: Optional[float] = None         # eye opening
    mar: Optional[float] = None         # mouth opening
    direction: Optional[float] = None   # best guess of yaw: from the face, else from the keypoints
    face_box: Optional[tuple] = None    # face box in pixels, or None
    features: np.ndarray = field(default=None, repr=False)
    phone: Optional[bool] = None        # phone in hand; None = not checked in this frame

    @property
    def readable(self):
        """False when so little of them shows that any answer would be a guess."""
        k = self.keypoints[:, 2]
        return (k[:5] >= MIN_KP_CONF).sum() >= 2 or min(k[L_SHOULDER], k[R_SHOULDER]) >= 0.5


def _head_crop(kps, w, h):
    """Square around the head as (x0, y0, x1, y1), or None if no head is visible."""
    head = kps[:5][kps[:5, 2] >= MIN_KP_CONF]
    if len(head) < 2:
        return None
    cx, cy = head[:, 0].mean(), head[:, 1].mean()
    size = max(np.ptp(head[:, 0]), np.ptp(head[:, 1]), 8.0)
    if min(kps[L_SHOULDER, 2], kps[R_SHOULDER, 2]) >= MIN_KP_CONF:
        size = max(size, 0.45 * float(np.hypot(*(kps[L_SHOULDER, :2] - kps[R_SHOULDER, :2]))))
    half = 1.75 * size
    x0, y0, x1, y1 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(w, cx + half)), int(min(h, cy + half))
    return (x0, y0, x1, y1) if min(x1 - x0, y1 - y0) >= MIN_HEAD_PIXELS else None


def body_frame(kps, box):
    """(centre of the shoulders, shoulder width) -- the yardstick that makes
    measurements the same for near and far students."""
    if min(kps[L_SHOULDER, 2], kps[R_SHOULDER, 2]) >= MIN_KP_CONF:
        centre = (kps[L_SHOULDER, :2] + kps[R_SHOULDER, :2]) / 2
        width = float(np.hypot(*(kps[L_SHOULDER, :2] - kps[R_SHOULDER, :2])))
        # Turned sideways, the shoulders overlap and the width collapses.
        return centre, max(width, 0.35 * (box[2] - box[0]), 1.0)
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]), max(0.7 * (box[2] - box[0]), 1.0)


# Weights fitted on the posture dataset, where both the face and the keypoints
# could be read. On people left out of the fit it was within 3-6 degrees of the
# face reading on average.
_DIRECTION_WEIGHTS = np.array([-32.5, -45.3, 12.8, 19.8, -33.7])


def direction_from_keypoints(kps):
    """Head yaw in degrees from the nose, eyes and ears, for faces too small or
    blurred for Face Mesh. None if not enough of the head shows."""
    seen = kps[:5, 2] >= MIN_KP_CONF
    if not seen[NOSE] or not seen[1:3].any() or not seen[3:5].any():
        return None
    x, y = kps[:5, 0], kps[:5, 1]
    size = max(np.ptp(x[seen]), np.ptp(y[seen]))
    if size < 3:
        return None
    nose, eyes, ears = x[0], x[1:3][seen[1:3]].mean(), x[3:5][seen[3:5]].mean()
    measured = [(nose - ears) / size, (eyes - ears) / size, (nose - eyes) / size,
                kps[L_EAR, 2] - kps[R_EAR, 2], float(seen[3]) - float(seen[4])]
    return float(np.clip(_DIRECTION_WEIGHTS @ measured, -90, 90))


def make_features(kps, box, pitch=None, yaw=None, ear=None, mar=None):
    """Numbers the posture model learns from. No pixels, so clothes, skin and
    background can't influence it."""
    centre, width = body_frame(kps, box)
    out = []
    for i in _FEATURE_POINTS:
        seen = kps[i, 2] >= MIN_KP_CONF
        dx, dy = (kps[i, :2] - centre) / width if seen else (0.0, 0.0)
        out += [np.clip(dx, -3, 3), np.clip(dy, -3, 3), float(kps[i, 2])]
    l_sh, r_sh = kps[L_SHOULDER], kps[R_SHOULDER]
    out += [float(l_sh[2]), float(r_sh[2]), np.clip((l_sh[0] - r_sh[0]) / width, -1.5, 1.5),
            np.clip((l_sh[1] - r_sh[1]) / width, -1.5, 1.5)]
    face = pitch is not None
    out += [float(face), np.clip(pitch / 45, -2, 2) if face else 0.0, np.clip(yaw / 45, -2, 2) if face else 0.0,
            np.clip(abs(yaw) / 45, 0, 2) if face else 0.0, ear if face else 0.0, min(mar, 1.0) if face else 0.0]
    return np.array(out, dtype=np.float32)


def mirror(kps, width):
    """The keypoints as they would be in a mirrored picture."""
    out = kps.copy()
    out[:, 0] = width - out[:, 0]
    for a, b in _PAIRS:
        out[[a, b]] = out[[b, a]]
    return out


class PhoneTurns:
    """Whose turn it is for the phone check. Checking everyone at once made the live picture stall."""

    def __init__(self):
        self._checked = {}      # track id -> when

    def pick(self, now, tracks, students):
        """The students to check in this frame: a few at a time, each about once a second."""
        self._checked = {k: v for k, v in self._checked.items() if now - v < 10}
        due = [(self._checked.get(k.id, -1e9), i) for i, k in enumerate(tracks) if now - self._checked.get(k.id, -1e9) >= 1.0]
        turn = [i for _, i in sorted(due)[:min(PHONE_CHECKS, -(-len(students) // 5))]]
        self._checked.update({tracks[i].id: now for i in turn})
        return [students[i] for i in turn]


class StudentReader:
    def __init__(self, person_conf=PERSON_CONF, image_size=640, weights=POSE_WEIGHTS):
        from ultralytics import YOLO
        self._pose = YOLO(weights)
        self._objects = None        # loaded the first time phones are looked for
        self._conf, self._size = person_conf, image_size
        self._meshes = queue.SimpleQueue()      # Face Mesh can't be shared between threads, so each takes one
        for _ in range(FACE_READERS):
            self._meshes.put(mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5))
        self._pool = ThreadPoolExecutor(FACE_READERS)

    def close(self):
        self._pool.shutdown()
        while not self._meshes.empty():
            self._meshes.get().close()

    def _find_face(self, crop):
        mesh = self._meshes.get()
        try:
            return mesh.process(crop).multi_face_landmarks
        finally:
            self._meshes.put(mesh)

    def warm_up(self, frame):
        """The first picture takes several seconds, so do that before a lesson starts."""
        from ultralytics import YOLO
        self._objects = self._objects or YOLO(PHONE_WEIGHTS)
        for _ in range(2):
            self.read(frame)
            self._objects(np.zeros((416, 416, 3), np.uint8), verbose=False, imgsz=416)

    def read(self, frame):
        """All students in a BGR frame."""
        h, w = frame.shape[:2]
        found = self._pose(frame, verbose=False, conf=self._conf, imgsz=self._size)[0]
        if found.keypoints is None or not len(found.boxes):
            return []
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        students = [Student(tuple(int(v) for v in box), kps)
                    for kps, box in zip(found.keypoints.data.cpu().numpy(), found.boxes.xyxy.cpu().numpy())]
        list(self._pool.map(lambda s: self._read_face(s, rgb, w, h), students))
        for s in students:
            kps = s.keypoints
            s.direction = s.yaw if s.yaw is not None else direction_from_keypoints(kps)
            s.features = make_features(kps, s.box, s.pitch, s.yaw, s.ear, s.mar)
        return students

    def check_phones(self, frame, students):
        """Sets `phone` on each student. Slower than read(), so once a second is enough."""
        if self._objects is None:
            from ultralytics import YOLO
            self._objects = YOLO(PHONE_WEIGHTS)
        for s in students:
            x0, y0, x1, y1 = (max(0, v) for v in s.box)
            part = frame[y0:y1, x0:x1]
            if not part.size:
                continue
            # Always the same square shape: with a new shape each time the model spends 0.4 s preparing itself
            side = max(part.shape[:2])
            part = cv2.copyMakeBorder(part, 0, side - part.shape[0], 0, side - part.shape[1], cv2.BORDER_CONSTANT, value=(114, 114, 114))
            boxes = self._objects(part, verbose=False, conf=PHONE_CONF, classes=[67], imgsz=416)[0].boxes    # 67 = cell phone
            hands = [s.keypoints[i, :2] for i in (L_WRIST, R_WRIST) if s.keypoints[i, 2] >= MIN_KP_CONF]
            reach = 0.6 * body_frame(s.keypoints, s.box)[1]
            s.phone = any(not hands or min(np.hypot(x0 + (a + c) / 2 - hx, y0 + (b + d) / 2 - hy) for hx, hy in hands) <= reach
                          for a, b, c, d in boxes.xyxy.cpu().numpy())        # near a hand, not just lying on the desk

    def _read_face(self, s, rgb, w, h):
        area = _head_crop(s.keypoints, w, h)
        if area is None:
            return
        x0, y0, x1, y1 = area
        crop = rgb[y0:y1, x0:x1]
        scale = FACE_CROP_SIZE / min(crop.shape[:2])
        if scale > 1:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        faces = self._find_face(np.ascontiguousarray(crop))
        if not faces:
            return
        cw, ch = x1 - x0, y1 - y0
        lm = [Point((x0 + p.x * cw) / w, (y0 + p.y * ch) / h, p.z * cw / w) for p in faces[0].landmark]
        xs, ys = [p.x * w for p in lm], [p.y * h for p in lm]
        # In a full room the crop can hold a neighbour's face too: make sure it's this student's
        head = s.keypoints[:5][s.keypoints[:5, 2] >= MIN_KP_CONF][:, :2].mean(0)
        middle = np.array([(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2])
        if np.hypot(*(middle - head)) > NOT_THEIR_FACE * (max(xs) - min(xs)):
            return
        px, py = 0.15 * (max(xs) - min(xs)), 0.15 * (max(ys) - min(ys))
        s.landmarks = lm
        s.face_box = (int(min(xs) - px), int(min(ys) - py), int(max(xs) + px), int(max(ys) + py))
        s.pitch, s.yaw = _head_pose(lm, w, h)
        s.ear = float((_ear(lm, _LEFT_EYE, w, h) + _ear(lm, _RIGHT_EYE, w, h)) / 2)
        s.mar = float(_mar(lm, w, h))
