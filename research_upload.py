"""
Collects the research data Zhang needs during a lesson and uploads it to the
backend (POST /api/emotion/segments), which stores it in EngageBot_Emotion.

One segment = one student over one 30-second window, plus one classroom noise
segment per window when the Pi's mic is available.

Privacy:
  - No names, no ICs: a student is only a random person_id. The link to the
    real student exists only in the app database.
  - No images, video or audio are saved or sent. The clearest face crop of a
    window is held in memory just long enough to read its landmark points.

Nothing here may slow down or crash a lesson: the camera loop only adds
numbers to running totals, and everything slow happens on a background thread.
Segments are written to research_outbox/ before sending and deleted once the
backend has them, so a dropped connection loses nothing; leftovers are sent the
next time a lesson runs.

The droid mirrors its camera image, so everything is un-mirrored here: x runs
left to right as the camera really saw it, and left/right are the student's own.

Off unless RESEARCH_UPLOAD=1, so test runs never reach the research database.
"""
import json
import math
import os
import queue
import threading
import time
import uuid
from datetime import datetime, timezone

import cv2
import httpx
import mediapipe as mp
import numpy as np

from body_cues import L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST, MIN_KP_CONF, NOSE
from droid import PITCH_DOWN, YAW_SIDE

SEGMENT_SECONDS = 30
MIN_SEGMENT_SECONDS = 5     # a shorter leftover at the end of a lesson is dropped
MIN_FACE_FRAMES = 5         # a student glimpsed for less than this has no usable averages
SCHEMA = "v1.0-eb"
LANDMARK_COUNT = 478
UPPER_BODY_POINTS = 11

OUTBOX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "research_outbox")
FINISH_TIMEOUT_SECONDS = 45

HAND_NEAR_FACE_RATIO = 0.6  # wrist within this many shoulder widths of the nose

# Turns an unlabelled face's ID into a stable random-looking person_id, so the
# same unlabelled student keeps the same one across segments and lessons.
_PENDING_NAMESPACE = uuid.UUID("5b0d3c0e-7a55-4c39-9f0a-6c1f0f6f2e11")

# COCO keypoints that swap when a mirrored image is un-mirrored
_MIRRORED_ORDER = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9]


def is_enabled():
    return os.getenv("RESEARCH_UPLOAD", "0").strip().lower() in ("1", "true", "yes", "on")


def fetch_person_ids(api_base, droid_key, class_group, students):
    """{student's database id: anonymous person_id} for one class.
    `students` is the backend's student list for that class."""
    r = httpx.get(f"{api_base}/students/person-ids", params={"classGroup": class_group},
                  headers={"X-Droid-Key": droid_key}, timeout=20)
    r.raise_for_status()
    by_student_id = {p["studentId"]: p["personId"] for p in r.json()}
    return {s["id"]: by_student_id[s["studentId"]] for s in students if s.get("studentId") in by_student_id}


def pending_person_id(pending_id):
    return str(uuid.uuid5(_PENDING_NAMESPACE, pending_id))


def _mean(values):
    return round(float(np.mean(values)), 5) if len(values) else None


def _ratio(count, total):
    return round(count / total, 4) if total else None


def _drop_none(block):
    return {k: v for k, v in block.items() if v is not None}


class _StudentWindow:
    """Running totals for one student over one 30-second window."""

    def __init__(self):
        self.face_frames = 0
        self.pitch, self.yaw = [], []
        self.head_down = self.head_turned = 0
        self.best_face = None            # (quality, crop, face_box, offset)

        self.body_frames = 0
        self.shoulder_width, self.lean_x, self.lean_y = [], [], []
        self.torso_motion, self.fidget = [], []
        self.hand_raised = self.hand_near_face = self.arms_crossed = 0
        self.best_body = None            # (confidence, keypoints, person_box, offset)
        self.last_body = None            # (torso centre, wrists) from the previous frame

    def add_face(self, rgb, bbox, pitch, yaw, offset):
        self.face_frames += 1
        self.pitch.append(pitch)
        self.yaw.append(-yaw)            # un-mirror
        self.head_down += pitch >= PITCH_DOWN
        self.head_turned += abs(yaw) >= YAW_SIDE

        x0, y0, x1, y1 = bbox
        quality = min(x1 - x0, y1 - y0) * max(0.0, 1 - abs(yaw) / 90.0)
        if self.best_face is not None and quality <= self.best_face[0]:
            return
        h, w = rgb.shape[:2]
        pad_x, pad_y = int((x1 - x0) * 0.15), int((y1 - y0) * 0.15)
        x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
        x1, y1 = min(w, x1 + pad_x), min(h, y1 + pad_y)
        if x1 - x0 < 10 or y1 - y0 < 10:
            return
        crop = rgb[y0:y1, x0:x1][:, ::-1].copy()
        self.best_face = (quality, crop, _box(w - x1, y0, x1 - x0, y1 - y0, w, h), offset)

    def add_body(self, keypoints, bbox, posture, frame_size, offset):
        w, h = frame_size
        kps = [_unmirror(keypoints[i], w) for i in _MIRRORED_ORDER]
        self.body_frames += 1
        self.hand_raised += posture == "hand_raised"

        confidence = sum(p[2] for p in kps)
        if self.best_body is None or confidence > self.best_body[0]:
            x0, y0, x1, y1 = [float(v) for v in bbox]
            self.best_body = (confidence, _relative(kps, w - x1, y0, x1 - x0, y1 - y0),
                              _box(w - x1, y0, x1 - x0, y1 - y0, w, h), offset)

        l_sh, r_sh = _point(kps, L_SHOULDER), _point(kps, R_SHOULDER)
        if l_sh is None or r_sh is None:
            self.last_body = None
            return
        width = float(np.linalg.norm(l_sh - r_sh))
        if width < 1:
            self.last_body = None
            return
        torso = (l_sh + r_sh) / 2
        nose, l_wr, r_wr = _point(kps, NOSE), _point(kps, L_WRIST), _point(kps, R_WRIST)

        self.shoulder_width.append(width / w)
        if nose is not None:
            self.lean_x.append((nose[0] - torso[0]) / width)
            self.lean_y.append((torso[1] - nose[1]) / width)
            self.hand_near_face += any(
                p is not None and np.linalg.norm(p - nose) <= HAND_NEAR_FACE_RATIO * width for p in (l_wr, r_wr))
        # Facing the camera, the student's own left wrist is normally on the image's right.
        if l_wr is not None and r_wr is not None:
            self.arms_crossed += bool(l_wr[0] < r_wr[0] and min(l_wr[1], r_wr[1]) > torso[1])

        if self.last_body is not None:
            last_torso, last_wrists = self.last_body
            self.torso_motion.append(float(np.linalg.norm(torso - last_torso)) / w)
            moves = [np.linalg.norm(torso - last_torso)]
            moves += [np.linalg.norm(p - q) for p, q in zip((l_wr, r_wr), last_wrists) if p is not None and q is not None]
            self.fidget.append(float(np.mean(moves)) / width)
        self.last_body = (torso, (l_wr, r_wr))


def _unmirror(kp, width):
    x, y, conf = float(kp[0]), float(kp[1]), float(kp[2])
    # YOLO reports a point it couldn't see as (0, 0); keep that as it is.
    return (0.0, 0.0, conf) if x == 0 and y == 0 else (width - x, y, conf)


def _point(kps, index):
    x, y, conf = kps[index]
    return np.array([x, y]) if conf >= MIN_KP_CONF else None


def _box(x, y, bw, bh, w, h):
    return {"x": round(x / w, 5), "y": round(y / h, 5), "w": round(bw / w, 5), "h": round(bh / h, 5)}


def _relative(kps, x0, y0, bw, bh):
    bw, bh = max(bw, 1.0), max(bh, 1.0)
    return [[0.0, 0.0, round(c, 4)] if x == 0 and y == 0
            else [round((x - x0) / bw, 5), round((y - y0) / bh, 5), round(c, 4)] for x, y, c in kps]


class ResearchRecorder:
    """Used by the camera loop:

        recorder.start_frame(rgb.shape)          once per frame
        recorder.add_face(...), add_body(...)    per recognised student
        recorder.finish()                        when the lesson ends
    """

    def __init__(self, uploader, session_id, person_ids, noise_monitor=None, source="", clock=time.time):
        self._uploader = uploader
        self._session_id = session_id
        self._person_ids = person_ids
        self._noise = noise_monitor
        self._source = source
        self._clock = clock
        self._start = clock()
        self._start_iso = datetime.now(timezone.utc).isoformat()
        self._window = 0
        self._students = {}
        self._frames = 0
        self._size = (0, 0)
        self._skipped = set()

    def _elapsed(self):
        return self._clock() - self._start

    def _offset(self):
        return round(self._elapsed() - self._window * SEGMENT_SECONDS, 2)

    def start_frame(self, shape):
        window = int(self._elapsed() // SEGMENT_SECONDS)
        if window != self._window:
            self._close_window((self._window + 1) * SEGMENT_SECONDS)
            self._window = window
        self._frames += 1
        self._size = (shape[1], shape[0])

    def person_id(self, student_id, is_pending):
        if is_pending:
            return pending_person_id(student_id)
        person_id = self._person_ids.get(student_id)
        if person_id is None and student_id not in self._skipped:
            self._skipped.add(student_id)
            print("  [WARN] Research upload: a recognised student has no anonymous ID, so their data is skipped.")
        return person_id

    def _student(self, person_id):
        return self._students.setdefault(person_id, _StudentWindow())

    def add_face(self, person_id, rgb, bbox, pitch, yaw):
        if person_id:
            self._student(person_id).add_face(rgb, bbox, pitch, yaw, self._offset())

    def add_body(self, person_id, keypoints, bbox, posture):
        if person_id:
            self._student(person_id).add_body(keypoints, bbox, posture, self._size, self._offset())

    def finish(self):
        self._close_window(self._elapsed())

    def _close_window(self, end):
        start = self._window * SEGMENT_SECONDS
        students, frames = self._students, self._frames
        self._students, self._frames = {}, 0
        energies = self._noise.take_energies() if self._noise else []
        duration = end - start
        if duration < MIN_SEGMENT_SECONDS:
            return

        for person_id, window in students.items():
            if window.face_frames < MIN_FACE_FRAMES:
                continue
            body = {
                "segment": self._segment(f"seg_{uuid.uuid4().hex[:16]}", person_id, start, end),
                "modalities": {
                    "video_available": True, "audio_available": False, "text_available": False,
                    "video_fps": round(frames / duration, 2), "video_frame_count": frames,
                    "video_duration_sec": round(duration, 2),
                    "video_resolution": f"{self._size[0]}x{self._size[1]}",
                },
                "openface": _drop_none({
                    "extractor": "mediapipe_face_mesh", "schema": SCHEMA,
                    "openface_frame_count": window.face_frames,
                    "face_detection_success_ratio": min(1.0, _ratio(window.face_frames, frames) or 0),
                    # radians, like OpenFace; positive pitch = looking down
                    "pose_Rx_mean": _mean(np.radians(window.pitch)),
                    "pose_Ry_mean": _mean(np.radians(window.yaw)),
                }),
            }
            if window.body_frames:
                body["pose"] = self._pose_block(window, frames)
            self._uploader.add(body, window.best_face)

        if energies:
            levels = np.array([e for e, _ in energies])
            self._uploader.add({
                "segment": self._segment(f"seg_voice_{uuid.uuid4().hex[:16]}", "classroom", start, end),
                "modalities": {
                    "video_available": False, "audio_available": True, "text_available": False,
                    "audio_sample_rate": self._noise.SAMPLE_RATE,
                    "audio_duration_sec": round(len(energies) * self._noise.ANALYSIS_SECONDS, 2),
                },
                "voice": {
                    "extractor": "engagebot_noise", "schema": SCHEMA,
                    "energy_mean": round(float(levels.mean()), 6),
                    "energy_std": round(float(levels.std()), 6),
                    "pause_ratio": _ratio(sum(quiet for _, quiet in energies), len(energies)),
                },
            }, None)

    def _segment(self, segment_id, person_id, start, end):
        return _drop_none({
            "segment_id": segment_id, "session_id": self._session_id, "person_id": person_id,
            "scene_type": "classroom", "session_start_time": self._start_iso,
            "start_offset_sec": round(start, 2), "end_offset_sec": round(end, 2),
            "_source_video": self._source or None,
        })

    @staticmethod
    def _pose_block(window, frames):
        n = window.body_frames
        _, keypoints, person_box, offset = window.best_body
        return _drop_none({
            "extractor": "yolov8n-pose", "schema": SCHEMA,
            "pose_detected_ratio": min(1.0, _ratio(n, frames) or 0),
            "shoulder_width_mean": _mean(window.shoulder_width),        # share of the frame's width
            "torso_center_motion_mean": _mean(window.torso_motion),     # per frame, share of the frame's width
            "body_lean_x_mean": _mean(window.lean_x),                   # nose vs shoulders, in shoulder widths
            "body_lean_y_mean": _mean(window.lean_y),
            "hand_raise_ratio": _ratio(window.hand_raised, n),
            "hand_near_face_ratio": _ratio(window.hand_near_face, n),
            "arms_crossed_ratio": _ratio(window.arms_crossed, n),
            "head_down_ratio": _ratio(window.head_down, window.face_frames),
            "head_turned_ratio": _ratio(window.head_turned, window.face_frames),
            "fidget_score": _mean(window.fidget),                       # per frame, in shoulder widths
            "frame_offset_sec": offset, "person_box": person_box, "upper_body_keypoints": keypoints,
        })


class ResearchUploader:
    """Background thread: reads landmarks from each window's clearest face,
    saves the segment to research_outbox/, sends it, and deletes the file."""

    def __init__(self, api_base, droid_key, outbox=OUTBOX_DIR, retry_seconds=10):
        self._url = f"{api_base}/emotion/segments"
        self._headers = {"X-Droid-Key": droid_key}
        self._outbox = outbox
        self._rejected = os.path.join(outbox, "rejected")
        self._retry_seconds = retry_seconds
        self._retry_at = 0.0
        self._jobs = queue.Queue()
        self._stopping = threading.Event()
        self._halted = False      # the key was refused: keep files, stop trying
        self._last_problem = None
        self._mesh = None
        self.sent = 0
        os.makedirs(outbox, exist_ok=True)
        waiting = len(self._files())
        if waiting:
            print(f"  Research upload: {waiting} segment(s) from an earlier lesson are waiting and will be sent now.")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def add(self, body, best_face):
        self._jobs.put((body, best_face))

    def finish(self, timeout=FINISH_TIMEOUT_SECONDS):
        """Sends what it can before the program exits; the rest stays in the outbox."""
        self._stopping.set()
        self._retry_at = 0.0
        self._thread.join(timeout)
        waiting = len(self._files())
        print(f"  Research upload: {self.sent} segment(s) sent" + (f", {waiting} kept for next time." if waiting else "."))

    def _files(self):
        return sorted(f for f in os.listdir(self._outbox) if f.endswith(".json"))

    def _run(self):
        while True:
            try:
                body, best_face = self._jobs.get(timeout=1)
            except queue.Empty:
                stop = self._stopping.is_set()
            else:
                stop = False
                try:
                    self._save(body, best_face)
                except Exception as exc:
                    print(f"  [WARN] Research upload: a segment could not be saved ({exc}).")
                if not self._jobs.empty():
                    continue      # save everything first; sending can wait
            try:
                self._send_waiting()
            except Exception as exc:
                self._problem(f"sending failed ({exc})")
            if stop:
                break
        if self._mesh is not None:
            self._mesh.close()

    def _save(self, body, best_face):
        landmarks = self._landmarks(best_face) if best_face else None
        if landmarks:
            body["landmarks"] = landmarks
        name = f"{time.time_ns()}_{body['segment']['segment_id']}"
        temp = os.path.join(self._outbox, name + ".tmp")
        with open(temp, "w", encoding="utf-8") as f:
            json.dump(body, f, allow_nan=False)
        os.replace(temp, os.path.join(self._outbox, name + ".json"))

    def _landmarks(self, best_face):
        _, crop, face_box, offset = best_face
        if self._mesh is None:
            self._mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.3)
        scale = 256 / min(crop.shape[:2])
        if scale > 1:             # MediaPipe misses very small faces
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        faces = self._mesh.process(crop).multi_face_landmarks
        if not faces or len(faces[0].landmark) != LANDMARK_COUNT:
            return None
        points = [[round(p.x, 5), round(p.y, 5), round(p.z, 5)] for p in faces[0].landmark]
        if not all(math.isfinite(v) for p in points for v in p):
            return None
        return {"extractor": "mediapipe_face_mesh", "schema": SCHEMA, "frame_offset_sec": offset,
                "face_box": face_box, "landmarks": points}

    def _send_waiting(self):
        if self._halted or time.time() < self._retry_at:
            return
        files = self._files()
        if not files:
            return
        with httpx.Client(headers=self._headers, timeout=20) as client:
            for name in files:
                if not self._jobs.empty():
                    return        # new data to save first
                path = os.path.join(self._outbox, name)
                try:
                    with open(path, encoding="utf-8") as f:
                        body = json.load(f)
                except ValueError:
                    self._reject(name, "the file is damaged")
                    continue
                try:
                    r = client.post(self._url, json=body)
                except httpx.HTTPError as exc:
                    self._retry_later(f"can't reach the server ({type(exc).__name__})")
                    return
                if r.status_code in (201, 409):      # 409: an earlier try did arrive
                    os.remove(path)
                    self.sent += 1
                    self._last_problem = None
                elif r.status_code == 401:
                    self._halted = True
                    self._problem("the droid key was refused; check DROID_API_KEY in .env")
                    return
                elif r.status_code in (400, 413):
                    self._reject(name, r.text[:200])
                else:
                    self._retry_later(f"the server answered {r.status_code}")
                    return

    def _reject(self, name, reason):
        os.makedirs(self._rejected, exist_ok=True)
        os.replace(os.path.join(self._outbox, name), os.path.join(self._rejected, name))
        self._problem(f"a segment was refused and moved to research_outbox/rejected ({reason})")

    def _retry_later(self, problem):
        self._retry_at = time.time() + self._retry_seconds
        self._problem(f"{problem}; segments are kept and sent later")

    def _problem(self, text):
        if text != self._last_problem:
            print(f"  [WARN] Research upload: {text}.")
        self._last_problem = text


def start(api_base, droid_key, session_id, class_group, students, noise_monitor, droid_id, camera_source):
    """Returns (recorder, uploader), or (None, None) when research upload is off."""
    if not is_enabled():
        print("  Research upload: off (set RESEARCH_UPLOAD=1 in .env for real lessons).")
        return None, None
    source = str(camera_source)
    if not (source.isdigit() or source.startswith("http")):
        print("  Research upload: off, because CAMERA_SOURCE is a video file and not a live camera.")
        return None, None
    if not droid_key:
        print("  [WARN] Research upload: off, because DROID_API_KEY is missing from .env.")
        return None, None
    try:
        person_ids = fetch_person_ids(api_base, droid_key, class_group, students)
    except Exception as exc:
        reason = "the droid key was refused" if getattr(getattr(exc, "response", None), "status_code", 0) == 401 else exc
        print(f"  [WARN] Research upload: off for this lesson, couldn't get the class's anonymous IDs ({reason}).")
        return None, None
    uploader = ResearchUploader(api_base, droid_key)
    print(f"  Research upload: ON, one segment per student every {SEGMENT_SECONDS} seconds.")
    return ResearchRecorder(uploader, session_id, person_ids, noise_monitor, droid_id), uploader
