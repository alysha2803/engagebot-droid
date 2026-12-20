"""
Phase 2 + 3 + 4 + 5 + 6 + open-set recognition: the real droid loop -- multi-face detection + tracking +
recognition + face cues + body-language cues + noise monitoring + fused
per-student and whole-class engagement scoring, writing one SessionReport
covering the WHOLE class (not a single pre-selected student like droid.py's
prototype).

Pipeline per frame:
    MediaPipe (detect all faces + landmarks)
        -> IoUTracker (persist an identity across frames without
           re-running recognition every single frame)
        -> FaceRecognizer, re-checked every RECOGNITION_INTERVAL_FRAMES per
           track, but only on a quality-passing face (MIN_FACE_SIZE_FOR_RECOGNITION/
           MAX_YAW_FOR_RECOGNITION) -- matched against the class's enrolled
           students AND any already-auto-enrolled "Unlabeled-XXXX" faces.
           track.register_vote() accumulates a running majority across the
           track's lifetime, so one bad-angle misread doesn't flip or erase
           an identity several confident frames already agreed on. A
           quality-passing face that matches NO ONE becomes a brand new
           auto-enrolled identity (no pre-supplied photo needed); a
           quality-passing face that matches someone with very high
           confidence occasionally grows that identity's reference set
           (continual enrollment, cooldown-limited) -- see
           face_recognizer.py / enrollment_augment.py for the full reasoning.
        -> classify() from droid.py (pose/expression -> face score)
    YOLOv8-Pose (detect all person boxes + keypoints)
        -> matched to the same face tracks by bbox containment
        -> classify_body() from body_cues.py (posture -> body score)
    fuse_student_score() from fusion.py blends face + body into the final
    per-frame score (see fusion.py for why it's a weighted blend, not a
    trained model). class_engagement_summary() then turns everyone's
    session-average score into the whole-class picture (a breakdown by
    level, not just a single hiding-the-bimodal-case average).
    NoiseMonitor streams audio from the Pi's mic (pi_stream_server.py's
    /audio.pcm) rather than the laptop's own -- class-level signal, not
    blended into scores, see audio_cues.py for why. LEDClient pushes the
    whole-class level to the Pi's touchscreen kiosk display (a temporary
    stand-in for the real LED strip, not bought yet) every
    LED_UPDATE_INTERVAL seconds, degrading gracefully if unreachable. Both
    the audio and display URLs are derived automatically from
    CAMERA_SOURCE, since all three now live on one combined Pi-side server.

Each recognized student's scores are accumulated independently and flushed
to the backend periodically as studentEngagements[], same report shape
droid.py already produces (just with N students instead of 1, a new
postureDistribution field, and a class-level noiseDistribution).

Usage:
    python classroom_session.py
"""
import base64
import os
import sys
import time
from datetime import datetime
from urllib.parse import urlparse

import cv2
import httpx
import mediapipe as mp
import numpy as np
from dotenv import load_dotenv
from ultralytics import YOLO

load_dotenv()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from droid import (
    _LEFT_EYE, _RIGHT_EYE, _ear, _mar, _head_pose, classify, score_to_level,
    CAMERA_SOURCE as DEFAULT_CAMERA_SOURCE, EngageBotAPI,
)
from face_embedding import FaceEmbedder, five_points_from_mediapipe
from face_recognizer import FaceRecognizer
from tracker import IoUTracker
from body_cues import classify_body
from audio_cues import NoiseMonitor
from fusion import fuse_student_score, class_engagement_summary
from led_controller import LEDClient

API_BASE               = os.getenv("API_BASE", "http://localhost:5000/api")
CAMERA_SOURCE           = os.getenv("CAMERA_SOURCE", DEFAULT_CAMERA_SOURCE)
DEFAULT_EMAIL           = os.getenv("DROID_EMAIL", "")
DEFAULT_PASSWORD        = os.getenv("DROID_PASSWORD", "")
MAX_FACES               = int(os.getenv("MAX_FACES", "25"))
RECOGNITION_INTERVAL    = int(os.getenv("RECOGNITION_INTERVAL_FRAMES", "10"))
BODY_EVERY_N_FRAMES     = int(os.getenv("BODY_PROCESS_EVERY_N_FRAMES", "1"))
FACE_WEIGHT             = float(os.getenv("FACE_WEIGHT", "0.6"))   # face vs body blend
POST_INTERVAL           = 30     # seconds between live API updates
LED_UPDATE_INTERVAL     = 5      # seconds between LED colour updates (faster than the report flush -- it's a live ambient indicator)
TIMELINE_INTERVAL       = 5      # seconds between timeline sample points
DROID_ID                = "classroom-prototype"
DISTRACTED_CUTOFF       = 0.35

# Quality gating for identity decisions (NOT for face/body scoring, which
# still runs on every detected face regardless) -- a tiny, extreme-angle
# face shouldn't be trusted to confirm a match OR become a brand new
# auto-enrolled identity. Scoring still happens on it; identity doesn't.
MIN_FACE_SIZE_FOR_RECOGNITION = int(os.getenv("MIN_FACE_SIZE_FOR_RECOGNITION", "60"))   # px
MAX_YAW_FOR_RECOGNITION       = float(os.getenv("MAX_YAW_FOR_RECOGNITION", "30"))        # degrees

# Open-set auto-enrollment (no pre-supplied photo needed -- see
# enrollment_augment.py's docstring for the privacy motivation). First
# unrecognized-but-quality-passing sighting of a face becomes a new
# "Unlabeled-XXXX" identity instead of being dropped.
AUTO_ENROLL_ENABLED    = os.getenv("AUTO_ENROLL_ENABLED", "1") != "0"

# Continual reference growth -- only add a NEW sighting to an existing
# identity's embedding set when confidence is well above the bare minimum
# match threshold (stricter than face_recognizer.MIN_SCORE), and only once
# per cooldown window per track, so a long session doesn't spam the backend
# or let one mediocre frame after another slowly drift an identity's
# reference set in a wrong direction.
GROWTH_MIN_SCORE        = float(os.getenv("GROWTH_MIN_SCORE", "0.75"))
GROWTH_COOLDOWN_SECONDS = float(os.getenv("GROWTH_COOLDOWN_SECONDS", "60"))
MIN_FACE_CONTAINMENT    = 0.5    # fraction of the face bbox that must sit inside a YOLO person box to count as a match

# Audio source override. Normally follows the camera (Pi camera -> Pi mic,
# laptop webcam -> laptop mic), but video and audio don't always come from
# the same place in practice -- e.g. a USB "mic+speaker" that turns out to
# only expose a speaker to Linux (no capture PCM at all), so the Pi has a
# working camera but no usable mic. "auto" (default) keeps the old
# camera-follows-audio behaviour; "laptop" forces the laptop's own mic
# regardless of CAMERA_SOURCE; "pi" forces the Pi stream (useful once a
# working Pi mic exists again, to avoid silently falling back to "auto").
AUDIO_SOURCE = os.getenv("AUDIO_SOURCE", "auto").lower()

_COL_GREEN = (50, 205, 120)
_COL_ORANGE = (0, 165, 255)
_COL_RED = (60, 80, 220)
_COL_GRAY = (130, 130, 130)
_COL_WHITE = (255, 255, 255)
_COL_DARK = (30, 30, 30)
_LEVEL_COLOUR = {"high": _COL_GREEN, "medium": _COL_ORANGE, "low": _COL_RED}


def _ask(prompt, default=None):
    suffix = f" [{default}]" if default is not None else ""
    val = input(f"{prompt}{suffix}: ").strip()
    return val if val else str(default) if default is not None else ""


class StudentAggregator:
    """Mirrors droid.py's Session accumulation, but one instance per student
    instead of for the single student the old prototype assumed."""

    def __init__(self, student_id, name):
        self.student_id = student_id
        self.name = name
        self.all_scores = []
        self.all_distracted = 0
        self.pose_counts = {}
        self.expr_counts = {}
        self.posture_counts = {}
        self.ear_samples = []
        self.mar_samples = []
        self.timeline = []
        self.last_tl_t = -TIMELINE_INTERVAL

    def record(self, elapsed, score, pose, expr, ear, mar, posture=None):
        self.all_scores.append(score)
        if score < DISTRACTED_CUTOFF:
            self.all_distracted += 1
        self.pose_counts[pose] = self.pose_counts.get(pose, 0) + 1
        self.expr_counts[expr] = self.expr_counts.get(expr, 0) + 1
        if posture:
            self.posture_counts[posture] = self.posture_counts.get(posture, 0) + 1
        self.ear_samples.append(ear)
        self.mar_samples.append(mar)
        if elapsed >= self.last_tl_t + TIMELINE_INTERVAL:
            self.timeline.append({"t": elapsed, "score": int(score * 100)})
            self.last_tl_t = elapsed

    def avg_score(self):
        return sum(self.all_scores) / len(self.all_scores) if self.all_scores else 0.0

    def to_engagement_dict(self):
        avg = self.avg_score()
        focus_int = int(avg * 100)
        total_pose = sum(self.pose_counts.values()) or 1
        total_expr = sum(self.expr_counts.values()) or 1
        total_posture = sum(self.posture_counts.values()) or 1
        return {
            "studentId": self.student_id,
            "studentName": self.name,
            "engagementLevel": score_to_level(avg),
            "focusScore": focus_int,
            "distractedCount": self.all_distracted,
            "participationScore": focus_int,
            "avgEAR": round(sum(self.ear_samples) / len(self.ear_samples), 3) if self.ear_samples else 0,
            "avgMAR": round(sum(self.mar_samples) / len(self.mar_samples), 3) if self.mar_samples else 0,
            "poseDistribution": {k: round(v / total_pose * 100) for k, v in self.pose_counts.items()},
            "expressionDistribution": {k: round(v / total_expr * 100) for k, v in self.expr_counts.items()},
            "postureDistribution": {k: round(v / total_posture * 100) for k, v in self.posture_counts.items()},
            "timeline": list(self.timeline),
        }


def setup(api):
    print("\n══════════════════════════════════════════")
    print("   EngageBot Classroom Session (Phase 2 + 3)")
    print("══════════════════════════════════════════\n")

    email = _ask("Teacher email", DEFAULT_EMAIL or None)
    password = _ask("Teacher password", DEFAULT_PASSWORD or None)
    print("\n  Logging in … ", end="", flush=True)
    api.login(email, password)
    print("OK")

    profile = api.profile()
    teacher_id, teacher_name = profile["id"], profile["name"]
    print(f"  Signed in as: {teacher_name}\n")

    schedules = api.schedules(teacher_id)
    if not schedules:
        print("  No schedules found.")
        sys.exit(1)

    print("  Your schedules:")
    for i, s in enumerate(schedules, 1):
        print(f"    [{i}]  {s['classGroup']}  ·  {s['subject']}")
    idx = int(_ask("\n  Select schedule number", 1)) - 1
    schedule = schedules[idx]

    return teacher_name, schedule


def fetch_recognizer(api_base, headers, class_group):
    client = httpx.Client(base_url=api_base, timeout=10, headers=headers)
    enrolled = client.get(f"/students/class/{class_group}/face-embeddings")
    enrolled.raise_for_status()
    enrolled = enrolled.json()
    pending = client.get(f"/pending-faces/class/{class_group}/embeddings")
    pending.raise_for_status()
    pending = pending.json()
    client.close()
    for e in enrolled:
        e["embeddings"] = [np.array(v, dtype=np.float32) for v in e["embeddings"]]
    for e in pending:
        e["embeddings"] = [np.array(v, dtype=np.float32) for v in e["embeddings"]]
    print(f"  {len(enrolled)} named student(s), {len(pending)} already-unlabeled face(s) known in {class_group}.")
    return FaceRecognizer(enrolled, pending)


def _make_thumbnail(frame, bbox, size=96):
    """Small JPEG for a teacher to recognize at a glance when labeling --
    not a biometric template, just a human-review thumbnail."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = bbox
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    crop = cv2.resize(frame[y0:y1, x0:x1], (size, size))
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return base64.b64encode(buf).decode("ascii") if ok else None


def auto_enroll_face(identity_client, class_group, embedding, frame, bbox):
    """Creates a brand new 'Unlabeled-XXXX' identity from one quality-passing
    sighting -- no pre-supplied photo required. Returns (id, name) or
    (None, None) if the backend call fails (session keeps running either way;
    that face just stays unrecognized until a later, hopefully-successful attempt)."""
    try:
        r = identity_client.post("/pending-faces", json={
            "classGroup": class_group,
            "embedding": embedding.tolist(),
            "thumbnail": _make_thumbnail(frame, bbox),
        })
        r.raise_for_status()
        data = r.json()
        return data["id"], data["name"]
    except Exception as exc:
        print(f"  [WARN] auto-enroll failed: {exc}")
        return None, None


def maybe_grow_identity(identity_client, recognizer, track, match, embedding, now):
    """Occasionally adds a new high-confidence sighting to an already-known
    identity's reference set (continual enrollment) -- gated well above the
    bare match threshold and cooldown-limited per track so one so-so frame
    after another can't slowly drift a reference set in a wrong direction."""
    if match.score < GROWTH_MIN_SCORE or now - track.last_growth_ts < GROWTH_COOLDOWN_SECONDS:
        return
    track.last_growth_ts = now
    kind = recognizer.kind_of(match.student_id)
    path = f"/pending-faces/{match.student_id}/grow" if kind == "pending" else f"/students/{match.student_id}/face-embeddings"
    try:
        r = identity_client.patch(path, json={"embedding": embedding.tolist()})
        r.raise_for_status()
        recognizer.append_embedding(match.student_id, embedding)
    except Exception as exc:
        print(f"  [WARN] growth update failed: {exc}")


def _pi_base_url(camera_source):
    """Derives the Pi's base URL (scheme://host:port) from CAMERA_SOURCE,
    since the video stream, audio stream, and kiosk display all now live
    on pi_stream_server.py's single combined port. Returns None when
    CAMERA_SOURCE is a plain device index (laptop webcam, no Pi) -- audio
    monitoring and the kiosk display are simply disabled for that run
    rather than silently falling back to the laptop's own mic."""
    source = str(camera_source)
    if not source.startswith("http"):
        return None
    parsed = urlparse(source)
    return f"{parsed.scheme}://{parsed.netloc}"


def _face_bbox(lm, w, h, pad=0.15):
    xs = [p.x for p in lm]
    ys = [p.y for p in lm]
    x0, x1 = min(xs) * w, max(xs) * w
    y0, y1 = min(ys) * h, max(ys) * h
    pw, ph = (x1 - x0) * pad, (y1 - y0) * pad
    return int(x0 - pw), int(y0 - ph), int(x1 + pw), int(y1 + ph)


def _containment(face_bbox, body_bbox):
    """Fraction of `face_bbox` that lies inside `body_bbox`. A face box is
    much smaller than the full-body YOLO box it belongs to, so IoU would be
    tiny even for a correct match -- containment is the right metric here."""
    fx0, fy0, fx1, fy1 = face_bbox
    bx0, by0, bx1, by1 = body_bbox
    ix0, iy0 = max(fx0, bx0), max(fy0, by0)
    ix1, iy1 = min(fx1, bx1), min(fy1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    face_area = max(0, fx1 - fx0) * max(0, fy1 - fy0)
    return inter / face_area if face_area > 0 else 0.0


def _match_tracks_to_bodies(tracks, body_boxes):
    """Greedy best-containment match between each face track and a YOLO
    person box, so body keypoints get attributed to the right (already
    face-recognized) student rather than guessed by detection order."""
    pairs = []
    for ti, track in enumerate(tracks):
        for bi, bbox in enumerate(body_boxes):
            c = _containment(track.bbox, bbox)
            if c >= MIN_FACE_CONTAINMENT:
                pairs.append((c, ti, bi))
    pairs.sort(reverse=True)

    assigned = {}
    used_tracks, used_bodies = set(), set()
    for c, ti, bi in pairs:
        if ti in used_tracks or bi in used_bodies:
            continue
        assigned[ti] = bi
        used_tracks.add(ti)
        used_bodies.add(bi)
    return assigned


def main():
    api = EngageBotAPI()
    teacher_name, schedule = setup(api)
    class_group = schedule["classGroup"]

    recognizer = fetch_recognizer(API_BASE, dict(api._client.headers), class_group)
    if recognizer.is_empty():
        print(f"  No one known yet in {class_group} -- that's fine, auto-enrollment will "
              f"start identifying individual faces from scratch as this session runs.")
    identity_client = httpx.Client(base_url=API_BASE, timeout=10, headers=dict(api._client.headers))

    pi_base = _pi_base_url(CAMERA_SOURCE)
    if pi_base is None:
        print("  [INFO] CAMERA_SOURCE isn't a Pi stream URL -- noise monitoring and the "
              "droid display are disabled for this run (laptop-webcam dev/testing mode).")

    embedder = FaceEmbedder()
    tracker = IoUTracker()
    pose_model = YOLO("yolov8n-pose.pt")

    if AUDIO_SOURCE == "laptop":
        audio_url = None
        print("  [INFO] AUDIO_SOURCE=laptop -- using the laptop's own mic regardless of camera source.")
    elif AUDIO_SOURCE == "pi":
        if pi_base is None:
            print("  [WARN] AUDIO_SOURCE=pi but CAMERA_SOURCE isn't a Pi stream URL -- no Pi to get audio from. Noise monitoring disabled.")
        audio_url = f"{pi_base}/audio.pcm" if pi_base else None
    else:
        audio_url = f"{pi_base}/audio.pcm" if pi_base else None

    noise_monitor = NoiseMonitor(audio_url)
    noise_monitor.start()
    led_client = LEDClient(pi_base)   # None when no Pi -- LEDClient handles that itself
    aggregators = {}   # student_id -> StudentAggregator

    now = datetime.now()
    report = api.create_report({
        "date": now.strftime("%Y-%m-%d"),
        "subject": schedule["subject"],
        "classGroup": class_group,
        "teacherName": teacher_name,
        "droidId": DROID_ID,
        "startTime": now.strftime("%H:%M"),
        "status": "in_progress",
        "avgFocusScore": 0,
        "overallEngagement": "medium",
        "studentEngagements": [],
    })
    report_id = report["id"]
    start_ts = time.time()
    last_flush = start_ts
    led_client.set_starting()
    print(f"  Report created (id: {report_id}). Press Q in the camera window to stop.\n")

    camera_source = int(CAMERA_SOURCE) if str(CAMERA_SOURCE).isdigit() else CAMERA_SOURCE
    cap = cv2.VideoCapture(camera_source)
    if not cap.isOpened():
        print(f"ERROR: could not open camera source ({camera_source}).")
        sys.exit(1)

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=MAX_FACES, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    )

    def flush(final=False):
        if not aggregators and not final:
            return
        engagements = [agg.to_engagement_dict() for agg in aggregators.values()]
        summary = class_engagement_summary([a.avg_score() for a in aggregators.values()])
        patch = {
            "avgFocusScore": summary["avgScore"],
            "overallEngagement": summary["level"],
            "engagementBreakdown": summary["breakdown"],
            "studentEngagements": engagements,
            "noiseDistribution": noise_monitor.distribution(),
        }
        if final:
            patch["status"] = "completed"
            patch["endTime"] = datetime.now().strftime("%H:%M")
        try:
            api.update_report(report_id, patch)
            tag = "FINAL" if final else "UPDATE"
            print(f"  [{tag}]  {len(engagements)} student(s)  class_avg={summary['avgScore']}%  breakdown={summary['breakdown']}")
        except Exception as exc:
            print(f"  [WARN] API update failed: {exc}")

    frame_i = 0
    last_body_kps, last_body_boxes = [], []
    last_led_update = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed -- stopping.")
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            frame_i += 1
            elapsed = int(time.time() - start_ts)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb)

            landmark_sets = result.multi_face_landmarks or []
            bboxes = [_face_bbox(lm_obj.landmark, w, h) for lm_obj in landmark_sets]
            tracks = tracker.update(bboxes)

            if frame_i % BODY_EVERY_N_FRAMES == 0:
                pose_result = pose_model(frame, verbose=False)[0]
                if pose_result.keypoints is not None and len(pose_result.keypoints.data):
                    last_body_kps = pose_result.keypoints.data.cpu().numpy()
                    last_body_boxes = [tuple(b) for b in pose_result.boxes.xyxy.cpu().numpy().astype(int)]
                else:
                    last_body_kps, last_body_boxes = [], []
            body_matches = _match_tracks_to_bodies(tracks, last_body_boxes)

            now_ts = time.time()
            for ti, (track, lm_obj) in enumerate(zip(tracks, landmark_sets)):
                lm = lm_obj.landmark

                ear_avg = (_ear(lm, _LEFT_EYE, w, h) + _ear(lm, _RIGHT_EYE, w, h)) / 2.0
                mar_val = _mar(lm, w, h)
                pitch, yaw = _head_pose(lm, w, h)
                pose, expr, face_score = classify(pitch, yaw, ear_avg, mar_val)

                # Quality gate for IDENTITY decisions only -- scoring above
                # still runs on every face regardless of angle/size.
                tx0, ty0, tx1, ty1 = track.bbox
                face_quality_ok = (
                    min(tx1 - tx0, ty1 - ty0) >= MIN_FACE_SIZE_FOR_RECOGNITION
                    and abs(yaw) <= MAX_YAW_FOR_RECOGNITION
                )

                if track.frames_since_recognition >= RECOGNITION_INTERVAL and face_quality_ok:
                    pts5 = five_points_from_mediapipe(lm, w, h)
                    emb = embedder.embed_from_frame(frame, pts5)
                    track.frames_since_recognition = 0

                    if emb is not None:
                        match = recognizer.recognize(emb)
                        if match:
                            track.register_vote(match.student_id, match.name)
                            maybe_grow_identity(identity_client, recognizer, track, match, emb, now_ts)
                        elif AUTO_ENROLL_ENABLED:
                            new_id, new_name = auto_enroll_face(identity_client, class_group, emb, frame, track.bbox)
                            if new_id:
                                recognizer.add_candidate(new_id, new_name, [emb])
                                track.register_vote(new_id, new_name)

                # Body cues (Phase 3): only if this track matched a YOLO person box this frame.
                posture = None
                final_score = face_score
                if ti in body_matches:
                    kps = last_body_kps[body_matches[ti]]
                    posture, body_score, shoulder_w = classify_body(kps, track.body_baseline)
                    if shoulder_w and posture == "neutral":
                        track.body_baseline = shoulder_w if track.body_baseline is None else (0.9 * track.body_baseline + 0.1 * shoulder_w)
                    track.body_posture, track.body_score = posture, body_score
                    final_score = fuse_student_score(face_score, body_score, FACE_WEIGHT)

                level = score_to_level(final_score)

                if track.student_id:
                    agg = aggregators.get(track.student_id)
                    if agg is None:
                        agg = StudentAggregator(track.student_id, track.student_name)
                        aggregators[track.student_id] = agg
                    agg.record(elapsed, final_score, pose, expr, ear_avg, mar_val, posture)
                    col = _LEVEL_COLOUR.get(level, _COL_WHITE)
                    label = f"{track.student_name}  {int(final_score*100)}%"
                    if posture:
                        label += f"  [{posture}]"
                else:
                    col = _COL_GRAY
                    label = "Unknown"

                x0, y0, x1, y1 = track.bbox
                cv2.rectangle(frame, (x0, y0), (x1, y1), col, 2)
                cv2.rectangle(frame, (x0, y0 - 20), (x0 + 9 * len(label), y0), _COL_DARK, -1)
                cv2.putText(frame, label, (x0 + 2, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)

            class_avg_now = (sum(a.avg_score() for a in aggregators.values()) / len(aggregators)) if aggregators else 0.0
            if aggregators and time.time() - last_led_update >= LED_UPDATE_INTERVAL:
                # Nothing to show until at least one student's recognized --
                # leave the display on whatever it last showed rather than
                # flipping back to "idle" mid-session over a momentary gap.
                led_client.set_level(score_to_level(class_avg_now))
                last_led_update = time.time()
            header = f"Students seen: {len(aggregators)}   class avg: {int(class_avg_now*100)}%   noise: {noise_monitor.current_level()}"
            cv2.rectangle(frame, (0, 0), (w, 28), _COL_DARK, -1)
            cv2.putText(frame, header, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, _COL_WHITE, 1)

            cv2.imshow("EngageBot Classroom Session  [Q = stop]", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break

            if time.time() - last_flush >= POST_INTERVAL:
                flush()
                last_flush = time.time()
    finally:
        face_mesh.close()
        cap.release()
        cv2.destroyAllWindows()
        noise_monitor.stop()
        led_client.set_idle()
        led_client.close()
        print("\n  Stopping session …")
        flush(final=True)
        api.close()
        identity_client.close()
        print("  Done.\n")


if __name__ == "__main__":
    main()
