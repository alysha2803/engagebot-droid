"""
Phase 2 + 3 + 4 + 5 + 6 + open-set recognition: the real droid loop -- multi-face detection + tracking +
recognition + face cues + body-language cues + noise monitoring + fused
per-student and whole-class engagement scoring, writing one SessionReport
covering the WHOLE class (not a single pre-selected student like droid.py's
prototype).

Pipeline per frame:
    StudentReader (student_reader.py): YOLOv8-Pose finds every person, then
    MediaPipe reads each face from an enlarged crop, so far-away students count too
        -> IoUTracker (persist an identity across frames without
           re-running recognition every single frame)
        -> FaceRecognizer, re-checked every RECOGNITION_INTERVAL_FRAMES per
           track, but only on a quality-passing face (MIN_FACE_SIZE_FOR_RECOGNITION/
           MAX_YAW_FOR_RECOGNITION) -- matched against the class's enrolled
           students AND any already-auto-enrolled "Unlabeled-XXXX" faces.
           track.register_vote() accumulates a running majority across the
           track's lifetime, so one bad-angle misread doesn't flip or erase
           an identity several confident frames already agreed on. A
           quality-passing face that matches NO ONE in several looks in a row
           becomes a brand new auto-enrolled identity (no pre-supplied photo
           needed), see FaceRecognizer.identify(); a
           quality-passing face that matches someone with very high
           confidence occasionally grows that identity's reference set
           (continual enrollment, cooldown-limited) -- see
           face_recognizer.py / enrollment_augment.py for the full reasoning.
        -> StudentWindow (student_states.py): the last few seconds decide the
           state -- focused / engaged / distracted / spacing_out / sleepy /
           anxious -- and the state sets the score. Same code clip_lab.py tests.
        -> classify() / classify_body() still fill the report's head pose,
           expression and posture breakdowns.
    class_engagement_summary() then turns everyone's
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

The pipeline runs on its own thread (live_view.py), so the picture stays smooth
while it works. Boxes and labels are steadied on screen only; the report uses
every answer as it comes.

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
import numpy as np
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from droid import (
    classify, score_to_level,
    CAMERA_SOURCE as DEFAULT_CAMERA_SOURCE, EngageBotAPI, wake_backend,
)
from face_embedding import FaceEmbedder, five_points_from_mediapipe
from face_recognizer import FaceRecognizer, middle_embedding
from tracker import IoUTracker
from body_cues import classify_body
from audio_cues import NoiseMonitor
from fusion import class_engagement_summary
from student_reader import PhoneTurns, StudentReader
from student_states import PostureModel, RoomDirection, StudentWindow, beside_someone, STATE_SCORE
from live_view import KEEP_SECONDS, Camera, Label, Shown, Worker
from led_controller import LEDClient
import research_upload

API_BASE               = os.getenv("API_BASE", "http://localhost:5000/api")
CAMERA_SOURCE           = os.getenv("CAMERA_SOURCE", DEFAULT_CAMERA_SOURCE)
DEFAULT_EMAIL           = os.getenv("DROID_EMAIL", "")
DEFAULT_PASSWORD        = os.getenv("DROID_PASSWORD", "")
MAX_FACES               = int(os.getenv("MAX_FACES", "60"))
RECOGNITION_INTERVAL    = int(os.getenv("RECOGNITION_INTERVAL_FRAMES", "10"))
POST_INTERVAL           = 30     # seconds between live API updates
LED_UPDATE_INTERVAL     = 5      # seconds between LED colour updates (faster than the report flush -- it's a live ambient indicator)
TIMELINE_INTERVAL       = 5      # seconds between timeline sample points
DROID_ID                = os.getenv("DROID_ID", "classroom-prototype")   # e.g. DRD-001 from Droid Management
DROID_API_KEY           = os.getenv("DROID_API_KEY", "")   # only needed for research upload
DISTRACTED_CUTOFF       = 0.35

# Quality gating for identity decisions (NOT for face/body scoring, which
# still runs on every detected face regardless) -- a tiny, extreme-angle
# face shouldn't be trusted to confirm a match OR become a brand new
# auto-enrolled identity. Scoring still happens on it; identity doesn't.
MIN_FACE_SIZE_FOR_RECOGNITION = int(os.getenv("MIN_FACE_SIZE_FOR_RECOGNITION", "60"))   # px
MAX_YAW_FOR_RECOGNITION       = float(os.getenv("MAX_YAW_FOR_RECOGNITION", "30"))        # degrees

# Open-set auto-enrollment (no pre-supplied photo needed -- see
# enrollment_augment.py's docstring for the privacy motivation). A face that
# matches nobody in several quality-passing looks becomes a new
# "Unlabeled-XXXX" identity instead of being dropped.
AUTO_ENROLL_ENABLED    = os.getenv("AUTO_ENROLL_ENABLED", "1") != "0"

# Continual reference growth -- only add a NEW sighting to an existing
# identity's embedding set when confidence is well above the bare minimum
# match threshold (stricter than face_recognizer.MIN_SCORE), and only once
# per cooldown window per track, so a long session doesn't spam the backend
# or let one mediocre frame after another slowly drift an identity's
# reference set in a wrong direction.
GROWTH_MIN_SCORE        = float(os.getenv("GROWTH_MIN_SCORE", "0.60"))
GROWTH_COOLDOWN_SECONDS = float(os.getenv("GROWTH_COOLDOWN_SECONDS", "60"))

_COL_GREEN = (50, 205, 120)
_COL_ORANGE = (0, 165, 255)
_COL_RED = (60, 80, 220)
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
        self.state_counts = {}
        self.ear_samples = []
        self.mar_samples = []
        self.timeline = []
        self.last_tl_t = -TIMELINE_INTERVAL

    def record(self, elapsed, score, state, posture, face=None):
        """`face` is (pose, expr, ear, mar), or None when the face couldn't be read."""
        self.all_scores.append(score)
        if score < DISTRACTED_CUTOFF:
            self.all_distracted += 1
        self.state_counts[state] = self.state_counts.get(state, 0) + 1
        if face:
            pose, expr, ear, mar = face
            self.pose_counts[pose] = self.pose_counts.get(pose, 0) + 1
            self.expr_counts[expr] = self.expr_counts.get(expr, 0) + 1
            self.ear_samples.append(ear)
            self.mar_samples.append(mar)
        if posture:
            self.posture_counts[posture] = self.posture_counts.get(posture, 0) + 1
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
        total_state = sum(self.state_counts.values()) or 1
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
            "stateDistribution": {k: round(v / total_state * 100) for k, v in self.state_counts.items()},
            "timeline": list(self.timeline),
        }


def setup(api):
    print("\n══════════════════════════════════════════")
    print("   EngageBot Classroom Session (Phase 2 + 3)")
    print("══════════════════════════════════════════\n")

    email = _ask("Teacher email", DEFAULT_EMAIL or None)
    password = _ask("Teacher password", DEFAULT_PASSWORD or None)
    if not wake_backend():
        sys.exit(1)
    print("  Logging in … ", end="", flush=True)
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
    """Creates a brand new 'Unlabeled-XXXX' identity from a few quality-passing
    looks at one face -- no pre-supplied photo required. Returns (id, name) or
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
    reader = StudentReader()
    posture_model = PostureModel()
    room = RoomDirection()
    phone_turns = PhoneTurns()
    windows = {}   # track id -> (StudentWindow, when last seen)
    noise_monitor = NoiseMonitor(f"{pi_base}/audio.pcm" if pi_base else None)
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

    # Off unless RESEARCH_UPLOAD=1 in .env -- see research_upload.py
    recorder, uploader = None, None
    if research_upload.is_enabled():
        try:
            class_students = api.students(class_group)
        except Exception as exc:
            print(f"  [WARN] Research upload: off for this lesson, couldn't get the class list ({exc}).")
        else:
            recorder, uploader = research_upload.start(
                API_BASE, DROID_API_KEY, report_id, class_group, class_students, noise_monitor, DROID_ID, CAMERA_SOURCE)
    else:
        print("  Research upload: off (set RESEARCH_UPLOAD=1 in .env for real lessons).")

    def record_research(action, *args):
        # Research data is a bonus: a problem with it must never stop a lesson.
        nonlocal recorder
        if recorder is None:
            return None
        try:
            return getattr(recorder, action)(*args)
        except Exception as exc:
            print(f"  [WARN] Research upload stopped for this lesson: {exc}")
            recorder = None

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

    last_led_update = 0.0

    def process(_, frame):
        """Everything for one frame except drawing it. Runs on the worker's thread."""
        nonlocal windows, last_led_update, last_flush
        h, w = frame.shape[:2]
        elapsed = int(time.time() - start_ts)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        record_research("start_frame", frame.shape)
        students = [st for st in reader.read(frame) if st.readable][:MAX_FACES]
        tracks = tracker.update([st.box for st in students])

        now_ts = time.time()
        room.add(now_ts, {tr.id: st.direction for tr, st in zip(tracks, students) if st.direction is not None})
        facing = room.value()
        reader.check_phones(frame, phone_turns.pick(now_ts, tracks, students))
        windows = {tid: v for tid, v in windows.items() if now_ts - v[1] < 5}
        state_now, found = {}, {}   # for the header, for the picture
        for track, st, beside in zip(tracks, students, beside_someone(students)):
            lm, face_box = st.landmarks, st.face_box
            window = windows[track.id][0] if track.id in windows else StudentWindow()
            windows[track.id] = (window, now_ts)
            window.add(now_ts, st, posture_model(st.features), facing, beside)
            answer = window.state()   # None until they've been watched for a few seconds

            # Quality gate for IDENTITY decisions only -- the state above
            # works for every student regardless of angle/size.
            face_quality_ok = (
                face_box is not None
                and min(face_box[2] - face_box[0], face_box[3] - face_box[1]) >= MIN_FACE_SIZE_FOR_RECOGNITION
                and abs(st.yaw) <= MAX_YAW_FOR_RECOGNITION
            )

            if track.frames_since_recognition >= RECOGNITION_INTERVAL and face_quality_ok:
                pts5 = five_points_from_mediapipe(lm, w, h)
                emb = embedder.embed_from_frame(frame, pts5)
                track.frames_since_recognition = 0

                if emb is not None:
                    others = {t.student_id for t in tracks if t is not track and t.student_id}
                    answer_id, who = recognizer.identify(track, emb, others)
                    if answer_id == "known":
                        match = who
                        track.register_vote(match.student_id, match.name)
                        maybe_grow_identity(identity_client, recognizer, track, match, emb, now_ts)
                    elif answer_id == "new":
                        track.forget_identity()     # if it had one, that was somebody else
                        new_id = None
                        if AUTO_ENROLL_ENABLED:
                            new_id, new_name = auto_enroll_face(identity_client, class_group, middle_embedding(who), frame, face_box)
                        if new_id:
                            recognizer.add_candidate(new_id, new_name, who)
                            track.register_vote(new_id, new_name)

            posture, _, shoulder_w = classify_body(st.keypoints, track.body_baseline)
            if shoulder_w and posture == "neutral":
                track.body_baseline = shoulder_w if track.body_baseline is None else (0.9 * track.body_baseline + 0.1 * shoulder_w)
            face = None
            if lm is not None:
                pose, expr, _ = classify(st.pitch, st.yaw, st.ear, st.mar)
                face = (pose, expr, st.ear, st.mar)

            state = score = None
            if answer:
                state = answer[0]
                score = STATE_SCORE[state]
                state_now[state] = state_now.get(state, 0) + 1

            if track.student_id:
                if answer:
                    agg = aggregators.get(track.student_id)
                    if agg is None:
                        agg = StudentAggregator(track.student_id, track.student_name)
                        aggregators[track.student_id] = agg
                    agg.record(elapsed, score, state, posture, face)

                person = record_research("person_id", track.student_id,
                                         recognizer.kind_of(track.student_id) == "pending")
                if lm is not None:
                    record_research("add_face", person, rgb, face_box, st.pitch, st.yaw)
                record_research("add_body", person, st.keypoints, st.box, posture)

            found[track.id] = (st, track.student_name or "Unknown", state)

        class_avg_now = (sum(a.avg_score() for a in aggregators.values()) / len(aggregators)) if aggregators else 0.0
        if aggregators and time.time() - last_led_update >= LED_UPDATE_INTERVAL:
            # Nothing to show until at least one student's recognized --
            # leave the display on whatever it last showed rather than
            # flipping back to "idle" mid-session over a momentary gap.
            led_client.set_level(score_to_level(class_avg_now))
            last_led_update = time.time()
        header = f"Students seen: {len(aggregators)}   class avg: {int(class_avg_now*100)}%   noise: {noise_monitor.current_level()}"
        if state_now:
            header += "   |   " + "  ".join(f"{k.replace('_', ' ')}: {v}" for k, v in sorted(state_now.items()))
        if time.time() - last_flush >= POST_INTERVAL:
            flush()
            last_flush = time.time()
        return header, found

    camera = Camera(str(CAMERA_SOURCE), cap, mirror=True)
    worker = Worker(camera, process)
    people, header = {}, "Starting ..."      # track id -> Shown
    last_result = last_frame = 0
    try:
        while True:
            if worker.error:
                raise worker.error
            if camera.ended:
                print("Camera read failed -- stopping.")
                break
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
            number, shot = camera.at(camera.now() - worker.delay)
            if shot is None or number == last_frame:
                time.sleep(0.003)
                continue
            last_frame, (t, frame) = number, shot
            count, result = worker.newest()
            if count != last_result:
                last_result = count
                when, (header, found) = result
                for tid, (st, name, state) in found.items():
                    person = people.setdefault(tid, Shown())
                    person.found(when, st, None)
                    person.name = name
                    person.labels.setdefault("state", Label()).update(when, state, "")
            people = {tid: p for tid, p in people.items() if t - p.seen <= KEEP_SECONDS}

            frame = frame.copy()      # the worker may still be reading the original
            for person in people.values():
                box = person.box(t)
                if box is None:
                    continue
                state, col, label = person.labels["state"].state, _COL_WHITE, person.name
                if state:
                    col = _LEVEL_COLOUR.get(score_to_level(STATE_SCORE[state]), _COL_WHITE)
                    label += f"  {state.replace('_', ' ')}"
                x0, y0, x1, y1 = (int(v) for v in box)
                cv2.rectangle(frame, (x0, y0), (x1, y1), col, 2)
                cv2.rectangle(frame, (x0, y0 - 20), (x0 + 9 * len(label), y0), _COL_DARK, -1)
                cv2.putText(frame, label, (x0 + 2, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 28), _COL_DARK, -1)
            cv2.putText(frame, header, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, _COL_WHITE, 1)
            cv2.imshow("EngageBot Classroom Session  [Q = stop]", frame)
    finally:
        worker.close()      # first, so nothing is still being recorded when the report is finished
        camera.close()
        reader.close()
        cv2.destroyAllWindows()
        noise_monitor.stop()
        led_client.set_idle()
        led_client.close()
        print("\n  Stopping session …")
        flush(final=True)
        record_research("finish")
        if uploader is not None:
            uploader.finish()
        api.close()
        identity_client.close()
        print("  Done.\n")


if __name__ == "__main__":
    main()
