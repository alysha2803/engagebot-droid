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
        -> People (people.py): each face is looked at a few times before it's
           decided who it is. Someone nobody knows becomes a new unnamed person
           only after several good views, and copies of the same person are joined.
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

Each recognized student's scores are accumulated independently, saved on this
laptop and sent to the backend in the background (lesson_store.py) as studentEngagements[], same report shape
droid.py already produces (just with N students instead of 1, a new
postureDistribution field, and a class-level noiseDistribution).

Usage:
    python classroom_session.py
    python classroom_session.py --demo     # same session, with big clear labels (F shows the eyes and lips)
"""
import base64
import functools
import os
import sys
import time
from datetime import datetime
from urllib.parse import urlparse

import cv2
import numpy as np
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from droid import (
    classify, score_to_level,
    CAMERA_SOURCE as DEFAULT_CAMERA_SOURCE, EngageBotAPI, wake_backend,
)
from camera_link import find, open_camera
from face_embedding import FaceEmbedder, five_points_from_mediapipe
from lesson_store import Lesson
from people import People, usable_faces
from tracker import IoUTracker
from body_cues import classify_body
from audio_cues import NoiseMonitor
from fusion import class_engagement_summary
from student_reader import PhoneTurns, StudentReader
from student_states import PostureModel, RoomDirection, StudentWindow, beside_someone, STATE_SCORE
from live_view import KEEP_SECONDS, Camera, Label, Shown, Worker
from led_controller import LEDClient
import demo_view
import research_upload

API_BASE               = os.getenv("API_BASE", "http://localhost:5000/api")
CAMERA_SOURCE           = os.getenv("CAMERA_SOURCE", DEFAULT_CAMERA_SOURCE)
DEFAULT_EMAIL           = os.getenv("DROID_EMAIL", "")
DEFAULT_PASSWORD        = os.getenv("DROID_PASSWORD", "")
MAX_FACES               = int(os.getenv("MAX_FACES", "60"))
DETECTOR_SIZE           = int(os.getenv("DETECTOR_SIZE", "960"))   # 640 is faster, but misses people at the back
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
MIN_FACE_SIZE_FOR_RECOGNITION = int(os.getenv("MIN_FACE_SIZE_FOR_RECOGNITION", "40"))   # px
MIN_FACE_SIZE_FOR_NEW_PERSON  = int(os.getenv("MIN_FACE_SIZE_FOR_NEW_PERSON", "48"))    # px, a bit stricter
MAX_YAW_FOR_RECOGNITION       = float(os.getenv("MAX_YAW_FOR_RECOGNITION", "30"))        # degrees

# Someone nobody knows yet becomes a new unnamed person after several good views (see
# people.py), so no photo is needed beforehand.
AUTO_ENROLL_ENABLED    = os.getenv("AUTO_ENROLL_ENABLED", "1") != "0"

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

    def absorb(self, other):
        """Adds what was recorded for the same student under another identity."""
        self.all_scores += other.all_scores
        self.all_distracted += other.all_distracted
        self.ear_samples += other.ear_samples
        self.mar_samples += other.mar_samples
        for mine, theirs in ((self.pose_counts, other.pose_counts), (self.expr_counts, other.expr_counts),
                             (self.posture_counts, other.posture_counts), (self.state_counts, other.state_counts)):
            for k, v in theirs.items():
                mine[k] = mine.get(k, 0) + v
        line = {p["t"]: p for p in other.timeline + self.timeline}
        self.timeline = [line[t] for t in sorted(line)]
        self.last_tl_t = max(self.last_tl_t, other.last_tl_t)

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
    # The saved password isn't printed, because people may be watching the screen.
    password = input(f"Teacher password{' [saved]' if DEFAULT_PASSWORD else ''}: ").strip() or DEFAULT_PASSWORD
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


def fetch_people(api, class_group):
    enrolled = api._client.get(f"/students/class/{class_group}/face-embeddings")
    enrolled.raise_for_status()
    pending = api._client.get(f"/pending-faces/class/{class_group}/embeddings", timeout=60)
    pending.raise_for_status()
    students, faces, old = usable_faces(enrolled.json(), pending.json(), api.students(class_group))
    print(f"  {len(students)} named student(s), {len(faces)} unnamed face(s) known in {class_group}.")
    if old:
        print(f"  {old} face(s) saved before the matching was fixed are ignored. Those students need enrolling again.")
    return People(students, faces)


def _make_thumbnail(frame, bbox, size=96):
    """Small JPEG for a teacher to recognize at a glance when labeling --
    not a biometric template, just a human-review thumbnail."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = bbox
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    side = max(x1 - x0, y1 - y0)       # a square, so the face isn't squashed
    x0, y0 = max(0, min((x0 + x1 - side) // 2, w - side)), max(0, min((y0 + y1 - side) // 2, h - side))
    crop = cv2.resize(frame[y0:y0 + side, x0:x0 + side], (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return base64.b64encode(buf).decode("ascii") if ok else None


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
    demo, show_face = "--demo" in sys.argv[1:], False
    api = EngageBotAPI()
    teacher_name, schedule = setup(api)
    class_group = schedule["classGroup"]

    people = fetch_people(api, class_group)
    if not len(people):
        print(f"  No one known yet in {class_group} -- that's fine, people are told apart from scratch.")
    camera_source = find(CAMERA_SOURCE)      # the Pi's address changes with the Wi-Fi

    pi_base = _pi_base_url(camera_source)
    if pi_base is None:
        print("  [INFO] CAMERA_SOURCE isn't a Pi stream URL -- noise monitoring and the "
              "droid display are disabled for this run (laptop-webcam dev/testing mode).")

    # Before the report is made, so a missing camera doesn't leave an empty one behind
    cap = open_camera(camera_source)
    if not cap.isOpened():
        print(f"ERROR: could not open camera source ({camera_source}).")
        sys.exit(1)

    embedder = FaceEmbedder()
    tracker = IoUTracker()
    reader = StudentReader(image_size=DETECTOR_SIZE)
    posture_model = PostureModel()
    room = RoomDirection()
    phone_turns = PhoneTurns()
    windows = {}   # track id -> (StudentWindow, when last seen)
    noise_monitor = NoiseMonitor(f"{pi_base}/audio.pcm" if pi_base else None)
    noise_monitor.start()
    led_client = LEDClient(pi_base)   # None when no Pi -- LEDClient handles that itself
    aggregators = {}   # student_id -> StudentAggregator
    waiting = {}       # track id -> StudentAggregator, until it's known who they are

    print("  Getting the detection ready ...")
    ok, first = cap.read()
    if ok:
        reader.warm_up(first)

    now = datetime.now()
    lesson = Lesson(API_BASE, dict(api._client.headers), {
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
    report_id = lesson.report_id
    start_ts = time.time()
    last_flush = start_ts
    led_client.set_starting()
    print(f"  {'Report created' if report_id else 'Recording on this laptop'}. Press Q in the camera window to stop.\n")

    # Off unless RESEARCH_UPLOAD=1 in .env -- see research_upload.py
    recorder, uploader = None, None
    if research_upload.is_enabled() and not report_id:
        print("  Research upload: off for this lesson (no connection to the server).")
    elif research_upload.is_enabled():
        try:
            class_students = api.students(class_group)
        except Exception as exc:
            print(f"  [WARN] Research upload: off for this lesson, couldn't get the class list ({exc}).")
        else:
            recorder, uploader = research_upload.start(
                API_BASE, DROID_API_KEY, report_id, class_group, class_students, noise_monitor, DROID_ID, camera_source)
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
        for gone, kept in people.merge_duplicates():
            if gone in aggregators:
                aggregators.setdefault(kept.id, StudentAggregator(kept.id, kept.name)).absorb(aggregators.pop(gone))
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
        seen = [p for p in (people.get(i) for i in aggregators) if p]
        faces = [{"id": p.id, "views": [v.tolist() for v in p.added], "picture": p.picture} for p in seen if not p.saved]
        known = [{"id": p.id, "kind": p.kind, "sent": 0, "views": [v.tolist() for v in p.added[-3:]]} for p in seen if p.saved and p.added]
        print(f"  [{'FINAL' if final else 'SAVED'}]  {len(engagements)} student(s)  class_avg={summary['avgScore']}%  breakdown={summary['breakdown']}")
        if final:
            lesson.finish(patch, faces, known)
        else:
            lesson.save(patch, faces, known)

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
        people.start_frame(now_ts, [tr.id for tr in tracks])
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

            if face_quality_ok and people.wants_look(track.id, now_ts):
                view = embedder.embed_from_frame(frame, five_points_from_mediapipe(lm, w, h))
                if view is not None:
                    size = min(face_box[2] - face_box[0], face_box[3] - face_box[1])
                    people.look(track.id, view, now_ts, quality=size * np.cos(np.radians(st.yaw)),
                                picture=functools.partial(_make_thumbnail, frame, face_box),
                                may_create=AUTO_ENROLL_ENABLED and size >= MIN_FACE_SIZE_FOR_NEW_PERSON)
            who = people.of(track.id)
            track.student_id, track.student_name = (who.id, who.name) if who else (None, None)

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

            if answer and not who:
                waiting.setdefault(track.id, StudentAggregator(None, None)).record(elapsed, score, state, posture, face)
            if who:
                agg = aggregators.get(who.id)
                if agg is None and (answer or track.id in waiting):
                    agg = aggregators[who.id] = StudentAggregator(who.id, who.name)
                if track.id in waiting:      # what was seen before they were recognised is theirs too
                    agg.absorb(waiting.pop(track.id))
                if answer:
                    agg.record(elapsed, score, state, posture, face)

                person = record_research("person_id", who.id if who.saved else f"{report_id}-{who.id}", who.kind == "pending")
                if lm is not None:
                    record_research("add_face", person, rgb, face_box, st.pitch, st.yaw)
                record_research("add_body", person, st.keypoints, st.box, posture)

            found[track.id] = (st, track.student_name or "Unknown", state, answer[2] if answer else "",
                               demo_view.face_points(st, frame.shape) if demo else None)

        for tid in [k for k in waiting if k not in windows]:
            del waiting[tid]      # left without ever being recognised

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

    stream = str(camera_source).startswith("http")
    camera = Camera(str(camera_source), cap, mirror=True, reopen=(lambda: open_camera(find(CAMERA_SOURCE))) if stream else None)
    worker = Worker(camera, process)
    shown, header = {}, "Starting ..."      # track id -> Shown
    last_result = last_frame = 0
    last_shot = None
    title = "EngageBot  [Q = stop, F = face]" if demo else "EngageBot Classroom Session  [Q = stop]"
    try:
        while True:
            if worker.error:
                raise worker.error
            if camera.ended:
                print("Camera read failed -- stopping.")
                break
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("f"), ord("F")):
                show_face = not show_face
            if camera.lost and last_shot is not None:
                picture = last_shot.copy()
                cv2.rectangle(picture, (0, 0), (picture.shape[1], 34), _COL_RED, -1)
                cv2.putText(picture, "Camera connection lost. Reconnecting ...", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, _COL_WHITE, 2)
                cv2.imshow(title, picture)
                time.sleep(0.05)
                continue
            number, shot = camera.at(camera.now() - worker.delay)
            if shot is None or number == last_frame:
                time.sleep(0.003)
                continue
            last_frame, (t, frame) = number, shot
            last_shot = frame
            count, result = worker.newest()
            if count != last_result:
                last_result = count
                when, (header, found) = result
                for tid, (st, name, state, reason, face) in found.items():
                    person = shown.setdefault(tid, Shown())
                    person.found(when, st, face)
                    person.name = name
                    person.labels.setdefault("state", Label()).update(when, state, reason)
            Shown.keep = max(KEEP_SECONDS, min(4.0, 2.5 / max(worker.per_second, 0.1)))
            shown = {tid: p for tid, p in shown.items() if t - p.seen <= Shown.keep}

            if demo:
                cv2.imshow(title, demo_view.draw(frame, shown.values(), t, header, show_face))
                continue

            frame = frame.copy()      # the worker may still be reading the original
            for person in shown.values():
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
            cv2.imshow(title, frame)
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
        print("  Done.\n")


if __name__ == "__main__":
    main()
