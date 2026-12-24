"""
Decides what each student is doing from the last few seconds, not one frame.

    focused       quietly paying attention: facing forward, or reading / writing
    engaged       actively taking part: hand raised
    distracted    turned away, using a phone, chatting with someone beside them,
                  or looking around again and again
    spacing_out   facing forward but switched off: face propped on a hand, or
                  eyes drooping
    sleepy        head on the desk, eyes closed, yawning
    anxious       POSSIBLE anxiety cues: restless hands or body, touching the
                  face, quick glances. A camera can't tell how someone feels, so
                  treat this as "worth a check", never as a finding.

Posture comes from a small trained model (models/posture_model.json, made by
train_posture.py). It learned from only 5 people,
and on film it called nearly half the students who were facing the camera
"turned around". So when the face can be read, the measured head direction
overrules it. The step from posture to state is a set of rules, below,
because no dataset we have labels states like "anxious" in a classroom.

spacing_out was checked against DAiSEE (1,440 ten-second clips of 109 people,
half engaged, half bored or disengaged). Face on a hand most of the time: 79%
were disengaged (28 clips). Eyes shut 30% of the time or more: 70% (10 clips).
Sitting still means nothing: only 42% of the stillest were disengaged. Models
trained on DAiSEE's faces reached just 62% on new people (guessing is 50%), so
they aren't used. Expect spacing_out to miss many cases: from the outside, it
often looks the same as listening.
"""
import json
import os
from collections import deque

import numpy as np

from body_cues import L_SHOULDER, L_WRIST, MIN_KP_CONF, NOSE, R_SHOULDER, R_WRIST
from student_reader import body_frame

HERE = os.path.dirname(os.path.abspath(__file__))
POSTURE_MODEL = os.path.join(HERE, "models", "posture_model.json")

STATES = ["focused", "engaged", "distracted", "spacing_out", "sleepy", "anxious"]
# For the high / medium / low level the app already uses
STATE_SCORE = {"engaged": 1.0, "focused": 0.85, "anxious": 0.50, "spacing_out": 0.30, "distracted": 0.15, "sleepy": 0.05}

# ── Rules. Change these after looking at `clip_lab.py score` ─────────────────
WINDOW_SECONDS   = 5.0    # how far back to look. 8 was slower to react and no more accurate on film; 4 was less accurate
MIN_SECONDS      = 2.5    # say nothing until a student has been watched this long
HAND_UP_SHARE    = 0.25   # hand up for this share of the window -> engaged
# A wrist this near the middle of the head (shoulder widths) is a hand on the head, not a raised hand:
ON_HEAD          = 0.65   # nearer than this,
BESIDE_HEAD      = 0.55   # less than this to the side,
ABOVE_HEAD       = 0.45   # and less than this above
TURNED_YAW       = 35     # degrees; further than this counts as turned away
TURNED_SHARE     = 0.45   # turned away for this share -> distracted
GLANCE_YAW       = 20     # degrees the head must swing to count as a glance
GLANCES          = 3      # this many swings in a window -> looking around
SLEEP_SHARE      = 0.50   # sleeping posture or closed eyes for this share -> sleepy
EYES_CLOSED      = 0.60   # eyes narrower than this share of the student's own normal
EYES_OPEN        = 0.21   # eyes at least this open (and near the student's own normal) -> awake, even with the head low
LOOK_DOWN        = 8      # degrees below their usual head tilt; eyes look shut when reading, so those frames don't count
YAWN_MAR         = 0.60   # mouth this wide open...
YAWN_SECONDS     = 1.2    # ...for this long is a yawn, not talking
FIDGET_SPEED     = 0.45   # hand / head movement, shoulder widths per second
FACE_TOUCH_SHARE = 0.40
PROP_SHARE       = 0.70   # face resting on a hand for this share, without fidgeting -> spacing out
DROOP_SHARE      = 0.30   # eyes closed for this share -> spacing out (SLEEP_SHARE and up -> sleepy)
MOUTH_MOVES      = 0.04   # mouth opening varies by more than this within 1.5 s -> the mouth is moving
TALKING_SHARE    = 0.40   # mouth moving for this share, with someone close beside them -> chatting.
                          # 1-2% of people sitting quietly reach this (DevEmo+ and DAiSEE clips)
PHONE_SHARE      = 0.40   # phone in hand in this share of the checks -> distracted
FACING_YAW       = 25     # a face measured within this many degrees isn't turned around, whatever the posture model says
HEAD_UP          = 0.33   # nose this far above the shoulders (shoulder widths) -> the head isn't on the desk
HEAD_DOWN        = 25     # degrees; looking down at least this much -> reading / writing
# ─────────────────────────────────────────────────────────────────────────────


class PostureModel:
    """A small neural network saved as plain numbers, so running it needs only numpy."""

    def __init__(self, path=POSTURE_MODEL):
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        self.labels = m["labels"]
        self._mean, self._std = np.array(m["mean"]), np.array(m["std"])
        self._layers = [(np.array(w), np.array(b)) for w, b in m["layers"]]

    def __call__(self, features):
        x = (np.asarray(features) - self._mean) / self._std
        for i, (w, b) in enumerate(self._layers):
            x = w @ x + b
            if i < len(self._layers) - 1:
                x = np.maximum(x, 0)
        e = np.exp(x - x.max())
        return dict(zip(self.labels, (e / e.sum()).tolist()))


class RoomDirection:
    """Which way the class is facing, in degrees from the camera.

    The teacher or board is often to one side of the droid. Everyone watching it
    then looks "turned away" from the camera, so students are compared with the
    direction most of the class shares. Until enough students agree, it's the camera."""

    SECONDS, MIN_STUDENTS, AGREE_WITHIN, AGREE_SHARE = 10.0, 3, 25.0, 0.6

    def __init__(self):
        self._seen = deque()

    def add(self, t, yaws):
        """`yaws` is {student: head yaw in degrees} for one frame."""
        self._seen.extend((t, who, yaw) for who, yaw in yaws.items())
        while self._seen and t - self._seen[0][0] > self.SECONDS:
            self._seen.popleft()

    def value(self):
        each = {}
        for _, who, yaw in self._seen:
            each.setdefault(who, []).append(yaw)
        usual = np.array([np.median(v) for v in each.values()])
        if len(usual) < self.MIN_STUDENTS:
            return 0.0
        middle = float(np.median(usual))
        return middle if np.mean(np.abs(usual - middle) <= self.AGREE_WITHIN) >= self.AGREE_SHARE else 0.0


def beside_someone(students):
    """For each student, whether someone about as near to the camera is right next to them."""
    out = []
    for a in students:
        reach = 0.8 * body_frame(a.keypoints, a.box)[1]
        tall = a.box[3] - a.box[1]
        out.append(any(
            b is not a and 0.5 <= (b.box[3] - b.box[1]) / max(tall, 1) <= 2
            and max(a.box[0], b.box[0]) - min(a.box[2], b.box[2]) <= reach
            and min(a.box[3], b.box[3]) - max(a.box[1], b.box[1]) >= 0.5 * min(tall, b.box[3] - b.box[1]) for b in students))
    return out


class StudentWindow:
    """The last few seconds of one student. Call add() for each frame they are
    seen in, then state() whenever an answer is needed."""

    def __init__(self, seconds=WINDOW_SECONDS):
        self._seconds = seconds
        self._seen = deque()
        self._eyes = deque(maxlen=600)      # this student's own eye opening, for "normal"

    def add(self, t, student, posture, facing=0.0, beside=False):
        """`student` comes from StudentReader, `posture` from PostureModel,
        `facing` from RoomDirection and `beside` from beside_someone()."""
        yaw = None if student.direction is None else student.direction - facing
        kps = student.keypoints
        centre, width = body_frame(kps, student.box)
        posture = dict(posture)
        face_read = student.yaw is not None
        down = face_read and student.pitch >= HEAD_DOWN
        if yaw is not None and ((face_read and abs(yaw) < FACING_YAW) or (abs(facing) >= 15 and abs(yaw) < TURNED_YAW)):
            # The face is measured facing forward, or turned the same way as the class.
            posture["reading" if down else "looking_forward"] += posture["turned_around"]
            posture["turned_around"] = 0.0
        if face_read and abs(student.yaw) < TURNED_YAW:
            shoulders = min(kps[L_SHOULDER, 2], kps[R_SHOULDER, 2]) >= MIN_KP_CONF
            head_up = (centre[1] - kps[NOSE, 1]) / width >= HEAD_UP if shoulders else not down
            normal = self._normal_eyes()
            if head_up or student.ear >= max(EYES_OPEN, 0.8 * normal[0] if normal else 0):
                posture["reading" if down else "looking_forward"] += posture["sleeping"]
                posture["sleeping"] = 0.0
        points = {}
        for i in (NOSE, L_WRIST, R_WRIST):
            if kps[i, 2] >= MIN_KP_CONF:
                points[i] = (kps[i, :2] - centre) / width     # against their own body, so camera movement doesn't count
        head = kps[:5][kps[:5, 2] >= MIN_KP_CONF]
        head = (head[:, :2].mean(0) - centre) / width if len(head) else None
        if not any(i in points and points[i][1] <= 0 and not self._on_head(points[i], head) for i in (L_WRIST, R_WRIST)):
            # A raised hand needs a visible wrist at shoulder height or above, and clear of the head.
            left = 1.0 - posture["raising_hand"]
            posture = {k: 0.0 if k == "raising_hand" else v / max(left, 1e-6) for k, v in posture.items()}
        nose = points.get(NOSE)
        touching = nose is not None and any(
            i in points and np.linalg.norm(points[i] - nose) <= 0.45 for i in (L_WRIST, R_WRIST))
        # Looking down or sideways changes how open the eyes look, so skip those.
        frontal = student.ear is not None and student.pitch < 12 and abs(student.yaw) < 25
        self._seen.append((t, posture, (yaw, student.direction), frontal, (student.ear, student.pitch), student.mar, points, touching, width, student.phone, beside))
        if frontal:
            self._eyes.append((student.ear, student.pitch))
        while self._seen and t - self._seen[0][0] > self._seconds:
            self._seen.popleft()

    @staticmethod
    def _on_head(wrist, head):
        """True when the hand is holding, scratching or propping the head, not raised."""
        if head is None:
            return False
        side, below = wrist - head
        return np.hypot(side, below) < ON_HEAD and abs(side) < BESIDE_HEAD and -below < ABOVE_HEAD

    def _normal_eyes(self):
        """(eye opening, head tilt) when this student's eyes are open, or None if not known yet."""
        if len(self._eyes) < 5:
            return None
        ear, pitch = np.array(self._eyes).T
        usual = np.percentile(ear, 75)
        return float(usual), float(np.median(pitch[ear >= 0.85 * usual]))

    def last_posture(self):
        posture = self._seen[-1][1]
        return max(posture, key=posture.get)

    def measure(self):
        """Plain numbers describing the window, or None if it's too short."""
        s = self._seen
        if len(s) < 4 or s[-1][0] - s[0][0] < MIN_SECONDS:
            return None
        t = np.array([o[0] for o in s])
        share = {k: float(np.mean([o[1][k] for o in s])) for k in s[0][1]}

        yaw, raw = np.array([(np.nan, np.nan) if o[2][1] is None else o[2] for o in s], dtype=float).T
        turned = [o[1]["turned_around"] >= 0.5 or (y == y and abs(y) >= TURNED_YAW) for o, y in zip(s, yaw)]

        normal = self._normal_eyes()
        eyes = [o[4][0] < EYES_CLOSED * normal[0] for o in s
                if normal and o[3] and o[4][1] <= normal[1] + LOOK_DOWN]
        yawn = longest = 0.0
        for a, b in zip(s, list(s)[1:]):
            yawn = yawn + b[0] - a[0] if b[5] is not None and b[5] >= YAWN_MAR else 0.0
            longest = max(longest, yawn)

        return {
            **{f"p_{k}": v for k, v in share.items()},
            "turned": float(np.mean(turned)),
            "glances": self._glances(raw),
            "eyes_closed": float(np.mean(eyes)) if len(eyes) >= max(3, 0.4 * len(s)) else 0.0,
            "yawning": longest >= YAWN_SECONDS,
            "speed": self._speed(s, t),
            "touching_face": float(np.mean([o[7] for o in s])),
            "phone": self._phone([o[9] for o in s if o[9] is not None]),
            "talking": self._talking(t, [o[5] for o in s]),
            "beside": float(np.mean([o[10] for o in s])),
        }

    @staticmethod
    def _talking(t, mouth):
        """Share of the window with a moving mouth. A mouth held open or shut doesn't count."""
        seen = np.array([m is not None for m in mouth])
        if seen.sum() < max(8, 0.4 * len(seen)):
            return 0.0
        t, m = t[seen], np.array([v for v in mouth if v is not None])
        return float(np.mean([np.std(m[np.abs(t - now) <= 0.75]) > MOUTH_MOVES for now in t]))

    @staticmethod
    def _phone(checks):
        """Share of the checks with a phone in hand. One sighting isn't enough."""
        return float(np.mean(checks)) if sum(checks) >= 2 else 0.0

    @staticmethod
    def _glances(yaw):
        """How many times the head swung by GLANCE_YAW or more and changed direction."""
        y = yaw[yaw == yaw]
        if len(y) < 4:
            return 0
        y = np.array([np.median(y[max(0, i - 1):i + 2]) for i in range(len(y))])    # drops one-frame misreads
        swings, going = 0, 0
        low = high = y[0]
        for v in y[1:]:
            if going >= 0 and high - v >= GLANCE_YAW:
                swings, going, low = swings + 1, -1, v
            elif going <= 0 and v - low >= GLANCE_YAW:
                swings, going, high = swings + 1, 1, v
            low, high = min(low, v), max(high, v)
        return swings

    @staticmethod
    def _speed(s, t):
        """Typical head / hand speed in shoulder widths per second. Compares
        points about half a second apart, so detection jitter mostly cancels."""
        speeds = []
        for i in range(len(s)):
            j = int(np.searchsorted(t, t[i] + 0.5))
            if j >= len(s) or t[j] - t[i] > 1.2:
                continue
            both = [k for k in s[i][6] if k in s[j][6]]
            if both:
                move = max(np.linalg.norm(s[j][6][k] - s[i][6][k]) for k in both)
                jitter = 0.03 + 1.5 / s[i][8]      # keypoints wobble by a pixel or two, which is a lot on a small student
                speeds.append(max(0.0, move - jitter) / (t[j] - t[i]))
        return float(np.median(speeds)) if speeds else 0.0

    def state(self):
        """(state, confidence 0-1, reason, all scores), or None if not watched long enough."""
        m = self.measure()
        return decide(m) if m else None


def _ramp(value, start, full):
    """0 below `start`, 1 above `full`, a straight line between."""
    return float(np.clip((value - start) / (full - start), 0, 1))


def decide(m):
    """Turns one window's measurements into a state. Each state gets a score and
    the highest wins; the reason says which measurement decided it."""
    attention = m["p_looking_forward"] + m["p_reading"]
    restless = _ramp(m["speed"], 0.5 * FIDGET_SPEED, 1.5 * FIDGET_SPEED)
    glancing = _ramp(m["glances"], GLANCES - 2, GLANCES + 1)
    touching = _ramp(m["touching_face"], 0.5 * FACE_TOUCH_SHARE, 1.5 * FACE_TOUCH_SHARE)
    propping = _ramp(m["touching_face"], 0.6 * PROP_SHARE, 1.2 * PROP_SHARE) * (1 - restless)
    drooping = _ramp(m["eyes_closed"], 0.5 * DROOP_SHARE, 1.2 * DROOP_SHARE) * (
        1 - _ramp(m["eyes_closed"], 0.8 * SLEEP_SHARE, 1.2 * SLEEP_SHARE))      # shut for longer is sleepy
    chatting = _ramp(m.get("talking", 0), 0.5 * TALKING_SHARE, 1.5 * TALKING_SHARE) * _ramp(m.get("beside", 0), 0.3, 0.7)
    if m["yawning"] or m["p_sleeping"] >= SLEEP_SHARE:
        chatting = 0.0      # a yawn moves the mouth too
    shut = m["eyes_closed"] * (1 - chatting)      # someone talking is squinting or laughing, not asleep
    # One cue alone is normal (people scratch their nose); two together count.
    cues = sorted((restless, glancing, touching), reverse=True)

    scores = {
        # People wave their hands and move about when they chat, so that explains away a hand up or restlessness.
        "engaged": _ramp(m["p_raising_hand"], 0.4 * HAND_UP_SHARE, 1.6 * HAND_UP_SHARE) * (1 - 0.6 * chatting),
        "sleepy": max(_ramp(max(m["p_sleeping"], shut), 0.5 * SLEEP_SHARE, 1.5 * SLEEP_SHARE),
                      0.75 if m["yawning"] else 0.0),
        "distracted": max(_ramp(m["turned"], 0.5 * TURNED_SHARE, 1.5 * TURNED_SHARE),
                          _ramp(m["phone"], 0.5 * PHONE_SHARE, 1.2 * PHONE_SHARE), 0.9 * chatting,
                          0.6 * glancing * (1 - touching)),
        "anxious": 0.9 * (cues[0] + cues[1]) / 2 * (1 - _ramp(m["turned"], 0.4, 0.8)) * (1 - chatting) if cues[1] >= 0.4 else 0.0,
        "spacing_out": 0.85 * attention * max(propping, drooping),
        "focused": 0.7 * attention * (1 - 0.5 * restless),
    }
    state = max(scores, key=scores.get)
    total = sum(scores.values()) or 1.0
    confidence = scores[state] * (0.5 + 0.5 * scores[state] / total)
    reasons = {
        "engaged": "hand raised",
        "sleepy": "yawning" if m["yawning"] else "eyes closed" if m["eyes_closed"] > m["p_sleeping"] else "head down on the desk",
        "distracted": "using a phone" if m["phone"] >= PHONE_SHARE else "talking to a friend" if chatting >= 0.5 else f"turned away {m['turned']:.0%} of the time" if m["turned"] >= 0.5 * TURNED_SHARE else "looking around",
        "anxious": " + ".join(n for n, v in (("restless", restless), ("glancing around", glancing),
                                             ("touching face", touching)) if v >= 0.4),
        "spacing_out": "face resting on a hand" if propping >= drooping else "eyes drooping",
        "focused": "reading or writing" if m["p_reading"] > m["p_looking_forward"] else "facing forward",
    }
    probabilities = {k: round(v / total, 4) for k, v in scores.items()}
    return state, round(float(np.clip(confidence, 0, 1)), 3), reasons[state], probabilities
