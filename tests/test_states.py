"""Quick checks, no camera or models needed:  python -m pytest tests/test_states.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from droid import _HEAD_3D, _HEAD_LAND_IDS, _head_pose
from student_reader import PhoneTurns, Point, Student
from live_view import HOLD_SECONDS, Label
from student_states import RoomDirection, StudentWindow, beside_someone

POSTURES = ["looking_forward", "raising_hand", "reading", "sleeping", "turned_around"]


def student(yaw=0.0, pitch=0.0, ear=0.3, mar=0.0, wrist=(150, 330), nose=(200, 100)):
    k = np.zeros((17, 3))
    k[:7] = [[*nose, 1], [210, 92, 1], [190, 92, 1], [225, 95, 1], [175, 95, 1], [260, 180, 1], [140, 180, 1]]
    k[9], k[10] = [250, 330, 1], [*wrist, 1]
    return Student((100, 60, 300, 360), k, landmarks=[], pitch=pitch, yaw=yaw, ear=ear, mar=mar, direction=yaw)


def hidden_face():      # head down on the desk, so Face Mesh finds nothing
    s = student()
    s.landmarks = s.pitch = s.yaw = s.ear = s.mar = s.direction = None
    return s


def watch(make, posture="looking_forward", seconds=8, facing=0.0, fps=5):
    w = StudentWindow()
    for i in range(int(seconds * fps) + 1):
        name = posture(i / fps) if callable(posture) else posture
        w.add(i / fps, make(i / fps), {p: 0.92 if p == name else 0.02 for p in POSTURES}, facing)
    return w.state()


def sway(t):        # the small movements of someone awake and listening
    return (200 + 14 * np.sin(2.2 * t), 100)


def test_states():
    assert watch(lambda t: student(nose=sway(t)))[0] == "focused"
    assert watch(lambda t: student(pitch=25, nose=sway(t)), "reading")[0] == "focused"
    assert watch(lambda t: student(wrist=(130, 90)), "raising_hand")[0] == "engaged"
    assert watch(lambda t: student(nose=sway(t)), "raising_hand")[0] != "engaged"      # the hand is on the desk
    assert watch(lambda t: student(yaw=55), "turned_around")[0] == "distracted"
    assert watch(lambda t: hidden_face(), "sleeping")[0] == "sleepy"
    assert watch(lambda t: student(wrist=(190, 130)))[0] == "spacing_out"      # face resting on a hand
    assert watch(lambda t: student())[0] == "focused"                          # sitting still is just listening
    fidgeting = lambda t: student(yaw=28 * np.sign(np.sin(3 * t)), wrist=(190 + 60 * np.sin(5 * t), 120))
    assert watch(fidgeting)[0] == "anxious"


def test_a_measured_face_overrules_the_posture_guess():
    assert watch(lambda t: student(nose=sway(t)), "turned_around")[0] == "focused"
    assert watch(lambda t: student(nose=sway(t)), "sleeping")[0] == "focused"
    assert watch(lambda t: hidden_face(), "turned_around")[0] == "distracted"
    assert watch(lambda t: student(nose=(200, 165)), "sleeping")[0] == "focused"    # head low but eyes open: writing
    assert watch(lambda t: student(nose=(200, 165), ear=0.12), "sleeping")[0] == "sleepy"      # head low and eyes shut


def test_a_hand_on_the_head_is_not_a_raised_hand():
    raised = [(130, 90), (120, -20), (165, 20)]                # beside the face, straight up, up and over the head
    on_head = [(172, 105), (175, 75), (195, 60)]               # holding the side, scratching, on top
    for wrist in raised:
        assert watch(lambda t: student(wrist=wrist), "raising_hand")[0] == "engaged", wrist
    for wrist in on_head:
        assert watch(lambda t: student(wrist=wrist, nose=sway(t)), "raising_hand")[0] != "engaged", wrist


def test_phone_in_hand_is_distracted():
    def reading(t, phone):
        s = student(pitch=30, nose=sway(t))
        s.phone = phone(t) if round(t * 5) % 5 == 0 else None
        return s
    state, _, reason, _ = watch(lambda t: reading(t, lambda t: True), "reading")
    assert (state, reason) == ("distracted", "using a phone")
    assert watch(lambda t: reading(t, lambda t: False), "reading")[0] == "focused"
    assert watch(lambda t: reading(t, lambda t: t == 3), "reading")[0] == "focused"      # one sighting could be a mistake


def test_too_short_to_say():
    assert watch(lambda t: student(), seconds=2) is None


def test_eyes_are_compared_with_the_students_own_normal():
    # Naturally narrow eyes that never change: awake. Under the old fixed limit (0.22) this was "drowsy".
    assert watch(lambda t: student(ear=0.18, nose=sway(t)))[0] == "focused"
    # Wide eyes that then stay shut
    assert watch(lambda t: student(ear=0.30 if t < 3 else 0.10))[0] == "sleepy"


def test_looking_down_to_read_is_not_closed_eyes():
    down = lambda t: int(t) % 3 > 0
    assert watch(lambda t: student(ear=0.13 if down(t) else 0.30, pitch=10 if down(t) else -6, nose=sway(t)))[0] == "focused"


def test_facing_the_teacher_off_to_one_side_is_not_distracted():
    room = RoomDirection()
    for i in range(20):
        room.add(i / 5, {"a": 48.0, "b": 52.0, "c": 50.0, "d": -10.0})
    assert abs(room.value() - 49) < 3
    turned = lambda t: student(yaw=50, nose=sway(t))
    assert watch(turned, "turned_around", facing=room.value())[0] == "focused"
    assert watch(turned, "turned_around", facing=0.0)[0] == "distracted"


def test_room_direction_needs_agreement():
    room = RoomDirection()
    room.add(0, {"a": 50.0, "b": 52.0})
    assert room.value() == 0
    room.add(0, {"c": -40.0, "d": 0.0})
    assert room.value() == 0


def test_every_state_reports_probabilities():
    state, confidence, reason, chances = watch(lambda t: student(nose=sway(t)))
    assert 0 <= confidence <= 1 and reason and abs(sum(chances.values()) - 1) < 0.01 and max(chances, key=chances.get) == state


def test_head_angle_is_the_same_anywhere_in_the_picture():
    w, h = 1280, 720
    model = -_HEAD_3D * [1, 1, 1.45]
    a = np.radians(30)
    turned = model @ np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]]).T
    angles = []
    for x, y in ((640, 360), (150, 600), (1150, 150)):
        lm = {i: Point((x + p[0] * 0.2) / w, (y + p[1] * 0.2) / h, 0) for i, p in zip(_HEAD_LAND_IDS, turned)}
        angles.append(_head_pose(lm, w, h))
    assert np.allclose(angles, angles[0], atol=0.01)
    assert abs(abs(angles[0][1]) - 30) < 1 and abs(angles[0][0]) < 1


def chat(mouth, beside, **kw):
    w = StudentWindow()
    for i in range(41):
        t = i / 5
        w.add(t, student(nose=sway(t), mar=mouth(t), **kw), {p: 0.92 if p == "looking_forward" else 0.02 for p in POSTURES}, 0.0, beside)
    return w.state()


def test_chatting_with_a_neighbour_is_distracted():
    talking = lambda t: 0.12 + 0.12 * np.sin(9 * t)
    assert chat(talking, True)[0] == "distracted" and chat(talking, True)[2] == "talking to a friend"
    assert chat(talking, False)[0] == "focused"               # nobody beside them: could be answering the teacher
    assert chat(lambda t: 0.02, True)[0] == "focused"         # quiet beside a friend
    assert chat(lambda t: 0.3, True)[0] == "focused"          # mouth just hanging open
    assert chat(lambda t: 0.8 if 3 < t < 6 else 0.02, True)[0] == "sleepy"      # a yawn


def test_beside_someone():
    a, b, c = student(), student(), student()
    b.box, c.box = (310, 60, 510, 360), (900, 60, 1100, 360)
    assert beside_someone([a, b, c]) == [True, True, False]


def test_phone_checks_take_turns():
    class Track:
        def __init__(self, i):
            self.id = i
    tracks, turns, seen = [Track(i) for i in range(12)], PhoneTurns(), []
    for i in range(50):      # 5 seconds, 10 frames a second
        picked = turns.pick(i / 10, tracks, list(range(12)))
        assert len(picked) <= 3
        seen += picked
    assert all(4 <= seen.count(s) <= 5 for s in range(12))


def test_label_ignores_blips():
    label = Label()
    label.update(0.0, "focused", "")
    label.update(1.0, "engaged", "")
    label.update(1.2, "focused", "")
    label.update(3.0, "engaged", "")
    assert label.state == "focused"
    label.update(3.0 + HOLD_SECONDS, "engaged", "")
    assert label.state == "engaged"
