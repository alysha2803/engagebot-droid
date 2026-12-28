"""Checks that one student is counted once, no camera or models needed:  python -m pytest tests/test_faces.py"""
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from face_embedding import _ARCFACE_TEMPLATE, five_points_from_mediapipe
from face_recognizer import LOOKALIKE_LOOKS, NEW_PERSON_LOOKS, FaceRecognizer
from tracker import Track


def look(person, likeness=0.9):
    """A face embedding that scores `likeness` against look(person, 1.0)."""
    v = np.zeros(64)
    v[person], v[63] = likeness, np.sqrt(1 - likeness ** 2)
    return v


def track():
    return Track(1, (0, 0, 1, 1))


def test_eyes_line_up_with_the_template():
    # A face as it appears in a picture: 33 and 133 belong to the eye on the left, 362 and 263 to the one on the right.
    lm = [SimpleNamespace(x=0.5, y=0.4)] * 478
    for i in (33, 160, 158, 133, 153, 144):
        lm[i] = SimpleNamespace(x=0.3, y=0.3)
    for i in (362, 385, 387, 263, 373, 380):
        lm[i] = SimpleNamespace(x=0.7, y=0.3)
    lm[61], lm[291] = SimpleNamespace(x=0.35, y=0.7), SimpleNamespace(x=0.65, y=0.7)
    points = np.array(five_points_from_mediapipe(lm, 100, 100))
    assert (np.argsort(points[:2, 0]) == np.argsort(_ARCFACE_TEMPLATE[:2, 0])).all()
    assert (np.argsort(points[3:, 0]) == np.argsort(_ARCFACE_TEMPLATE[3:, 0])).all()


def test_a_new_person_needs_several_looks():
    r, t = FaceRecognizer([]), track()
    answers = [r.identify(t, look(1))[0] for _ in range(NEW_PERSON_LOOKS)]
    assert answers == ["unsure"] * (NEW_PERSON_LOOKS - 1) + ["new"]


def test_looks_at_different_faces_are_not_one_new_person():
    r, t = FaceRecognizer([]), track()
    assert all(r.identify(t, look(i % 2, 1.0))[0] == "unsure" for i in range(10))


def test_a_poor_look_at_someone_known_is_not_a_new_person():
    r, t = FaceRecognizer([{"id": "a", "name": "A", "embeddings": [look(1, 1.0)]}]), track()
    assert all(r.identify(t, look(1, 0.4))[0] == "unsure" for _ in range(LOOKALIKE_LOOKS - 1))
    assert r.identify(t, look(1, 0.6))[0] == "known"


def test_a_lookalike_is_a_new_person_after_more_looks():
    r, t = FaceRecognizer([{"id": "a", "name": "A", "embeddings": [look(1, 1.0)]}]), track()
    answers = [r.identify(t, look(1, 0.4))[0] for _ in range(LOOKALIKE_LOOKS)]
    assert answers == ["unsure"] * (LOOKALIKE_LOOKS - 1) + ["new"]


def test_nobody_is_in_two_places_at_once():
    r, t = FaceRecognizer([{"id": "a", "name": "A", "embeddings": [look(1, 1.0)]}]), track()
    assert r.identify(t, look(1), taken={"a"})[0] == "unsure"


def test_a_person_saved_twice_is_one_person():
    twice = [{"id": i, "name": i, "embeddings": [look(1)]} for i in ("p1", "p2")]
    assert FaceRecognizer([], twice).recognize(look(1)).student_id == "p1"
    named = [{"id": "a", "name": "A", "embeddings": [look(1)]}]
    assert FaceRecognizer(named, twice).recognize(look(1)).student_id == "a"
