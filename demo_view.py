"""
The big, clear picture for showing people: python classroom_session.py --demo

Only the drawing is here. What is detected and what is saved don't change.
"""
import cv2
import numpy as np

from droid import EAR_DROWSY, MAR_YAWN

WHITE, GREEN, ORANGE, RED, GREY = (255, 255, 255), (120, 230, 120), (80, 180, 255), (100, 100, 255), (170, 170, 170)
STATE_COLOUR = {"engaged": GREEN, "focused": GREEN, "anxious": ORANGE, "spacing_out": ORANGE, "distracted": RED, "sleepy": RED}
WIDTH = 1280
# Face Mesh point numbers, in drawing order
OUTLINES = {"eye 1": [33, 160, 158, 133, 153, 144], "eye 2": [362, 385, 387, 263, 373, 380],
            "lips": [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91], "mouth": [78, 81, 13, 311, 308, 402, 14, 178]}
PUPILS = [(468, 469), (473, 474)]       # (centre, a point on the edge of the iris)
FACE_POINTS = sorted({i for line in OUTLINES.values() for i in line} | {i for pair in PUPILS for i in pair})
AT = {p: i for i, p in enumerate(FACE_POINTS)}


def text(img, words, x, y, colour=WHITE, size=0.55):
    thick = 2 if size >= 0.6 else 1
    cv2.putText(img, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), thick + 4, cv2.LINE_AA)
    cv2.putText(img, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, thick, cv2.LINE_AA)


def face_points(student, shape):
    if not student.landmarks:
        return None
    h, w = shape[:2]
    return np.array([(student.landmarks[i].x * w, student.landmarks[i].y * h) for i in FACE_POINTS])


def draw_face(frame, face, scale):
    points = (face * scale).astype(int)
    for name, line in OUTLINES.items():
        cv2.polylines(frame, [points[[AT[i] for i in line]]], True, ORANGE if name in ("lips", "mouth") else GREEN, 1, cv2.LINE_AA)
    for centre, edge in PUPILS:
        c, e = points[AT[centre]], points[AT[edge]]
        cv2.circle(frame, tuple(int(v) for v in c), max(2, int(np.hypot(*(c - e)))), (255, 220, 80), 1, cv2.LINE_AA)


def draw(frame, people, t, header, show_face):
    scale = WIDTH / frame.shape[1]
    frame = cv2.resize(frame, None, fx=scale, fy=scale)
    for p in people:
        box, face = p.box(t), p.face(t)
        if box is None:
            continue
        x0, y0, x1, y1 = (int(v * scale) for v in box)
        x, y = max(6, x0 + 8), max(56, y0 + 24)      # below the line along the top
        if show_face and face is not None:
            draw_face(frame, face, scale)
        label = p.labels["state"]
        colour = STATE_COLOUR[label.state] if label.state else GREY
        cv2.rectangle(frame, (x0, y0), (x1, y1), colour, 3)
        text(frame, label.state.replace("_", " ").upper() if label.state else "watching...", x, y + 14, colour, 1.0)
        text(frame, label.reason or "", x, y + 42, WHITE, 0.6)
        text(frame, p.name, x, y + 66, WHITE, 0.6)
        if show_face:
            s = p.student
            text(frame, "face not read" if s.ear is None else
                 f"eyes {'closed or down' if s.ear <= EAR_DROWSY else 'open'}   mouth {'wide open' if s.mar >= MAR_YAWN else 'closed or talking'}",
                 x, y + 88, GREY, 0.5)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 32), (30, 30, 30), -1)
    text(frame, header, 10, 22)
    return frame
