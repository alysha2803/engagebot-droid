"""
Reads "Student Behaviour Detection" v6 (Mywork on Roboflow, CC BY 4.0) for train_posture.py:
crowded classrooms, with the droid's reader run on every student.

The dataset is really two collections, labelled differently:
  *_png  a box round the whole student: hand-raising, reading or writing
  *_jpg  boxes round heads (raise_head, bow_head, turn_head, sleep) and objects (book, phone)
So each box is matched to the student it belongs to, and students without a clear match are left out.
"""
import os
import re
import zipfile
from collections import defaultdict
from multiprocessing import Pool

import cv2
import numpy as np

NAMES = ["Using_phone", "bend", "book", "bow_head", "hand-raising", "phone", "raise_head", "reading", "sleep",
         "turn_head", "upright", "writing"]                          # the dataset's class order
# What each behaviour is to the posture model. Writing, a phone and a bowed head all look like reading:
# head down but awake. student_states.py tells phones apart by looking for the phone itself.
POSTURE = {"facing": "looking_forward", "hand": "raising_hand", "reading": "reading", "writing": "reading",
           "phone": "reading", "bowed": "reading", "sleeping": "sleeping", "turned": "turned_around"}
WIDTH, HEIGHT = 1138, 640
MIN_HEIGHT = 45      # pixels; smaller students can't be measured


def place(name):
    """The room a photo was taken in, or for the second collection the video it came from."""
    if name.endswith("_png"):
        return "png" + name[:-7]
    return {8: "roomA", 5: "roomB"}.get(len(name.split("_")[0]), "roomC")


def _photos(archive):
    """{photo name: path in the zip}, once each (the zip also has edited copies)."""
    found = {}
    for path in sorted(archive.namelist()):
        if "/images/" in path and path.endswith((".jpg", ".png")):
            found.setdefault(re.sub(r"\.rf\..*", "", os.path.basename(path)), path)
    return found


def _boxes(archive, path):
    out = []
    for line in archive.read(path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt").decode().splitlines():
        number, *v = line.split()
        v = np.array(v, float)
        if len(v) > 4:                                               # an outline instead of a box
            low, high = v.reshape(-1, 2).min(0), v.reshape(-1, 2).max(0)
        else:
            low, high = v[:2] - v[2:] / 2, v[:2] + v[2:] / 2
        out.append((NAMES[int(number)], (*(low * (WIDTH, HEIGHT)), *(high * (WIDTH, HEIGHT)))))
    return out


def _centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _inside(b, p, pad=0.0):
    return b[0] - pad <= p[0] <= b[2] + pad and b[1] - pad <= p[1] <= b[3] + pad


def _overlap(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def _match_whole_students(students, boxes):
    pairs = sorted(((_overlap(s.box, b), i, j) for i, s in enumerate(students) for j, (_, b) in enumerate(boxes)), reverse=True)
    found, used = {}, set()
    for overlap, i, j in pairs:
        if overlap >= 0.45 and i not in found and j not in used:
            used.add(j)
            found[i] = {"hand-raising": "hand", "reading": "reading", "writing": "writing"}[boxes[j][0]]
    return found


def _match_heads(students, boxes):
    heads, things = defaultdict(list), defaultdict(set)
    for name, b in boxes:
        middle = _centre(b)
        if name in ("sleep", "bow_head", "raise_head", "turn_head"):
            best = None
            for i, s in enumerate(students):
                seen = s.keypoints[:5, 2] >= 0.35
                head = s.keypoints[:5][seen, :2].mean(0) if seen.any() else \
                    np.array([(s.box[0] + s.box[2]) / 2, s.box[1] + 0.25 * (s.box[3] - s.box[1])])
                far = np.hypot(*(head - middle)) / max(b[2] - b[0], 8)
                if far < 0.9 and _inside(s.box, middle) and (best is None or far < best[0]):
                    best = (far, i)
            if best:
                heads[best[1]].append((best[0], name))
        elif name in ("Using_phone", "book", "reading", "phone"):
            near = [(abs(middle[0] - (s.box[0] + s.box[2]) / 2) / (s.box[2] - s.box[0]), i) for i, s in enumerate(students)
                    if _inside(s.box, middle, 0.15 * (s.box[2] - s.box[0]))]
            if near:
                things[min(near)[1]].add(name)
    found = {}
    for i, matches in heads.items():
        name = min(matches)[1]
        if any(n == "sleep" for _, n in matches):
            found[i] = "sleeping"
        elif name == "turn_head":
            found[i] = "turned"
        elif "Using_phone" in things[i]:
            found[i] = "phone"
        elif name == "raise_head":
            found[i] = "facing"
        else:
            found[i] = "reading" if things[i] & {"reading", "book"} else "bowed"
    return found


def _measure(job):
    import torch
    from student_reader import StudentReader, make_features, mirror
    torch.set_num_threads(2)
    cv2.setNumThreads(1)

    class Reader(StudentReader):
        def _read_face(self, s, *rest):
            if s.box[3] - s.box[1] >= MIN_HEIGHT:
                super()._read_face(s, *rest)

    zip_path, photos = job
    reader, rows = Reader(image_size=1152, person_conf=0.25), []
    with zipfile.ZipFile(zip_path) as archive:
        for name, path in photos:
            img = cv2.resize(cv2.imdecode(np.frombuffer(archive.read(path), np.uint8), cv2.IMREAD_COLOR), (WIDTH, HEIGHT))
            students = [s for s in reader.read(img) if s.box[3] - s.box[1] >= MIN_HEIGHT]
            match = _match_whole_students if name.endswith("_png") else _match_heads
            for i, behaviour in match(students, _boxes(archive, path)).items():
                s = students[i]
                flipped = make_features(mirror(s.keypoints, WIDTH), (WIDTH - s.box[2], s.box[1], WIDTH - s.box[0], s.box[3]),
                                        s.pitch, None if s.yaw is None else -s.yaw, s.ear, s.mar)
                rows.append((s.features, flipped, behaviour, place(name)))
    return rows


def load(zip_path, workers):
    """(features, mirrored features, behaviour, place) for every matched student."""
    with zipfile.ZipFile(zip_path) as archive:
        photos = []
        for name, path in _photos(archive).items():
            # roomB is thousands of near-identical moments, so a third is plenty, plus everyone asleep.
            if place(name) == "roomB" and int(name.split("_")[0]) % 3 and all(n != "sleep" for n, _ in _boxes(archive, path)):
                continue
            photos.append((name, path))
    if not photos:
        raise SystemExit(f"No photos found in {zip_path}")
    print(f"Measuring every student in {len(photos)} classroom photos (a few minutes)...")
    with Pool(workers) as pool:
        rows = [r for part in pool.map(_measure, [(zip_path, photos[i::workers]) for i in range(workers)]) for r in part]
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]), np.array([r[3] for r in rows])


def pick(behaviour, where, allowed, most=600, seed=0):
    """At most this many of each behaviour from each place, so one crowded room can't take over."""
    rng, group, keep = np.random.default_rng(seed), np.array([w if w.startswith("room") else "png" for w in where]), []
    for g in sorted(set(group)):
        for b in sorted(set(behaviour)):
            keep += list(rng.permutation(np.where(allowed & (group == g) & (behaviour == b))[0])[:most])
    return np.array(keep, int)
