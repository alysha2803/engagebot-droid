"""
Decides who is who during a lesson, without making the same person twice.

Each tracked student is looked at several times, and the views are averaged before
anything is decided. Then:

  - close enough to someone known  -> it's them
  - clearly like nobody known      -> a new person, but only after NEW_VIEWS good views
  - in between                     -> keep looking; never guess and never create

Two people in the same picture can't be the same person, so nobody is given to two
tracks at once. merge_duplicates() joins copies that slipped through, for example
after someone changed seats.

New people stay on the laptop until the lesson ends (see lesson_store.py).
"""
import os
from collections import deque
from datetime import datetime

import numpy as np

from face_recognizer import LOOKALIKE_LOOKS, MIN_MARGIN, MIN_SCORE, NEW_PERSON_LOOKS, NEW_PERSON_SCORE

# The limits were measured on 113 people, see face_recognizer.py. In the first real lesson
# (28 Dec 2026) different people scored about 0.15, and 95% of them stayed under 0.36.
SAME_PERSON  = float(os.getenv("SAME_PERSON_SCORE", str(MIN_SCORE)))
MERGE_SCORE  = float(os.getenv("MERGE_SCORE", "0.50"))
CLEARLY_NEW  = NEW_PERSON_SCORE      # below this, NEW_VIEWS are enough. Up to SAME_PERSON it takes UNSURE_VIEWS
NEW_VIEWS, NEW_SECONDS, UNSURE_VIEWS = NEW_PERSON_LOOKS, 1.5, LOOKALIKE_LOOKS
# MIN_MARGIN: between two named students closer than this, don't guess
NOT_THEM     = 0.20      # a track whose face scores this low against its own person changed person
LOOK_EVERY, CHECK_EVERY = 0.6, 4.0      # seconds between looks: before and after someone is known
MAX_VIEWS    = 10
TOGETHER_SECONDS = 3     # seen in the same picture for this long = two different people

# Faces saved before this were lined up with the eyes swapped and can't be compared
# with new ones. They stay in the database, but the droid ignores them.
FACES_SINCE = datetime.fromisoformat(os.getenv("FACES_SINCE", "2026-12-29T00:00:00+08:00")).timestamp()


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-8)


class Person:
    def __init__(self, person_id, name, kind, views=(), saved=False):
        self.id, self.name, self.kind, self.saved = person_id, name, kind, saved
        self.views = deque((np.asarray(v, dtype=np.float32) for v in views), maxlen=MAX_VIEWS)
        self.added = []             # views from this lesson, to send to the server afterwards
        self.seconds = set()        # when they were in the picture
        self.picture, self.quality = None, 0.0
        self._last_view = -1e9
        self._refresh()

    def _refresh(self):
        self.centre = _unit(np.mean(self.views, axis=0)) if self.views else None

    def score(self, face):
        return float(self.centre @ face) if self.centre is not None else -1.0

    def add_view(self, view, now=None, gap=0.0):
        if now is not None:
            if now - self._last_view < gap:
                return
            self._last_view = now
        self.views.append(view)
        self.added = (self.added + [view])[-5:]
        self._refresh()


class _Look:
    """What has been seen of one track so far."""

    def __init__(self):
        self.views, self.person, self.began, self.last, self.doubts, self.seen = deque(maxlen=MAX_VIEWS), None, 0.0, -1e9, 0, 0.0
        self.count = 0
        self.picture, self.quality = None, 0.0


class People:
    def __init__(self, students=(), pending=()):
        self._people, self._looks, self._made = {}, {}, 0
        for e in students:
            if e.get("embeddings"):
                self._people[e["id"]] = Person(e["id"], e["name"], "student", e["embeddings"], saved=True)
        for e in pending:
            if e.get("embeddings"):
                self._people[e["id"]] = Person(e["id"], e["name"], "pending", e["embeddings"], saved=True)

    def __len__(self):
        return len(self._people)

    def get(self, person_id):
        return self._people.get(person_id)

    def seen(self):
        """Everyone seen in this lesson."""
        return [p for p in self._people.values() if p.seconds]

    def of(self, track_id):
        look = self._looks.get(track_id)
        return look.person if look else None

    def start_frame(self, now, track_ids):
        """Call once per picture with everyone in it."""
        self._visible = set(track_ids)
        for tid in track_ids:
            look = self._looks.setdefault(tid, _Look())
            look.seen = now
            if look.person:
                look.person.seconds.add(int(now))
        self._looks = {t: k for t, k in self._looks.items() if now - k.seen < 20}

    def wants_look(self, track_id, now):
        look = self._looks[track_id]
        return now - look.last >= (CHECK_EVERY if look.person else LOOK_EVERY)

    def look(self, track_id, view, now, quality=0.0, picture=None, may_create=True):
        """One good view of a track's face. `picture` makes the thumbnail when it's called."""
        look = self._looks[track_id]
        look.last = now
        if look.person:
            self._check(look, view, now, quality, picture)
            return
        if look.views and float(_unit(np.mean(look.views, axis=0)) @ view) < 0.10:
            look.views.clear()      # the track moved on to someone else
            look.count, look.quality, look.picture = 0, 0.0, None
        if not look.views:
            look.began = now
        look.views.append(view)
        look.count += 1
        if quality > look.quality and picture:
            look.picture, look.quality = picture(), quality
        self._decide(look, now, may_create)

    def _check(self, look, view, now, quality, picture):
        person = look.person
        score = person.score(view)
        if score < NOT_THEM:
            look.doubts += 1
            if look.doubts >= 2:
                look.person, look.doubts, look.count = None, 0, 0
                look.picture, look.quality = None, 0.0
                look.views.clear()
            return
        look.doubts = 0
        if score >= SAME_PERSON + 0.10:
            person.add_view(view, now, gap=15)
        if quality > person.quality and picture:
            person.picture, person.quality = picture(), quality

    def _decide(self, look, now, may_create):
        face = _unit(np.mean(look.views, axis=0))
        held = {k.person.id for t, k in self._looks.items() if t in self._visible and k is not look and k.person}
        ranked = sorted(((p.score(face), p) for p in self._people.values()), key=lambda x: -x[0])
        free = [(s, p) for s, p in ranked if p.id not in held]
        best = free[0] if free else (-1.0, None)
        taken = max((s for s, p in ranked if p.id in held), default=-1.0)

        if best[0] >= SAME_PERSON and look.count >= 2 and best[0] >= taken:
            rival = next((s for s, p in free[1:] if p.kind == "student"), -1.0)
            if best[1].kind == "student" and best[0] - rival < MIN_MARGIN:
                return              # two named students look alike from here: wait for a better view
            self._give(look, best[1], now)
            return
        if not may_create or now - look.began < NEW_SECONDS:
            return
        closest = max(best[0], taken)
        clearly = closest < CLEARLY_NEW and look.count >= NEW_VIEWS
        unsure = closest < SAME_PERSON and look.count >= UNSURE_VIEWS
        # Someone else in this very picture looks alike: two people, once that's certain
        lookalike = best[0] < SAME_PERSON <= taken < 0.60 and look.count >= 2 * UNSURE_VIEWS
        if clearly or unsure or lookalike:
            self._made += 1
            person = Person(f"new-{self._made}", f"Person {self._made}", "pending")
            self._people[person.id] = person
            self._give(look, person, now)

    def _give(self, look, person, now):
        for v in list(look.views)[-3:]:
            person.add_view(v)
        if look.quality > person.quality:
            person.picture, person.quality = look.picture, look.quality
        look.person = person
        person.seconds.add(int(now))

    def merge_duplicates(self):
        """Joins people who are the same. Returns [(removed id, kept person)].
        Only people made in this lesson are ever removed, so nothing saved is deleted."""
        done = []
        while True:
            new = [p for p in self._people.values() if not p.saved]
            pairs = [(a.score(b.centre), a, b) for b in new for a in self._people.values()
                     if a is not b and a.centre is not None and len(a.seconds & b.seconds) < TOGETHER_SECONDS]
            pairs = [x for x in pairs if x[0] >= MERGE_SCORE]
            if not pairs:
                return done
            _, keep, gone = max(pairs, key=lambda x: x[0])
            if not keep.saved and len(gone.seconds) > len(keep.seconds):
                keep, gone = gone, keep
            for v in gone.added:
                keep.add_view(v)
            keep.seconds |= gone.seconds
            if gone.quality > keep.quality:
                keep.picture, keep.quality = gone.picture, gone.quality
            for look in self._looks.values():
                if look.person is gone:
                    look.person = keep
            del self._people[gone.id]
            done.append((gone.id, keep))


def usable_faces(students, pending, student_list):
    """Leaves out faces saved with the old eye order. Returns (students, pending, how many were left out)."""
    enrolled = {}
    for s in student_list:
        try:
            enrolled[s["id"]] = datetime.fromisoformat(str(s.get("faceEnrolledAt")).replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    good_s = [s for s in students if enrolled.get(s["id"], 0) >= FACES_SINCE]
    good_p = [p for p in pending if int(p["id"][:8], 16) >= FACES_SINCE]      # a MongoDB id starts with when it was made
    return good_s, good_p, len(students) + len(pending) - len(good_s) - len(good_p)
