"""Quick checks, no camera, models or internet needed:  python -m pytest tests/test_people.py"""
import json
import os
import sys

import httpx
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lesson_store
from people import People, usable_faces

RNG = np.random.default_rng(1)


def face():
    v = RNG.normal(size=512)
    return v / np.linalg.norm(v)


def view(person, noise=0.9):       # two single views of one person score about 0.55
    v = person + noise * face()
    return (v / np.linalg.norm(v)).astype(np.float32)


def watch(people, who, start=0.0, seconds=8, fps=4):
    """`who` is {track id: face}."""
    for i in range(int(seconds * fps)):
        now = start + i / fps
        people.start_frame(now, list(who))
        for tid, f in who.items():
            if people.wants_look(tid, now):
                people.look(tid, view(f), now, quality=60, picture=lambda: "jpg")


def test_forty_people_stay_forty():
    people, faces = People(), [face() for _ in range(40)]
    for again in range(5):         # everyone is lost and found again with a new track
        watch(people, {again * 100 + i: f for i, f in enumerate(faces)}, start=again * 30)
    people.merge_duplicates()
    assert len(people.seen()) == 40


def test_one_bad_look_makes_nobody():
    people = People()
    people.start_frame(0, [1])
    people.look(1, view(face()), 0)
    assert not people.seen() and people.of(1) is None


def test_named_student_is_recognised():
    f = face()
    people = People(students=[{"id": "s1", "name": "Aina", "embeddings": [view(f), view(f)]}])
    watch(people, {1: f, 2: face()})
    assert people.of(1).name == "Aina" and people.of(2).name != "Aina"


def test_two_people_in_one_picture_are_never_the_same():
    a = face()
    twin = a + 0.9 * face()
    twin /= np.linalg.norm(twin)
    people = People()
    watch(people, {1: a, 2: twin}, seconds=20)
    assert people.of(1) is None or people.of(2) is None or people.of(1) is not people.of(2)
    before = len(people.seen())
    people.merge_duplicates()
    assert len(people.seen()) == before


def test_track_that_jumps_to_someone_else():
    a, b = face(), face()
    people = People()
    watch(people, {1: a}, seconds=8)
    first = people.of(1)
    watch(people, {1: b}, start=8, seconds=25)
    assert people.of(1) is not None and people.of(1) is not first


def test_copies_are_joined_and_saved_people_kept():
    f = face()
    people = People(pending=[{"id": "p1", "name": "Unlabeled-1", "embeddings": [view(f, 0.5)] * 3}])
    people._people["new-9"] = type(people.get("p1"))("new-9", "Person 9", "pending", [view(f, 0.5)] * 3)
    people.get("new-9").seconds, people.get("p1").seconds = {50, 51, 52, 53}, {1}
    (gone, kept), = people.merge_duplicates()
    assert gone == "new-9" and kept.id == "p1" and kept.seconds == {1, 50, 51, 52, 53}


def test_faces_saved_with_the_old_eye_order_are_left_out():
    old, new = "6b32075260e259fb42476c56", "6b340000" + "0" * 16
    s, p, left_out = usable_faces(
        [{"id": "a"}, {"id": "b"}, {"id": "c"}], [{"id": old}, {"id": new}],
        [{"id": "a", "faceEnrolledAt": "2026-12-20T08:00:00.000Z"}, {"id": "b", "faceEnrolledAt": "2026-12-30T08:00:00.000Z"}, {"id": "c"}])
    assert [x["id"] for x in s] == ["b"] and [x["id"] for x in p] == [new] and left_out == 3


# ── saving and sending ──────────────────────────────────────────────────────

class Server:
    def __init__(self):
        self.down, self.calls, self.fail_after = False, [], None

    def __call__(self, request):
        if self.down or (self.fail_after is not None and len(self.calls) >= self.fail_after):
            raise httpx.ConnectError("no internet")
        self.calls.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"id": f"id{len(self.calls)}", "name": f"Unlabeled-{len(self.calls)}"})


CREATE = {"classGroup": "X", "date": "2026-12-30", "startTime": "08:00"}
PATCH = {"status": "completed", "studentEngagements": [{"studentId": "new-1", "studentName": "Person 1", "timeline": []}]}


def faces():
    return [{"id": "new-1", "views": [[0.1], [0.2], [0.3]], "picture": "jpg"}]


@pytest.fixture
def server(monkeypatch, tmp_path):
    s, real = Server(), httpx.Client
    monkeypatch.setattr(lesson_store, "FOLDER", str(tmp_path))
    monkeypatch.setattr(lesson_store.httpx, "Client", lambda **k: real(transport=httpx.MockTransport(s), base_url="http://x/api"))
    monkeypatch.setattr(lesson_store.time, "sleep", lambda _: None)
    return s


def test_whole_lesson_without_internet_is_kept_then_sent_once(server, tmp_path):
    server.down = True
    lesson = lesson_store.Lesson("", {}, CREATE)
    lesson.save(PATCH, faces(), [])
    assert not lesson.finish(PATCH, faces(), [], wait=0)
    file, = tmp_path.glob("*.json")
    data = json.loads(file.read_text())
    client = lesson_store.httpx.Client()
    server.down, server.fail_after = False, 3       # drops again in the middle of sending
    assert not lesson_store._keep_trying(client, str(file), data, 0)
    server.fail_after = None
    assert lesson_store._keep_trying(client, str(file), json.loads(file.read_text()), 0)
    paths = [c[1] for c in server.calls]
    assert paths.count("/api/reports") == 1 and paths.count("/api/pending-faces") == 1 and sum("grow" in p for p in paths) == 2
    assert server.calls[-1][2]["studentEngagements"][0]["studentId"] == "id2"
    assert not list(tmp_path.glob("*"))


def test_long_lesson_fits_the_server_limit():
    line = [{"t": t, "score": 50} for t in range(0, 7200, 5)]
    big = {"studentEngagements": [{"studentId": str(i), "timeline": line} for i in range(60)]}
    small = lesson_store._fitting(big)
    assert len(json.dumps(small)) <= lesson_store.MAX_BYTES and len(small["studentEngagements"][0]["timeline"]) > 100
