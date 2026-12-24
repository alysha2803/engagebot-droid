"""
Tests the droid on many videos at once. Three commands:

    python clip_lab.py run              every video in clips/, all in one go
    python clip_lab.py label            label the students, one key press each
    python clip_lab.py score            accuracy, F1 and what gets mixed up

`run` needs no cutting or scene picking: it finds camera cuts itself, follows
each student, and splits them into moments of up to 8 seconds. Results go to
clip_results/: moments.csv, and a copy of each video with the states drawn on.

Films also show people the droid would never judge: walking in corridors,
standing, or filmed from behind. Those are left out and counted, so the score is
about seated students seen from the front, as in the droid's real position.

`label` opens a page on this computer only. It never shows what the droid
answered, so the droid can't influence the labels. Two people can label
separately (--name); `score` then also reports how often they agreed.

The previews show faces: use this for clips you may use, never for real students.
"""
import argparse
import csv
import json
import os
import re
import threading
import time
import webbrowser
from collections import Counter, defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing import Pool

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "clip_results")
VIDEO_TYPES = (".mp4", ".mkv", ".avi", ".mov", ".webm")
MOMENT_SECONDS = 8.0      # longest moment to label. Changing it renumbers the moments, so old labels would no longer match
SAMPLE_FPS = 5
MIN_PERSON_HEIGHT = 0.15     # of the picture; smaller people are background
PERSON_CHANGED = 0.42        # colour change within a second (0-1) that means it's someone else
MAX_SHAPE = 1.9              # taller than this for their width -> standing, not seated
MIN_FRONT_SHARE = 0.4        # face side visible for less than this -> filmed from behind
PREVIEW_FRAMES, PREVIEW_HEIGHT = 8, 260
FIELDS = ["id", "video", "person", "start", "end", "state", "confidence", "reason", "face_seen"]
LABELS = ["focused", "engaged", "distracted", "spacing_out", "sleepy", "anxious"]
COLOURS = {"focused": (120, 205, 50), "engaged": (60, 230, 60), "distracted": (60, 80, 220),
           "spacing_out": (0, 165, 255), "sleepy": (200, 90, 160), "anxious": (0, 220, 255)}


# ── run ──────────────────────────────────────────────────────────────────────

class _Moment:
    """One student, followed for up to a window's length."""

    def __init__(self, person, t):
        self.person, self.start, self.end = person, t, t
        self.crops, self.answer, self.face_seen, self.measures = [], None, 0, None
        self.shapes, self.front = [], []


def _crop(frame, box):
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box
    px, py = int(0.15 * (x1 - x0)), int(0.10 * (y1 - y0))
    part = frame[max(0, y0 - py):min(h, y1 + py), max(0, x0 - px):min(w, x1 + px)]
    scale = PREVIEW_HEIGHT / part.shape[0]
    return cv2.resize(part, (max(1, int(part.shape[1] * scale)), PREVIEW_HEIGHT), interpolation=cv2.INTER_AREA)


def _colours(frame, box):
    """The colours of one person, to notice when a fade or pan swaps them for someone else."""
    x0, y0, x1, y1 = (max(0, v) for v in box)
    hsv = cv2.cvtColor(cv2.resize(frame[y0:y1, x0:x1], (64, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256])
    return hist / hist.sum()


def _preview(crops):
    """A strip of evenly spaced frames, which the page plays as a loop."""
    pick = [crops[int(i)] for i in np.linspace(0, len(crops) - 1, PREVIEW_FRAMES)]
    width = int(np.median([c.shape[1] for c in pick]))
    strip = np.hstack([cv2.resize(c, (width, PREVIEW_HEIGHT)) for c in pick])
    return cv2.imencode(".jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


def process(job):
    """Runs one video. Returns (video name, moments, seconds of video, error, (standing, behind))."""
    path, out, threads = job
    name = os.path.splitext(os.path.basename(path))[0]
    try:
        import torch
        cv2.setNumThreads(1)
        from run_on_video import CutDetector
        from student_reader import StudentReader
        from student_states import MIN_SECONDS, PostureModel, RoomDirection, StudentWindow, beside_someone
        from tracker import IoUTracker

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return name, [], 0, "this file can't be opened (an incomplete download?)", (0, 0)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, round(fps / SAMPLE_FPS))
        reader, posture, cuts, tracker = StudentReader(), PostureModel(), CutDetector(), IoUTracker()
        room = RoomDirection()
        tracker.MAX_MISSED = SAMPLE_FPS
        reader.read(np.zeros((360, 640, 3), np.uint8))
        torch.set_num_threads(threads)      # after the first run, because ultralytics sets its own number then
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "video"
        looks, phones_at = {}, -1.0
        windows = {}      # one per person for as long as they're followed, like the live session
        open_moments, done, writer, i = {}, [], None, -1

        def close(key):
            m = open_moments.pop(key)
            if m.end - m.start >= MIN_SECONDS and m.answer:
                done.append(m)

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            t = i / fps
            if cuts.is_cut(frame):
                tracker.reset()
                room, windows = RoomDirection(), {}
                for key in list(open_moments):
                    close(key)
            if i % step:
                continue
            h, w = frame.shape[:2]
            students = [s for s in reader.read(frame) if s.readable and s.box[3] - s.box[1] >= MIN_PERSON_HEIGHT * h]
            tracks = tracker.update([s.box for s in students])
            room.add(t, {k.id: s.direction for s, k in zip(students, tracks) if s.direction is not None})
            facing = room.value()
            if t - phones_at >= 1.0:
                reader.check_phones(frame, students)
                phones_at = t
            clean, drawn = frame.copy(), []
            for s, track, beside in zip(students, tracks, beside_someone(students)):
                look = looks.setdefault(track.id, deque())
                look.append((t, _colours(clean, s.box)))
                while t - look[0][0] > 1.0:
                    look.popleft()
                if cv2.compareHist(look[0][1], look[-1][1], cv2.HISTCMP_BHATTACHARYYA) > PERSON_CHANGED:
                    looks[track.id] = deque([look[-1]])
                    windows.pop(track.id, None)
                    if track.id in open_moments:
                        close(track.id)
                m = open_moments.get(track.id)
                if m and t - m.start > MOMENT_SECONDS:
                    close(track.id)
                    m = None
                if m is None:
                    m = open_moments[track.id] = _Moment(track.id, t)
                window = windows.setdefault(track.id, StudentWindow())
                window.add(t, s, posture(s.features), facing, beside)
                m.end, m.answer, m.measures = t, window.state(), window.measure()
                m.face_seen += s.landmarks is not None
                m.shapes.append((s.box[3] - s.box[1]) / max(1, s.box[2] - s.box[0]))
                seen = s.keypoints[:3, 2] >= 0.5       # nose and eyes; hidden when the head is on the desk too
                m.front.append((seen[0] and seen[1:].any()) or window.last_posture() == "sleeping")
                m.crops.append(_crop(clean, s.box))
                drawn.append((s.box, m.answer))
            for key in [k for k, m in open_moments.items() if t - m.end > 1.0]:
                close(key)

            for (x0, y0, x1, y1), answer in drawn:
                state = answer[0] if answer else None
                colour = COLOURS.get(state, (150, 150, 150))
                cv2.rectangle(frame, (x0, y0), (x1, y1), colour, 2)
                if state:
                    text = f"{state.replace('_', ' ')} {answer[1]:.0%}"
                    cv2.rectangle(frame, (x0, max(0, y0 - 20)), (x0 + 10 * len(text), max(20, y0)), (30, 30, 30), -1)
                    cv2.putText(frame, text, (x0 + 3, max(15, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
            if writer is None:
                writer = cv2.VideoWriter(os.path.join(out, f"{slug}_states.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps / step, (w, h))
            writer.write(frame)

        for key in list(open_moments):
            close(key)
        cap.release()
        reader.close()
        if writer is not None:
            writer.release()

        standing = [m for m in done if np.median(m.shapes) > MAX_SHAPE]
        behind = [m for m in done if m not in standing and np.mean(m.front) < MIN_FRONT_SHARE]
        done = [m for m in done if m not in standing and m not in behind]
        rows = []
        for n, m in enumerate(sorted(done, key=lambda m: (m.start, m.person)), 1):
            state, confidence, reason, _ = m.answer
            row = {"id": f"{slug}_{n:03d}", "video": name, "person": m.person, "start": round(m.start, 1), "end": round(m.end, 1),
                   "state": state, "confidence": confidence, "reason": reason,
                   "face_seen": round(m.face_seen / len(m.crops), 2),
                   "measures": m.measures}
            with open(os.path.join(out, "previews", row["id"] + ".jpg"), "wb") as f:
                f.write(_preview(m.crops))
            rows.append(row)
        return name, rows, (i + 1) / fps, None, (len(standing), len(behind))
    except Exception as exc:
        return name, [], 0, f"{type(exc).__name__}: {exc}", (0, 0)


def run(args):
    videos = []
    for p in args.input:
        if os.path.isdir(p):
            videos += [os.path.join(p, f) for f in sorted(os.listdir(p)) if f.lower().endswith(VIDEO_TYPES)]
        elif os.path.isfile(p):
            videos.append(p)
        else:
            raise SystemExit(f"Can't find {p}")
    if not videos:
        raise SystemExit(f"No videos in {', '.join(args.input)}. Put them there and run this again.")
    os.makedirs(os.path.join(args.out, "previews"), exist_ok=True)
    workers = min(args.workers, len(videos))
    threads = max(1, round((os.cpu_count() or 4) * 0.6 / workers))     # leaves the laptop usable
    print(f"Running {len(videos)} video(s), {workers} at a time...")
    began, rows, length, left_out = time.time(), [], 0, np.zeros(2, int)
    jobs = sorted(((v, args.out, threads) for v in videos), key=lambda j: -os.path.getsize(j[0]))
    with Pool(workers) as pool:
        for name, found, seconds, error, out_counts in pool.imap_unordered(process, jobs):
            print(f"  {name}: " + (f"SKIPPED, {error}" if error else f"{len(found)} moments, "
                  + (", ".join(f"{k} {v}" for k, v in Counter(r["state"] for r in found).most_common()) or "no students found")), flush=True)
            rows += found
            length += seconds
            left_out += out_counts
    rows.sort(key=lambda r: r["id"])
    with open(os.path.join(args.out, "measures.json"), "w", encoding="utf-8") as f:
        json.dump({r["id"]: r.pop("measures") for r in rows}, f)
    _write_csv(os.path.join(args.out, "moments.csv"), FIELDS, rows)
    print(f"\n{len(rows)} moments from {length / 60:.0f} minutes of video, in {(time.time() - began) / 60:.1f} minutes.")
    print(f"Left out: {left_out[0]} standing or walking, {left_out[1]} filmed from behind.")
    print(f"Watch the results: {args.out}\nNext: python clip_lab.py label")


# ── files ────────────────────────────────────────────────────────────────────

def _write_csv(path, fields, rows):
    temp = path + ".tmp"
    with open(temp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    try:
        os.replace(temp, path)
    except PermissionError:
        raise SystemExit(f"Close {path} in Excel, then run this again.")


def _read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _moments(out):
    path = os.path.join(out, "moments.csv")
    if not os.path.exists(path):
        raise SystemExit("No results yet. Run this first: python clip_lab.py run")
    return _read_csv(path)


def _pick(moments, limit):
    """Up to `limit` moments, taken evenly from every video and predicted state,
    so rare states get labelled too. The same choice every time."""
    groups = defaultdict(list)
    for m in moments:
        groups[(m["video"], m["state"])].append(m)
    rng = np.random.default_rng(0)
    for g in groups.values():
        rng.shuffle(g)
    picked = []
    while len(picked) < limit and any(groups.values()):
        for key in sorted(groups):
            if groups[key] and len(picked) < limit:
                picked.append(groups[key].pop())
    order = rng.permutation(len(picked))
    return [picked[i] for i in order]


# ── label ────────────────────────────────────────────────────────────────────

PAGE = """<!doctype html><meta charset="utf-8"><title>Label students</title>
<style>
 body{font:16px system-ui,sans-serif;background:#16181d;color:#e8e8ea;margin:0;display:grid;place-items:center;min-height:100vh}
 main{width:min(760px,94vw);text-align:center} #clip{height:390px;margin:14px auto;background-repeat:no-repeat;border-radius:8px}
 #keys{display:grid;grid-template-columns:repeat(3,1fr);gap:8px} button{font:inherit;color:inherit;background:#262a33;border:1px solid #3a3f4b;border-radius:8px;padding:10px;cursor:pointer;text-align:left}
 button:hover{background:#323846} button.on{outline:2px solid #6cb4ff} b{display:inline-block;width:1.4em;color:#6cb4ff} small{color:#a3a7b3;display:block;margin-left:1.5em}
 progress{width:100%} p{color:#a3a7b3}
</style><main><progress id="bar"></progress><p id="where"></p><div id="clip"></div><div id="keys"></div>
<p>Press the number. <kbd>&larr;</kbd> goes back. Saved as you go, so you can stop at any time.</p></main>
<script>
const items=__ITEMS__, names=[["1","focused","Listening, reading or writing"],["2","engaged","Hand up, answering, taking part"],["3","distracted","Turned away, chatting, on a phone"],["4","spacing_out","Blank stare, switched off"],["5","sleepy","Head on desk, eyes closed, yawning"],["6","anxious","Fidgeting, worried, looking around"],["0","skip","Can't tell, or not a student in class"]];
const done=__DONE__; let i=items.findIndex(x=>!(x.id in done)); if(i<0)i=items.length; let f=0;
const $=q=>document.getElementById(q), keys=$("keys");
for(const [k,n,d] of names){const b=document.createElement("button");b.innerHTML=`<b>${k}</b>${n.replace("_"," ")}<small>${d}</small>`;b.dataset.n=n;b.onclick=()=>choose(n);keys.append(b)}
function show(){$("bar").max=items.length;$("bar").value=Object.keys(done).length;
 if(i>=items.length){$("where").textContent="All done. You can close this page.";$("clip").style.backgroundImage="";keys.hidden=true;return}
 keys.hidden=false;const x=items[i];$("where").textContent=`${i+1} of ${items.length}  ·  ${x.video}, ${x.start}s to ${x.end}s`;
 for(const b of keys.children)b.classList.toggle("on",done[x.id]===b.dataset.n);
 const im=new Image();im.onload=()=>{if(items[i]!==x)return;const s=Math.min(390/im.height,740/(im.width/8));$("clip").style.cssText=`background-image:url(${im.src});background-size:${im.width*s}px ${im.height*s}px;width:${im.width*s/8}px;height:${im.height*s}px`;f=0};im.src="/p/"+x.id+".jpg";
 if(items[i+1])new Image().src="/p/"+items[i+1].id+".jpg"}
setInterval(()=>{const c=$("clip");f=(f+1)%8;c.style.backgroundPositionX=-f*c.offsetWidth+"px"},350);
async function choose(n){if(i>=items.length)return;const id=items[i].id;const r=await fetch("/save",{method:"POST",body:JSON.stringify({id,label:n})}).catch(()=>null);
 if(!r||!r.ok){$("where").textContent="Not saved. Is the labelling window still running in the terminal?";return}done[id]=n;i++;show()}
onkeydown=e=>{if(e.repeat)return;if(e.key==="ArrowLeft"&&i>0){i--;show()}const k=names.find(x=>x[0]===e.key);if(k)choose(k[1])};show();
</script>"""


def _label_path(out, name):
    return os.path.join(out, f"labels_{re.sub(r'[^A-Za-z0-9]+', '_', name) or 'me'}.csv")


def make_server(args):
    items = _pick(_moments(args.out), args.limit)
    path = _label_path(args.out, args.name)
    known = {m["id"] for m in items}
    done = {r["id"]: r["label"] for r in _read_csv(path)} if os.path.exists(path) else {}
    lock, allowed = threading.Lock(), set(LABELS) | {"skip"}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body, kind="text/html; charset=utf-8", status=200):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            image = re.fullmatch(r"/p/([a-z0-9_]+)\.jpg", self.path)
            if self.path == "/":
                show = [{k: m[k] for k in ("id", "video", "start", "end")} for m in items]
                as_js = lambda v: json.dumps(v).replace("<", "\\u003c")
                page = PAGE.replace("__ITEMS__", as_js(show)).replace("__DONE__", as_js({k: v for k, v in done.items() if k in known}))
                self._send(page.encode())
            elif image and image[1] in known:
                with open(os.path.join(args.out, "previews", image[1] + ".jpg"), "rb") as f:
                    self._send(f.read(), "image/jpeg")
            else:
                self._send(b"", status=404)

        def do_POST(self):
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if self.path != "/save" or data["id"] not in known or data["label"] not in allowed:
                    raise ValueError
                with lock:
                    done[data["id"]] = data["label"]
                    _write_csv(path, ["id", "label"], [{"id": k, "label": v} for k, v in sorted(done.items())])
                self._send(b"ok")
            except (ValueError, KeyError, TypeError):
                self._send(b"", status=400)
            except SystemExit:           # the CSV is open in Excel
                self._send(b"", status=500)

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer(("127.0.0.1", args.port), Handler), len(items), path


def label(args):
    server, count, path = make_server(args)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"{count} moments to label at {url}\nSaving to {path}\nPress Ctrl+C here when you're done.")
    threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Next: python clip_lab.py score")


# ── score ────────────────────────────────────────────────────────────────────

def _level(state):
    from fusion import score_to_level
    from student_states import STATE_SCORE
    return score_to_level(STATE_SCORE[state])


def summary(pairs, names):
    """accuracy, macro F1, and {name: (precision, recall, F1, how many)} for (true, predicted) pairs."""
    each = {}
    for n in names:
        hit = sum(t == n == p for t, p in pairs)
        true, said = sum(t == n for t, _ in pairs), sum(p == n for _, p in pairs)
        if true or said:
            each[n] = (hit / said if said else 0.0, hit / true if true else 0.0, 2 * hit / (true + said), true)
    present = [v[2] for v in each.values() if v[3]]
    return sum(t == p for t, p in pairs) / len(pairs), sum(present) / len(present), each


def _apply_rules(out, moments):
    """Decides every state again from the saved measurements, so a rule changed in
    student_states.py shows up in `score` at once, without running the videos."""
    from student_states import decide
    with open(os.path.join(out, "measures.json"), encoding="utf-8") as f:
        measures = json.load(f)
    changed = 0
    for i, m in moments.items():
        state, confidence, reason, _ = decide(measures[i])
        changed += state != m["state"]
        m.update(state=state, confidence=confidence, reason=reason)
    if changed:
        _write_csv(os.path.join(out, "moments.csv"), FIELDS, list(moments.values()))
        print(f"The rules changed: {changed} moments now get a different state. (The videos still show the old ones until `run`.)\n")


def score(args):
    moments = {m["id"]: m for m in _moments(args.out)}
    _apply_rules(args.out, moments)
    people = {}
    for f in sorted(os.listdir(args.out)):
        if f.startswith("labels_") and f.endswith(".csv"):
            people[f[7:-4]] = {r["id"]: r["label"] for r in _read_csv(os.path.join(args.out, f))
                               if r["id"] in moments and r["label"] in LABELS}
    people = {k: v for k, v in people.items() if v}
    if not people:
        raise SystemExit("No labels yet. Run this first: python clip_lab.py label")

    names = list(people)
    if len(names) > 1:
        a, b = people[names[0]], people[names[1]]
        both = [i for i in a if i in b]
        if both:
            same = np.mean([a[i] == b[i] for i in both])
            ca, cb = Counter(a[i] for i in both), Counter(b[i] for i in both)
            chance = sum(ca[k] * cb[k] for k in LABELS) / len(both) ** 2
            kappa = (same - chance) / (1 - chance) if chance < 1 else 1.0
            print(f"{names[0]} and {names[1]} agreed on {same:.0%} of {len(both)} moments (Cohen's kappa {kappa:.2f}).")
            print("Only moments they agreed on, or that one person labelled, are scored below.\n")
    truth = {}
    for i in {i for v in people.values() for i in v}:
        given = {v[i] for v in people.values() if i in v}
        if len(given) == 1:
            truth[i] = given.pop()
    pairs = [(truth[i], moments[i]["state"]) for i in sorted(truth)]
    if not pairs:
        raise SystemExit("There are no moments the labels agree on yet.")

    accuracy, macro, each = summary(pairs, LABELS)
    print(f"STATES: accuracy {accuracy:.1%}, macro F1 {macro:.2f}, on {len(pairs)} moments")
    print(f"  {'state':<13}{'precision':>10}{'recall':>9}{'F1':>7}{'labelled':>10}")
    for n, (p, r, f, count) in each.items():
        print(f"  {n:<13}{p:>10.0%}{r:>9.0%}{f:>7.2f}{count:>10}" + ("   too few to judge" if count < 10 else ""))
    level_accuracy, level_macro, _ = summary([(_level(t), _level(p)) for t, p in pairs], ["high", "medium", "low"])
    print(f"\nHIGH / MEDIUM / LOW: accuracy {level_accuracy:.1%}, macro F1 {level_macro:.2f}")

    print("\nBy video:")
    by_video = defaultdict(list)
    for i, t in truth.items():
        by_video[moments[i]["video"]].append(t == moments[i]["state"])
    for v, ok in sorted(by_video.items()):
        print(f"  {v}: {np.mean(ok):.0%} of {len(ok)}")
    wrong = Counter(p for p in pairs if p[0] != p[1]).most_common(5)
    if wrong:
        print("\nMost common mistakes:")
        for (t, p), n in wrong:
            print(f"  {n} x {t} was called {p}")
    _write_csv(os.path.join(args.out, "scored.csv"), ["id", "video", "start", "end", "label", "droid", "reason", "correct"],
               [{"id": i, "video": moments[i]["video"], "start": moments[i]["start"], "end": moments[i]["end"], "label": truth[i],
                 "droid": moments[i]["state"], "reason": moments[i]["reason"], "correct": truth[i] == moments[i]["state"]} for i in sorted(truth)])
    print(f"\nEvery moment, with the droid's reason: {os.path.join(args.out, 'scored.csv')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=RESULTS, help="results folder (default: clip_results)")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("input", nargs="*", default=[os.path.join(HERE, "clips")], help="videos or folders (default: clips)")
    p.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) // 2)), help="videos to run at the same time")
    p = sub.add_parser("label")
    p.add_argument("--name", default="me", help="who is labelling, e.g. --name khaira")
    p.add_argument("--limit", type=int, default=120, help="how many moments to label")
    p.add_argument("--port", type=int, default=8765)
    sub.add_parser("score")
    args = ap.parse_args()
    {"run": run, "label": label, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
