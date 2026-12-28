"""
Keeps the lesson on this laptop first, and sends it to the server in the background.

Detection never waits for the internet. Every update is written to sessions/ and a
separate thread sends the newest one when it can. When the lesson ends, everything is
sent and the file is deleted. If there's no internet, the file stays, and this sends it:

    python lesson_store.py

The files hold face data, so sessions/ is never committed to git.
"""
import glob
import json
import os
import sys
import threading
import time

import httpx

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sessions")
MAX_BYTES = 900_000      # the server refuses anything over 1 MB
LIVE_POINTS = 60         # per student in the live updates, to go easy on a phone hotspot


def thinned(engagements, points):
    """The same students with at most `points` points each in their timeline."""
    out = []
    for e in engagements:
        line = e.get("timeline", [])
        step = -(-len(line) // points) if points and len(line) > points else 1
        out.append({**e, "timeline": line[::step]})
    return out


def _fitting(patch):
    points = 0
    while len(json.dumps(patch)) > MAX_BYTES:
        longest = max((len(e["timeline"]) for e in patch["studentEngagements"]), default=0)
        points = (points or longest) * 3 // 4
        if points < 10:
            break
        patch = {**patch, "studentEngagements": thinned(patch["studentEngagements"], points)}
    return patch


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(path + ".tmp", path)     # never leaves half a file behind


def _call(client, method, url, body):
    r = client.request(method, url, json=body)
    r.raise_for_status()
    return r.json()


def refused(exc):
    """True when trying again won't help."""
    return isinstance(exc, httpx.HTTPStatusError) and 400 <= exc.response.status_code < 500 and exc.response.status_code not in (408, 429)


def send(client, path, data):
    """Sends a finished lesson. Every step is remembered in the file, so trying again never repeats one."""
    if not data.get("reportId"):
        data["reportId"] = _call(client, "POST", "/reports", data["create"])["id"]
        _write(path, data)
    for face in data["faces"]:
        if not face.get("serverId"):
            made = _call(client, "POST", "/pending-faces", {
                "classGroup": data["create"]["classGroup"], "embedding": face["views"][0], "thumbnail": face["picture"]})
            face["serverId"], face["serverName"], face["sent"] = made["id"], made["name"], 1
            _write(path, data)
        while face["sent"] < len(face["views"]):
            _call(client, "PATCH", f"/pending-faces/{face['serverId']}/grow", {"embedding": face["views"][face["sent"]]})
            face["sent"] += 1
            _write(path, data)
    for known in data["known"]:
        where = f"/students/{known['id']}/face-embeddings" if known["kind"] == "student" else f"/pending-faces/{known['id']}/grow"
        while known["sent"] < len(known["views"]):
            try:
                _call(client, "PATCH", where, {"embedding": known["views"][known["sent"]]})
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 404:     # named or deleted in the app during the lesson
                    raise
            known["sent"] += 1
            _write(path, data)
    names = {f["id"]: (f["serverId"], f["serverName"]) for f in data["faces"]}
    patch = dict(data["patch"])
    patch["studentEngagements"] = [
        {**e, "studentId": names[e["studentId"]][0], "studentName": names[e["studentId"]][1]} if e["studentId"] in names else e
        for e in patch["studentEngagements"]]
    _call(client, "PATCH", f"/reports/{data['reportId']}", _fitting(patch))


class Lesson:
    """One lesson being recorded."""

    def __init__(self, api_base, headers, create):
        self._client = httpx.Client(base_url=api_base, timeout=60, headers=headers)
        self.path = os.path.join(FOLDER, time.strftime("%Y%m%d-%H%M%S") + ".json")
        self._data = {"create": create, "reportId": None, "faces": [], "known": [], "patch": {}, "finished": False}
        self._lock, self._wake, self._newest, self._stop = threading.Lock(), threading.Event(), None, False
        self.online = True
        try:
            self._data["reportId"] = _call(self._client, "POST", "/reports", create)["id"]
        except httpx.HTTPError as exc:
            if refused(exc):
                raise
            self._offline(exc)
        _write(self.path, self._data)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def report_id(self):
        return self._data["reportId"]

    def _offline(self, exc):
        if self.online:
            print(f"  [OFFLINE] Can't reach the server ({type(exc).__name__}). The lesson continues and is saved on this laptop.")
        self.online = False

    def save(self, patch, faces, known):
        """Quick: writes to the laptop and hands the newest version to the sender."""
        with self._lock:
            self._data.update(patch=patch, faces=faces, known=known)
            _write(self.path, self._data)
            self._newest = {**patch, "studentEngagements": thinned(patch["studentEngagements"], LIVE_POINTS)}
        self._wake.set()

    def _run(self):
        while not self._stop:
            self._wake.wait(timeout=5)
            self._wake.clear()
            with self._lock:
                patch, self._newest = self._newest, None
            if patch is None or self._stop:
                continue
            try:
                if not self.report_id:
                    made = _call(self._client, "POST", "/reports", self._data["create"])["id"]
                    with self._lock:
                        self._data["reportId"] = made
                        _write(self.path, self._data)
                _call(self._client, "PATCH", f"/reports/{self.report_id}", patch)
                if not self.online:
                    print("  [ONLINE] Reached the server again.")
                self.online = True
            except httpx.HTTPError as exc:
                self._offline(exc)
                with self._lock:
                    self._newest = self._newest or patch
                time.sleep(3)

    def finish(self, patch, faces, known, wait=45):
        """Saves the final version, then tries to send it for `wait` seconds."""
        self._stop = True
        with self._lock:
            self._data.update(patch=patch, faces=faces, known=known, finished=True)
            _write(self.path, self._data)
        print("  Saved on this laptop. Sending to the server ...")
        self._wake.set()
        self._thread.join(timeout=65)
        try:
            sent = not self._thread.is_alive() and _keep_trying(self._client, self.path, self._data, wait)
        except KeyboardInterrupt:
            sent = False
        if not sent:
            print(f"  NOT SENT YET, but nothing is lost. When there's internet, run:\n      python lesson_store.py")
        self._client.close()
        return sent


def _keep_trying(client, path, data, wait):
    until = time.time() + wait
    while True:
        try:
            send(client, path, data)
            os.remove(path)
            return True
        except httpx.HTTPError as exc:
            print(f"  [WARN] Not sent: {exc}")
            if refused(exc) or time.time() >= until:
                return False
            time.sleep(3)


def main():
    from droid import API_BASE, EngageBotAPI, wake_backend
    waiting = sorted(glob.glob(os.path.join(FOLDER, "*.json")))
    if not waiting:
        print("  Nothing waiting to be sent.")
        return
    if not wake_backend():
        sys.exit(1)
    email = input(f"Teacher email [{os.getenv('DROID_EMAIL', '')}]: ").strip() or os.getenv("DROID_EMAIL", "")
    password = input("Teacher password [saved]: ").strip() or os.getenv("DROID_PASSWORD", "")
    api = EngageBotAPI()
    api.login(email, password)
    client = httpx.Client(base_url=API_BASE, timeout=60, headers=dict(api._client.headers))
    for path in waiting:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        when = f"{data['create']['classGroup']}, {data['create']['date']} {data['create']['startTime']}"
        if not data["patch"]:
            print(f"  {when}: nothing was recorded, skipped.")
            continue
        if not data["finished"]:      # the program was closed or crashed in the middle
            data["patch"].update(status="completed", endTime=time.strftime("%H:%M", time.localtime(os.path.getmtime(path))))
            data["finished"] = True
        print(f"  {when}: {'sent' if _keep_trying(client, path, data, 20) else 'still not sent'}")
    client.close()
    api.close()


if __name__ == "__main__":
    main()
