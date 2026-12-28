"""
Runs ON THE RASPBERRY PI (copy this file + kiosk.html onto the Pi and run
it there -- not on the laptop). Combines everything the Pi needs to serve
into ONE process on ONE port, so there's a single systemd service to
auto-start on boot (see pi_setup/):

    GET  /stream.mjpg    -- MJPEG video from the USB webcam if one is plugged in
                            (Logitech C920), else from the Pi's own camera (Picamera2)
    GET  /audio.pcm      -- raw PCM audio from the webcam's mic, else the default mic
    GET  /                the touchscreen's local kiosk page (kiosk.html)
    GET  /kiosk/state     the kiosk page's own poll endpoint (JSON)
    POST /kiosk           the laptop pushes session state + color here

It also sends a heartbeat to the EngageBot backend every minute (battery if
readable, temperature, Wi-Fi, power, camera/mic, whether a lesson is running),
so the admin web app can show the droid as online or offline. Configure it in
pi.env (see pi.env.example); without it the heartbeat is simply skipped.

All compute (MediaPipe, YOLO, ArcFace, scoring) stays on the laptop -- the
Pi only captures/streams and displays. This is the same "Pi stays a thin
sensor + actuator, laptop is the single source of truth" split as every
other piece of this project.

No codec/container for audio or a fancy protocol for the kiosk state --
raw PCM and plain polling, same "simplest possible" philosophy as the
MJPEG video stream. A WebSocket would be smoother but is one more thing
that can silently disconnect right before a demo; 1x/second polling is
plenty responsive for a color change and far more robust.

One-time setup on the Pi:
    sudo apt install portaudio19-dev
    /usr/bin/python3 -m pip install flask picamera2 sounddevice numpy

Run (or let the systemd service run it):
    /usr/bin/python3 pi_stream_server.py
"""
import glob
import io
import json
import os
import queue
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import sounddevice as sd
from flask import Flask, Response, jsonify, request, send_from_directory

PORT = 5001
AUDIO_SAMPLE_RATE = 16000
AUDIO_BLOCK_FRAMES = 1600   # 0.1s chunks at 16kHz

app = Flask(__name__, static_folder=None)

# ─────────────────────────────────────────────────────────────────────────
# Video (MJPEG) -- a background thread or recording continuously writes JPEG frames into a shared buffer, and each
# HTTP client's generator just waits on the condition variable for the next
# one. Handles multiple simultaneous viewers correctly.
# ─────────────────────────────────────────────────────────────────────────

class _StreamingOutput(io.BufferedIOBase):
    def __init__(self):
        self.frame = None
        self.last_frame_at = 0.0   # for the heartbeat's camera check
        self.condition = threading.Condition()

    def write(self, buf):
        with self.condition:
            self.frame = buf
            self.last_frame_at = time.monotonic()
            self.condition.notify_all()


# A sharper picture lets the laptop read faces further back. Only a few pictures a
# second are sent, because the laptop can't use more and the rest just fill up the Wi-Fi.
# To go back to the old picture: VIDEO_SIZE=1280x720 in pi.env, then restart the service.
VIDEO_SIZE = tuple(int(v) for v in os.getenv("VIDEO_SIZE", "1920x1080").lower().split("x"))
VIDEO_FPS = float(os.getenv("VIDEO_FPS", "10"))


def _configure_camera(camera):
    """The asked size with the camera's full width of view, or plain 1280x720 if that fails.

    Some Pi cameras quietly zoom in at 1920x1080 and would cut off the sides of the
    class, so this picks a sensor mode that sees everything."""
    try:
        modes = camera.sensor_modes
        widest = max(m["crop_limits"][2] for m in modes)
        full = [m for m in modes if m["crop_limits"][2] >= 0.98 * widest and m.get("fps", 0) >= 10]
        big_enough = [m for m in full if m["size"][0] >= VIDEO_SIZE[0]]
        mode = min(big_enough, key=lambda m: m["size"][0]) if big_enough else max(full, key=lambda m: m["size"][0])
        camera.configure(camera.create_video_configuration(
            main={"size": VIDEO_SIZE}, buffer_count=4, sensor={"output_size": mode["size"], "bit_depth": mode["bit_depth"]}))
        print(f"Camera: {VIDEO_SIZE[0]}x{VIDEO_SIZE[1]} from sensor mode {mode['size']}, sending up to {VIDEO_FPS:g} pictures/s", flush=True)
    except Exception as exc:
        print(f"Camera: {VIDEO_SIZE} didn't work ({exc}), using 1280x720", flush=True)
        camera.configure(camera.create_video_configuration(main={"size": (1280, 720)}))


def _webcam_numbers():
    """The /dev/videoN numbers of USB webcams. The Pi's own camera uses /dev/video too, so go by USB."""
    found = []
    for path in glob.glob("/sys/class/video4linux/video*"):
        if "/usb" in os.path.realpath(path):
            found.append(int(path.rsplit("video", 1)[1]))
    return sorted(found)


def _open_webcam():
    """An opened USB webcam, or None if there isn't one that gives pictures."""
    numbers = _webcam_numbers()
    if not numbers:
        return None
    import cv2
    for number in numbers:      # a webcam has a second number that gives no pictures
        for width, height in (VIDEO_SIZE, (1280, 720)):
            cap = cv2.VideoCapture(number, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, 15)
            ok, frame = cap.read() if cap.isOpened() else (False, None)
            if ok:
                print(f"Camera: USB webcam {frame.shape[1]}x{frame.shape[0]}, sending up to {VIDEO_FPS:g} pictures/s", flush=True)
                return cap
            cap.release()
    return None


def _webcam_loop(cap):
    import cv2
    due, misses = 0.0, 0
    while True:
        if not cap.grab():
            misses += 1
            if misses > 50:
                print("Camera: the webcam stopped giving pictures, restarting", flush=True)
                os._exit(1)     # the service starts this program again
            time.sleep(0.1)
            continue
        misses, now = 0, time.monotonic()
        if now < due - 0.01:    # only turn into JPEG what will be sent
            continue
        due = max(due + 1 / VIDEO_FPS, now)
        ok, frame = cap.retrieve()
        if ok:
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            _video_output.write(jpg.tobytes())


_video_output = _StreamingOutput()
_webcam = _open_webcam()
if _webcam is not None:
    threading.Thread(target=_webcam_loop, args=(_webcam,), daemon=True).start()
else:
    from picamera2 import Picamera2
    from picamera2.encoders import MJPEGEncoder
    from picamera2.outputs import FileOutput
    picam2 = Picamera2()
    _configure_camera(picam2)
    picam2.start_recording(MJPEGEncoder(), FileOutput(_video_output))


def _mjpeg_frames():
    due = 0.0
    while True:
        with _video_output.condition:
            _video_output.condition.wait()
            frame = _video_output.frame
        now = time.monotonic()
        if now < due - 0.01:
            continue
        due = max(due + 1 / VIDEO_FPS, now)
        yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n\r\n")


@app.route("/stream.mjpg")
def stream_mjpg():
    return Response(_mjpeg_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


# ─────────────────────────────────────────────────────────────────────────
# Audio (raw PCM) -- continuous int16 mono capture from the Pi's mic,
# pushed into a bounded queue by a callback-driven InputStream, drained by
# whichever HTTP client is currently reading /audio.pcm. If a client falls
# behind, we drop audio rather than let the queue (and latency) grow
# unbounded -- a live engagement signal that's occasionally missing a
# fraction of a second is fine; one that's minutes behind is useless.
# ─────────────────────────────────────────────────────────────────────────

_audio_queue = queue.Queue(maxsize=50)
_last_audio_at = 0.0   # for the heartbeat's mic check


def _audio_callback(indata, frames, time_info, status):
    global _last_audio_at
    _last_audio_at = time.monotonic()
    try:
        _audio_queue.put_nowait(bytes(indata))
    except queue.Full:
        pass


def _webcam_mic():
    """The webcam's own mic by name, or None for the default one. Card numbers change, names don't."""
    for i, device in enumerate(sd.query_devices()):
        if device["max_input_channels"] > 0 and any(n in device["name"].lower() for n in ("c920", "webcam")):
            return i
    return None


_audio_stream = sd.InputStream(
    device=_webcam_mic(),
    samplerate=AUDIO_SAMPLE_RATE, channels=1, dtype="int16",
    blocksize=AUDIO_BLOCK_FRAMES, callback=_audio_callback,
)
_audio_stream.start()


def _pcm_chunks():
    while True:
        yield _audio_queue.get()


@app.route("/audio.pcm")
def audio_pcm():
    return Response(_pcm_chunks(), mimetype=f"audio/L16; rate={AUDIO_SAMPLE_RATE}; channels=1")


# ─────────────────────────────────────────────────────────────────────────
# Kiosk display (touchscreen) -- idle/welcome, or a live full-screen color
# matching current class engagement (temporary stand-in for the LED strip
# until that hardware is bought -- see led_controller.py on the laptop side).
# ─────────────────────────────────────────────────────────────────────────

_kiosk_state = {"state": "idle", "level": "", "r": 0.0, "g": 0.0, "b": 0.0}
_kiosk_lock = threading.Lock()


@app.route("/")
def kiosk_page():
    return send_from_directory(".", "kiosk.html")


@app.route("/kiosk/state")
def kiosk_state():
    with _kiosk_lock:
        return jsonify(_kiosk_state)


@app.route("/kiosk", methods=["POST"])
def kiosk_update():
    data = request.get_json(force=True)
    with _kiosk_lock:
        if "state" in data:
            _kiosk_state["state"] = data["state"]
        if "level" in data:
            _kiosk_state["level"] = data["level"]
        if "r" in data:
            _kiosk_state["r"] = float(data["r"])
            _kiosk_state["g"] = float(data["g"])
            _kiosk_state["b"] = float(data["b"])
    return jsonify({"ok": True})


# ─────────────────────────────────────────────────────────────────────────
# Heartbeat -- tells the backend every minute that the droid is on and how
# it is doing. The backend shows a droid as offline after 5 minutes without
# one. Standard library only (urllib), so nothing extra to install on the Pi.
# Every reading is best-effort: anything the Pi can't read is just left out.
# ─────────────────────────────────────────────────────────────────────────

API_BASE = os.getenv("API_BASE", "").rstrip("/")
DROID_ID = os.getenv("DROID_ID", "")            # as shown in Droid Management, e.g. DRD-001
DROID_API_KEY = os.getenv("DROID_API_KEY", "")  # same value as the backend's DROID_API_KEY
DROID_FIRMWARE = os.getenv("DROID_FIRMWARE", "")
HEARTBEAT_INTERVAL = int(os.getenv("HEARTBEAT_INTERVAL", "60"))
FRESH_SECONDS = 10   # camera/mic count as working if they produced data this recently


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _battery_percent():
    # Only UPS HATs / batteries that register with Linux show up here; a plain
    # USB power bank does not report its charge, so this is usually None.
    for path in sorted(glob.glob("/sys/class/power_supply/*/capacity")):
        value = _read(path)
        if value and value.isdigit():
            return max(0, min(100, int(value)))
    return None


def _cpu_temp_c():
    value = _read("/sys/class/thermal/thermal_zone0/temp")
    return round(int(value) / 1000, 1) if value and value.lstrip("-").isdigit() else None


def _wifi_signal_dbm():
    text = _read("/proc/net/wireless")
    for line in (text or "").splitlines()[2:]:
        parts = line.split()
        if len(parts) > 3:
            try:
                return int(float(parts[3]))
            except ValueError:
                pass
    return None


def _uptime_sec():
    value = _read("/proc/uptime")
    return int(float(value.split()[0])) if value else None


def _under_voltage():
    # Bit 0: under-voltage right now. Bit 16: it has happened since boot.
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=5).stdout
        flags = int(out.strip().split("=")[1], 16)
        return bool(flags & 0x1 or flags & 0x10000)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def _ip_address():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))   # no packet is sent; this just picks the outgoing interface
            return s.getsockname()[0]
    except OSError:
        return None


def _heartbeat_body():
    now = time.monotonic()
    with _kiosk_lock:
        in_lesson = _kiosk_state.get("state") not in ("idle", "", None)
    health = {
        "cpuTempC": _cpu_temp_c(),
        "wifiSignalDbm": _wifi_signal_dbm(),
        "uptimeSec": _uptime_sec(),
        "underVoltage": _under_voltage(),
        "cameraOk": now - _video_output.last_frame_at < FRESH_SECONDS,
        "micOk": now - _last_audio_at < FRESH_SECONDS,
        "inLesson": in_lesson,
        "ipAddress": _ip_address(),
    }
    body = {"battery": _battery_percent(), "health": {k: v for k, v in health.items() if v is not None}}
    if DROID_FIRMWARE:
        body["firmware"] = DROID_FIRMWARE
    return body


def _send_heartbeat():
    request_ = urllib.request.Request(
        f"{API_BASE}/droids/{DROID_ID}/heartbeat",
        data=json.dumps(_heartbeat_body()).encode(),
        headers={"Content-Type": "application/json", "X-Droid-Key": DROID_API_KEY},
        method="POST",
    )
    # 90 s: the free backend can take up to a minute to wake from sleep
    with urllib.request.urlopen(request_, timeout=90) as response:
        response.read()


def _heartbeat_loop():
    last_problem = None
    while True:
        try:
            _send_heartbeat()
            if last_problem:
                print("Heartbeat: reaching the backend again")
            last_problem = None
        except urllib.error.HTTPError as exc:
            problem = {401: "rejected: DROID_API_KEY does not match the backend",
                       404: f"rejected: no droid {DROID_ID} in Droid Management"}.get(exc.code, f"HTTP {exc.code}")
            if problem != last_problem:
                print(f"Heartbeat {problem}")
            last_problem = problem
        except Exception as exc:  # no network, backend down, ...
            problem = f"failed: {exc}"
            if problem != last_problem:
                print(f"Heartbeat {problem}")
            last_problem = problem
        time.sleep(HEARTBEAT_INTERVAL)


def _start_heartbeat():
    missing = [name for name, value in
               (("API_BASE", API_BASE), ("DROID_ID", DROID_ID), ("DROID_API_KEY", DROID_API_KEY)) if not value]
    if missing:
        print(f"Heartbeat off: set {', '.join(missing)} in pi.env to show this droid as online")
        return
    threading.Thread(target=_heartbeat_loop, daemon=True).start()
    print(f"Heartbeat on: {DROID_ID} -> {API_BASE} every {HEARTBEAT_INTERVAL}s")


if __name__ == "__main__":
    _start_heartbeat()
    app.run(host="0.0.0.0", port=PORT, threaded=True)
