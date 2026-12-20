"""
Runs ON THE RASPBERRY PI (copy this file + kiosk.html onto the Pi and run
it there -- not on the laptop). Combines everything the Pi needs to serve
into ONE process on ONE port, so there's a single systemd service to
auto-start on boot (see pi_setup/):

    GET  /stream.mjpg    -- MJPEG video from the Logitech C920 (USB webcam)
    GET  /audio.pcm      -- raw PCM audio from the C920's own mic (sounddevice)
    GET  /                the touchscreen's local kiosk page (kiosk.html)
    GET  /kiosk/state     the kiosk page's own poll endpoint (JSON)
    POST /kiosk           the laptop pushes session state + color here

All compute (MediaPipe, YOLO, ArcFace, scoring) stays on the laptop -- the
Pi only captures/streams and displays. This is the same "Pi stays a thin
sensor + actuator, laptop is the single source of truth" split as every
other piece of this project.

Video and audio both come from the Logitech C920 webcam, not the CSI
camera module or a separate mic+speaker -- an earlier USB mic+speaker unit
turned out to be playback-only (no capture PCM at all, confirmed via
`arecord -l` showing nothing for it), while the C920 has a real working
mic (`arecord -l` lists it as a proper capture device) and does its own
hardware MJPEG encoding, so this is both the simplest wiring and the
lowest-CPU option available.

No codec/container for audio or a fancy protocol for the kiosk state --
raw PCM and plain polling, same "simplest possible" philosophy as the
MJPEG video stream. A WebSocket would be smoother but is one more thing
that can silently disconnect right before a demo; 1x/second polling is
plenty responsive for a color change and far more robust.

One-time setup on the Pi:
    sudo apt install portaudio19-dev python3-opencv
    /usr/bin/python3 -m pip install flask sounddevice numpy --break-system-packages

Run (or let the systemd service run it):
    /usr/bin/python3 pi_stream_server.py
"""
import io
import queue
import threading

import cv2
import numpy as np
import sounddevice as sd
from flask import Flask, Response, jsonify, request, send_from_directory

PORT = 5001
AUDIO_SAMPLE_RATE = 16000
AUDIO_BLOCK_FRAMES = 1600   # 0.1s chunks at 16kHz
AUDIO_DEVICE_NAME_HINT = "C920"   # match sounddevice's input device by name, not a hardcoded card index (those shift if other USB audio devices are plugged/unplugged)

VIDEO_DEVICE_INDEX = 0   # /dev/video0 -- the C920
VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
VIDEO_FPS = 15   # the C920 supports up to 30fps MJPEG at 720p; 15 keeps CPU headroom for everything else running on the Pi
JPEG_QUALITY = 80

app = Flask(__name__, static_folder=None)

# ─────────────────────────────────────────────────────────────────────────
# Video (MJPEG) -- a background thread continuously pulls frames from the
# USB webcam and writes JPEG bytes into a shared buffer; each HTTP client's
# generator just waits on the condition variable for the next one. Handles
# multiple simultaneous viewers correctly.
# ─────────────────────────────────────────────────────────────────────────

class _StreamingOutput(io.BufferedIOBase):
    def __init__(self):
        self.frame = None
        self.condition = threading.Condition()

    def write(self, buf):
        with self.condition:
            self.frame = buf
            self.condition.notify_all()


_video_output = _StreamingOutput()
_video_capture = cv2.VideoCapture(VIDEO_DEVICE_INDEX, cv2.CAP_V4L2)
_video_capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
_video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_WIDTH)
_video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_HEIGHT)
_video_capture.set(cv2.CAP_PROP_FPS, VIDEO_FPS)
if not _video_capture.isOpened():
    raise RuntimeError(f"Could not open video device {VIDEO_DEVICE_INDEX} -- is the C920 plugged in?")


def _capture_loop():
    while True:
        ok, frame = _video_capture.read()
        if not ok:
            continue
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            continue
        _video_output.write(jpg.tobytes())


threading.Thread(target=_capture_loop, daemon=True).start()


def _mjpeg_frames():
    while True:
        with _video_output.condition:
            _video_output.condition.wait()
            frame = _video_output.frame
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n\r\n")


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


def _audio_callback(indata, frames, time_info, status):
    try:
        _audio_queue.put_nowait(bytes(indata))
    except queue.Full:
        pass


def _find_input_device(name_hint):
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0 and name_hint.lower() in dev["name"].lower():
            return idx
    return None


_audio_device = _find_input_device(AUDIO_DEVICE_NAME_HINT)
if _audio_device is None:
    print(f"[WARN] No input device matching '{AUDIO_DEVICE_NAME_HINT}' found -- "
          f"falling back to the system default input device.")

_audio_stream = sd.InputStream(
    device=_audio_device,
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


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, threaded=True)
