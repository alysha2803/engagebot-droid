"""Finds shots, measures each one, and picks the likely classroom scenes."""
import os
import re
import subprocess
from fractions import Fraction

# Keep ultralytics from contacting any server or installing packages by itself.
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"

import cv2
import numpy as np
from tqdm import tqdm

from outputs import find_ffmpeg

SHOT_WIDTH = 256        # cuts are found on frames shrunk to this width (PySceneDetect does the same)
MOTION_WIDTH = 480      # frames are shrunk to this width before measuring movement
MOTION_GAP = 0.2        # seconds between the two frames compared
LOST_MOTION = 30.0      # score when the picture moved too fast to follow
BATCH = 8               # frames held in memory at once


def detect_shots(path, threshold, progress=True):
    """Returns [(start, end), ...] in seconds."""
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        shots = detect_shots_ffmpeg(ffmpeg, path, threshold, progress)
        if shots:
            return shots
        print("  ffmpeg couldn't read this file. Trying the slower method.")
    late = video_start(path)
    return [(round(a + late, 3), round(b + late, 3)) for a, b in detect_shots_opencv(path, threshold, progress)]


def video_start(path):
    """Seconds between the start of the file and its first picture. Usually 0,
    but in some files the video begins after the audio. ffmpeg and media players
    count from the start of the file; OpenCV counts from the first picture."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return 0.0
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-nostdin", "-i", str(path), "-map", "0:v:0", "-vf", "showinfo",
         "-frames:v", "1", "-f", "null", "-"], capture_output=True, text=True, errors="replace")
    found = re.search(r"pts_time:(\d+\.?\d*)", result.stderr)
    return float(found.group(1)) if found else 0.0


def detect_shots_ffmpeg(ffmpeg, path, threshold, progress=True):
    """Has ffmpeg read and shrink the frames, which is several times faster
    than reading them at full size in Python. Returns [] if it fails."""
    from scenedetect import ContentDetector, FrameTimecode
    cap = cv2.VideoCapture(str(path))
    fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    if not w or not h:
        return []
    # A steady frame rate, counted from 0, so frame number / rate is the time
    # even in files whose own frame rate varies.
    rate = Fraction(fps).limit_denominator(1001) if 5 <= fps <= 61 else Fraction(25)
    height = max(2, round(h * SHOT_WIDTH / w))
    size = SHOT_WIDTH * height * 3
    process = subprocess.Popen(
        [ffmpeg, "-loglevel", "quiet", "-nostdin", "-i", str(path), "-map", "0:v:0", "-an", "-sn", "-dn",
         "-vf", f"fps={rate}:start_time=0,scale={SHOT_WIDTH}:{height}:flags=bilinear",
         "-pix_fmt", "bgr24", "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE, bufsize=size * 8)
    detector, cuts, n = ContentDetector(threshold=threshold), [], 0
    try:
        with tqdm(total=max(0, round(count)) or None, unit="frames", desc="Finding cuts", disable=not progress) as bar:
            while len(data := process.stdout.read(size)) == size:
                frame = np.frombuffer(data, np.uint8).reshape(height, SHOT_WIDTH, 3)
                cuts += detector.process_frame(FrameTimecode(n, fps=rate), frame)
                n += 1
                bar.update()
        if process.wait() != 0 or n == 0:
            return []
    finally:
        process.kill()
        process.stdout.close()
        process.wait()
    cuts += detector.post_process(FrameTimecode(n, fps=rate))
    edges = [0.0, *sorted({round(c.seconds, 3) for c in cuts}), round(float(n / rate), 3)]
    return list(zip(edges, edges[1:]))


def detect_shots_opencv(path, threshold, progress=True):
    from scenedetect import ContentDetector, SceneManager, open_video
    video = open_video(str(path))
    manager = SceneManager()
    manager.add_detector(ContentDetector(threshold=threshold))
    manager.detect_scenes(video, show_progress=progress)
    return [(round(a.seconds, 3), round(b.seconds, 3))
            for a, b in manager.get_scene_list(start_in_scene=True)]


class PersonDetector:
    def __init__(self, weights, conf, image_size, device):
        import torch
        from ultralytics import YOLO
        if device == "auto":
            device = "0" if torch.cuda.is_available() else "cpu"
        self.device, self.conf, self.image_size = device, conf, image_size
        self.model = YOLO(str(weights))

    def __call__(self, frames):
        """For each frame, a list of (height / frame height, height / width) per person."""
        results = self.model.predict(frames, classes=[0], conf=self.conf, imgsz=self.image_size,
                                     device=self.device, verbose=False)
        out = []
        for frame, r in zip(frames, results):
            boxes = r.boxes.xywh.cpu().numpy()
            out.append([(float(h) / frame.shape[0], float(h) / max(float(w), 1.0)) for _, _, w, h in boxes])
        return out


class FrameReader:
    """Reads frames at increasing times. Skips ahead by seeking, and reads one
    frame at a time, so a whole film is never held in memory."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError("OpenCV could not open this file")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.late = video_start(path)
        self.time = -1.0

    def at(self, t):
        """Returns (time, frame) for the first frame at or after t, or None at the end."""
        if t < self.time or t - self.time > 5:
            self.cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t - self.late - 0.5) * 1000)
        while self.cap.grab():
            self.time = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 + self.late
            if self.time >= t - 0.5 / self.fps:
                ok, frame = self.cap.retrieve()
                return (self.time, frame) if ok else None
        return None

    def close(self):
        self.cap.release()


def small_gray(frame):
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (MOTION_WIDTH, max(1, round(h * MOTION_WIDTH / w))), interpolation=cv2.INTER_AREA)


def camera_motion(a, b, seconds):
    """How fast the picture as a whole moves, in % of its width per second.
    Uses the median of many tracked points, so a few students moving in front
    of a still camera hardly count. None if there's nothing to track."""
    points = cv2.goodFeaturesToTrack(a, maxCorners=300, qualityLevel=0.01, minDistance=8)
    if points is None or len(points) < 10:
        return None
    moved, found, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(21, 21), maxLevel=4)
    found = found.ravel() == 1
    if found.mean() < 0.5:
        return LOST_MOTION
    step = np.linalg.norm((moved - points).reshape(-1, 2)[found], axis=1)
    return float(np.median(step) / a.shape[1] * 100 / seconds)


def measure_shot(reader, detector, start, end, sample_fps):
    """Returns a dict of measurements, or None if no frame could be read."""
    last = end - MOTION_GAP - 2 / reader.fps      # stay clear of the next shot
    times = np.arange(start + 0.5 / sample_fps, last, 1 / sample_fps)
    if len(times) == 0:
        times = [max(start, min((start + end) / 2, last))]

    people, motion, batch = [], [], []
    for t in times:
        first = reader.at(t)
        if first is None:
            break
        batch.append(first[1])
        second = reader.at(first[0] + MOTION_GAP)
        if second is not None and first[0] < second[0] < end:
            m = camera_motion(small_gray(first[1]), small_gray(second[1]), second[0] - first[0])
            if m is not None:
                motion.append(m)
        if len(batch) == BATCH:
            people += detector(batch)
            batch = []
    if batch:
        people += detector(batch)
    if not people:
        return None
    boxes = [b for frame in people for b in frame]
    return {
        "people": round(sum(len(f) for f in people) / len(people), 2),
        "motion": round(float(np.mean(motion)), 2) if motion else 0.0,
        "box_height": round(float(np.median([b[0] for b in boxes])), 3) if boxes else 0.0,
        "box_aspect": round(float(np.median([b[1] for b in boxes])), 2) if boxes else 0.0,
    }


def is_candidate(shot, s):
    if shot["end"] - shot["start"] < s["min_duration"] or not shot.get("measured"):
        return False
    m = shot["measured"]
    if m["people"] < s["min_people"] or m["motion"] > s["max_motion"]:
        return False
    return not s["seated_wide_only"] or (
        m["box_height"] <= s["max_box_height"] and m["box_aspect"] <= s["max_box_aspect"])


def shot_type(box_height, s):
    if box_height < s["wide_below"]:
        return "wide"
    return "close" if box_height > s["close_above"] else "medium"


def build_scenes(shots, s):
    """Filters the shots and merges candidates that are close together."""
    groups = []
    for shot in shots:
        if not is_candidate(shot, s):
            continue
        if groups and shot["start"] - groups[-1][-1]["end"] < s["merge_gap"]:
            groups[-1].append(shot)
        else:
            groups.append([shot])

    scenes = []
    for group in groups:
        lengths = [g["end"] - g["start"] for g in group]
        average = {key: float(np.average([g["measured"][key] for g in group], weights=lengths))
                   for key in ("people", "motion", "box_height")}
        scenes.append({
            "start": group[0]["start"], "end": group[-1]["end"],
            "people": round(average["people"], 2), "motion": round(average["motion"], 2),
            "shot_type": shot_type(average["box_height"], s),
        })
    return scenes
