"""CSVs, thumbnails, contact sheets and clips. Everything stays in the output folder."""
import csv
import html
import io
import os
import shutil
import subprocess
from pathlib import Path

import cv2

LABELS = ["engagement_label", "anxiety_cues", "camera_angle_similar_to_droid", "notes", "approved"]
COLUMNS = ["title", "country", "file", "scene_id", "start_time", "end_time", "duration_s",
           "avg_person_count", "motion_score", "shot_type_guess", "thumbnail_path", *LABELS]


class FileInUse(Exception):
    pass


def timestamp(seconds):
    ms = round(seconds * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02}.{ms % 1000:03}"


def write_atomic(path, data):
    """Writes to a temporary file first, so a crash can't leave a half-written one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    try:
        os.replace(tmp, path)
    except PermissionError:
        tmp.unlink(missing_ok=True)
        raise FileInUse(f"{path} is open in another program (Excel?). Close it and run again.")


def write_csv(path, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    write_atomic(path, buf.getvalue().encode("utf-8-sig"))   # -sig: Excel then shows accents correctly


def read_labels(path):
    """{scene_id: row} from a CSV that may have been saved by Excel."""
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return {}
    except PermissionError:
        raise FileInUse(f"{path} is open in another program (Excel?). Close it and run again.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    header = text.split("\n", 1)[0]
    delimiter = ";" if header.count(";") > header.count(",") else ","
    return {row["scene_id"]: row for row in csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
            if row.get("scene_id")}


def row_is_for(row, scene):
    """Scene numbers change when a film is re-tuned. The duration shows whether
    this row really describes this scene. (Not the timestamps: Excel rewrites
    those in its own format.)"""
    try:
        return abs(float(row["duration_s"]) - (scene["end"] - scene["start"])) < 0.01
    except (KeyError, TypeError, ValueError):
        return False


def scene_row(state, scene):
    return {
        "title": state["title"], "country": state["country"], "file": Path(state["video"]).name,
        "scene_id": scene["id"], "start_time": timestamp(scene["start"]), "end_time": timestamp(scene["end"]),
        "duration_s": f"{scene['end'] - scene['start']:.3f}", "avg_person_count": scene["people"],
        "motion_score": scene["motion"], "shot_type_guess": scene["shot_type"],
        "thumbnail_path": f"{state['slug']}/thumbs/{scene['id']}.jpg", **scene["labels"],
    }


def save_thumbnail(reader, scene, path, width=640):
    shot = reader.at((scene["start"] + scene["end"]) / 2)
    if shot is None:
        return
    h, w = shot[1].shape[:2]
    small = cv2.resize(shot[1], (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if ok:
        write_atomic(path, jpg.tobytes())


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{title} – classroom scenes</title>
<style>
body {{ font: 14px/1.5 system-ui, sans-serif; margin: 24px; background: #f6f6f4; color: #222 }}
main {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 16px }}
figure {{ margin: 0; background: #fff; border: 1px solid #ddd }}
img {{ width: 100%; display: block }}
figcaption {{ padding: 8px 12px; overflow-wrap: anywhere }}
</style></head><body>
<h1>{title}</h1>
<p>{file} · {count} scenes · {minutes:.1f} minutes</p>
<main>
{cards}
</main></body></html>
"""


def contact_sheet(state, path):
    scenes = state["scenes"]
    cards = "\n".join(
        f'<figure><img src="thumbs/{s["id"]}.jpg" alt="" loading="lazy">'
        f'<figcaption><b>{s["id"]}</b><br>{timestamp(s["start"])} – {timestamp(s["end"])}<br>'
        f'{s["end"] - s["start"]:.1f} s · {s["people"]:.1f} people · motion {s["motion"]:.1f} · {s["shot_type"]}'
        f'</figcaption></figure>' for s in scenes)
    page = PAGE.format(
        title=html.escape(state["title"]), file=html.escape(Path(state["video"]).name), count=len(scenes),
        minutes=sum(s["end"] - s["start"] for s in scenes) / 60,
        cards=cards or "<p>No classroom candidates found.</p>")
    write_atomic(path, page.encode("utf-8"))


def find_ffmpeg():
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


def cut_clip(ffmpeg, video, scene, path):
    """Re-encodes, because copying the stream could only cut at keyframes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("partial_" + path.name)
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
         "-ss", f"{scene['start']:.3f}", "-i", str(video), "-t", f"{scene['end'] - scene['start']:.3f}",
         "-map", "0:v:0", "-map", "0:a:0?", "-sn", "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(tmp)],
        capture_output=True, text=True, errors="replace")
    if result.returncode:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(result.stderr.strip() or "ffmpeg failed")
    os.replace(tmp, path)
