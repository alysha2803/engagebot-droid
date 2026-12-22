"""
Run from scene_finder/:  python -m pytest tests

Builds a 17-second sample clip from two photos that come with ultralytics, so
no film footage is needed. The right answer is known in advance:

     0.0 -  4.0  8 people, still camera       -> classroom candidate
     4.0 -  8.0  2 people                     -> too few people
     8.0 - 12.0  many people, camera panning  -> too much motion
    12.0 - 13.6  8 people, still camera       -> too short
    13.6 - 17.6  8 people, still camera       -> classroom candidate
"""
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import analyze
import find_scenes
import outputs
from settings import DEFAULTS, ConfigError, check, load, match_title

W, H, FPS = 640, 360, 25


@pytest.fixture(scope="session")
def videos(tmp_path_factory):
    from ultralytics.utils import ASSETS
    folder = tmp_path_factory.mktemp("videos")
    bus = cv2.resize(cv2.imread(str(ASSETS / "bus.jpg")), (W // 2, H))
    zidane = cv2.resize(cv2.imread(str(ASSETS / "zidane.jpg")), (W, H))
    group = np.hstack([bus, bus])
    long_row = np.hstack([bus] * 5)
    writer = cv2.VideoWriter(str(folder / "Bad.Genius.2017.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    rng = np.random.default_rng(0)

    def add(frames):
        for f in frames:
            writer.write(np.clip(f.astype(int) + rng.integers(-3, 4, f.shape), 0, 255).astype(np.uint8))
    add([group] * 100)
    add([zidane] * 100)
    add([long_row[:, 6 * i:6 * i + W] for i in range(100)])
    add([cv2.convertScaleAbs(group, alpha=0.4)] * 40)
    add([cv2.flip(group, 1)] * 100)
    writer.release()
    return folder


@pytest.fixture(scope="session")
def first_run(videos, tmp_path_factory):
    if not any((folder / DEFAULTS["model"]).is_file() for folder in (ROOT, ROOT.parent)):
        pytest.skip(f"{DEFAULTS['model']} isn't in {ROOT} or {ROOT.parent}")
    out = tmp_path_factory.mktemp("out")
    assert find_scenes.main([str(videos), "--out", str(out)]) == 0
    return out


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def edit(path, change):
    data = rows(path)
    change(data)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, outputs.COLUMNS)
        w.writeheader()
        w.writerows(data)


def test_whole_workflow(videos, first_run, monkeypatch):
    out, own = first_run, first_run / "bad_genius_2017" / "bad_genius_2017.csv"
    combined = out / "all_scenes.csv"

    found = rows(combined)
    assert found == rows(own)
    assert list(found[0]) == outputs.COLUMNS
    assert [(r["title"], r["country"]) for r in found] == [("Bad Genius", "Thailand")] * 2
    assert [r["start_time"] for r in found] == ["00:00:00.000", "00:00:13.600"]
    assert [r["end_time"] for r in found] == ["00:00:04.000", "00:00:17.600"]
    assert all(float(r["avg_person_count"]) >= 4 and float(r["motion_score"]) < 1 for r in found)
    assert all((out / r["thumbnail_path"]).is_file() for r in found)
    assert found[1]["thumbnail_path"].split("/")[-1] in (out / "bad_genius_2017" / "contact_sheet.html").read_text("utf-8")

    # From here on nothing may be analysed again: the measurements are reused.
    def not_again(*_):
        raise AssertionError("video was analysed again")
    monkeypatch.setattr(analyze, "detect_shots", not_again)
    monkeypatch.setattr(analyze, "measure_shot", not_again)

    # Labels typed in either CSV survive, even after Excel rewrites the times.
    edit(own, lambda d: d[0].update(engagement_label="engaged", start_time="00:00.0"))
    edit(combined, lambda d: d[1].update(approved="y", anxiety_cues="looking around", end_time="00:17.6"))
    assert find_scenes.main([str(videos), "--out", str(out)]) == 0
    for table in (own, combined):
        a, b = rows(table)
        assert (a["engagement_label"], a["start_time"]) == ("engaged", "00:00:00.000")
        assert (b["approved"], b["anxiety_cues"], b["end_time"]) == ("y", "looking around", "00:00:17.600")

    # Only the approved scene is cut, at the right length.
    assert find_scenes.main(["--clip", "--out", str(out)]) == 0
    clips = list(out.glob("*/clips/*.mp4"))
    assert [c.name for c in clips] == ["bad_genius_2017_002_13_600-17_600s.mp4"]
    cap = cv2.VideoCapture(str(clips[0]))
    assert abs(cap.get(cv2.CAP_PROP_FRAME_COUNT) - 100) <= 1
    cap.release()

    # Clearing a label works too.
    edit(own, lambda d: d[1].update(approved=""))
    assert find_scenes.main(["--clip", "--out", str(out)]) == 0
    assert rows(combined)[1]["approved"] == ""

    # Re-tuning merges the scenes; the old labels are kept in a separate file.
    assert find_scenes.main([str(videos), "--out", str(out), "--merge-gap", "10"]) == 0
    merged = rows(combined)
    assert [(r["start_time"], r["end_time"]) for r in merged] == [("00:00:00.000", "00:00:17.600")]
    assert merged[0]["engagement_label"] == ""
    backup, = out.glob("*/old_labels_*.csv")
    assert rows(backup)[0]["engagement_label"] == "engaged"
    assert len(list(out.glob("*/thumbs/*.jpg"))) == 1


def test_interrupted_run_continues(videos, tmp_path, monkeypatch):
    seen = []

    def measure(reader, detector, start, end, fps):
        if len(seen) == 2:
            raise KeyboardInterrupt
        seen.append(start)
        return {"people": 5.0, "motion": 0.0, "box_height": 0.3, "box_aspect": 2.0}
    monkeypatch.setattr(analyze, "measure_shot", measure)
    monkeypatch.setattr(analyze, "PersonDetector", lambda *_: None)
    monkeypatch.setattr(find_scenes, "find_weights", lambda name: name)
    monkeypatch.setattr(find_scenes, "SAVE_EVERY", -1)
    assert find_scenes.main([str(videos), "--out", str(tmp_path)]) == 130
    first = list(seen)

    monkeypatch.setattr(analyze, "detect_shots", lambda *_: pytest.fail("shots were detected again"))
    monkeypatch.setattr(analyze, "measure_shot", lambda r, d, start, end, f: seen.append(start) or
                        {"people": 5.0, "motion": 0.0, "box_height": 0.3, "box_aspect": 2.0})
    assert find_scenes.main([str(videos), "--out", str(tmp_path)]) == 0
    assert len(seen) == len(set(seen)) == 4 and seen[:2] == first


def test_one_broken_file_does_not_stop_the_rest(tmp_path, capsys):
    (tmp_path / "Sepet.mp4").write_bytes(b"not a video")
    assert find_scenes.main([str(tmp_path), "--out", str(tmp_path / "out")]) == 1
    assert "FAILED Sepet.mp4" in capsys.readouterr().out


def test_shot_times(videos, tmp_path):
    """Both ways of reading a film agree, and a video that starts after its
    audio is still timed from the start of the file."""
    video = videos / "Bad.Genius.2017.mp4"
    ffmpeg = outputs.find_ffmpeg()
    shots = analyze.detect_shots_ffmpeg(ffmpeg, video, 27.0, False)
    assert shots == analyze.detect_shots_opencv(video, 27.0, False)
    assert [s[0] for s in shots] == [0.0, 4.0, 8.0, 12.0, 13.6]

    late = tmp_path / "late.mkv"
    subprocess.run([ffmpeg, "-loglevel", "error", "-f", "lavfi", "-i", "sine=duration=18", "-itsoffset", "0.5",
                    "-i", str(video), "-map", "1:v", "-map", "0:a", "-c:v", "copy", str(late)], check=True)
    assert [s[0] for s in analyze.detect_shots(late, 27.0, False)][1:] == pytest.approx([4.5, 8.5, 12.5, 14.1], abs=0.05)
    reader = analyze.FrameReader(late)
    before, after = reader.at(4.42)[1], reader.at(4.52)[1]
    reader.close()
    assert np.abs(before.astype(int) - after.astype(int)).mean() > 20   # either side of the cut


def test_filter_and_merge():
    def shot(start, end, people=5.0, motion=0.5, height=0.3, aspect=2.0):
        return {"start": start, "end": end,
                "measured": {"people": people, "motion": motion, "box_height": height, "box_aspect": aspect}}
    shots = [shot(0, 5), shot(5, 9, people=2), shot(9, 14, people=9), shot(19, 24),
             shot(40, 42), shot(50, 60, motion=9), shot(70, 80, height=0.9, aspect=3)]
    assert [(s["start"], s["end"], s["shot_type"]) for s in analyze.build_scenes(shots, DEFAULTS)] == [
        (0, 14, "wide"), (19, 24, "wide"), (70, 80, "close")]
    strict = {**DEFAULTS, "seated_wide_only": True}
    assert [s["start"] for s in analyze.build_scenes(shots, strict)] == [0, 19]


def test_titles_and_settings():
    _, titles = load(ROOT / "config.yaml")
    for name, title in {
        "I.Not.Stupid.Too.2006.mkv": "I Not Stupid Too", "I Not Stupid (2002).mp4": "I Not Stupid",
        "Mắt Biếc 2019.mp4": "Mat Biec", "ada_apa_dengan_cinta.mp4": "Ada Apa Dengan Cinta?",
        "Teachers Diary 2014.mkv": "Teacher's Diary", "Hormones/S01E01.mkv": "Hormones: The Series",
        "holiday.mp4": "holiday",
    }.items():
        assert match_title(name, titles)[0] == title
    for bad in ({"min_poeple": 3}, {"max_motion": "lots"}, {"seated_wide_only": "maybe"}, {"sample_fps": 0}):
        with pytest.raises(ConfigError):
            check(bad, "test")
    assert outputs.timestamp(3725.0415) in ("01:02:05.041", "01:02:05.042")
