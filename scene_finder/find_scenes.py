"""
Finds likely classroom scenes in films and TV episodes you already have, and
lists their timestamps for you to review. See README.md.

    python find_scenes.py videos
    python find_scenes.py --clip
"""
import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

import analyze
import outputs
from settings import DEFAULTS, FILTER_KEYS, HERE, MEASURE_KEYS, ConfigError, check, load, match_title, words

VIDEO_TYPES = {".mp4", ".mkv", ".avi", ".mov", ".webm"}
SAVE_EVERY = 30   # seconds between progress saves inside one film


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Find classroom scenes in local video files.")
    p.add_argument("input", nargs="?", type=Path, help="a video file, or a folder of them (subfolders included)")
    p.add_argument("--out", type=Path, default=HERE / "output", help="output folder (default: scene_finder/output)")
    p.add_argument("--config", type=Path, default=HERE / "config.yaml")
    p.add_argument("--clip", action="store_true",
                   help="don't search; cut the scenes marked y in the 'approved' column into mp4 files")
    p.add_argument("--force", action="store_true", help="process videos again from the start (labels are kept)")
    group = p.add_argument_group("settings (each overrides config.yaml)")
    for key, value in DEFAULTS.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            group.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        else:
            group.add_argument(flag, type=type(value), default=None, metavar=type(value).__name__.upper())
    args = p.parse_args(argv)
    if not args.clip and args.input is None:
        p.error("give a video file or a folder of videos")
    return args


def find_videos(source, out):
    if source.is_file():
        files = [source]
    elif source.is_dir():
        files = sorted(f for f in source.rglob("*") if f.is_file())
    else:
        raise ConfigError(f"{source} doesn't exist.")
    return [f.resolve() for f in files if f.suffix.lower() in VIDEO_TYPES and out not in f.resolve().parents]


def load_state(folder):
    try:
        return json.loads((folder / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save_state(folder, state):
    outputs.write_atomic(folder / "state.json", json.dumps(state, ensure_ascii=False).encode("utf-8"))


def all_states(out):
    """Every video with results, including one now being re-processed."""
    states = [load_state(f.parent) for f in sorted(out.glob("*/state.json"))]
    return [s for s in states if s and (s["done"] or s["scenes"])]


def is_same_video(state, video):
    """True for the same path, or for a file that has since been moved."""
    old = Path(state["video"])
    return old == video or (old.name == video.name and not old.exists()
                            and state["source"]["size"] == video.stat().st_size)


def output_folder(out, video):
    """One folder per video. Different files with the same name get _2, _3, ..."""
    base = re.sub(r"\s+", "_", words(video.stem)) or "video"
    n = 1
    while True:
        folder = out / (base if n == 1 else f"{base}_{n}")
        state = load_state(folder)
        if state is None or is_same_video(state, video):
            return folder
        n += 1


def sync_labels(out, states):
    """Labels can be typed in a film's own CSV or in the combined one. Compares
    both with what was last saved, and keeps whichever was edited (the film's
    own CSV wins if both were)."""
    combined = outputs.read_labels(out / "all_scenes.csv")
    for state in states:
        own = outputs.read_labels(out / state["slug"] / f"{state['slug']}.csv")
        for scene in state["scenes"]:
            for table in (combined, own):
                row = table.get(scene["id"])
                if row is None or not outputs.row_is_for(row, scene):
                    continue
                edited = {c: (row.get(c) or "").strip() for c in outputs.LABELS}
                scene.setdefault("edits", {}).update(
                    {c: v for c, v in edited.items() if v != scene["labels"][c]})
            scene["labels"].update(scene.pop("edits", {}))


def write_tables(out, states):
    states = sorted(states, key=lambda s: s["slug"])
    for state in states:
        outputs.write_csv(out / state["slug"] / f"{state['slug']}.csv",
                          [outputs.scene_row(state, s) for s in state["scenes"]])
    outputs.write_csv(out / "all_scenes.csv", [outputs.scene_row(st, s) for st in states for s in st["scenes"]])
    # Saved last: if a CSV was locked, the edits in it are picked up next time.
    for state in states:
        save_state(out / state["slug"], state)


def carry_labels(old, new):
    """Copies labels to the matching new scenes (at least 80% overlap). Returns
    how many labelled scenes had no match."""
    lost = 0
    for o in old:
        if not any(o["labels"].values()):
            continue
        for n in new:
            both = min(o["end"], n["end"]) - max(o["start"], n["start"])
            either = max(o["end"], n["end"]) - min(o["start"], n["start"])
            if both / either >= 0.8:
                n["labels"] = dict(o["labels"])
                break
        else:
            lost += 1
    return lost


def find_weights(name):
    for path in (HERE / name, HERE.parent / name, Path(name)):
        if path.is_file():
            return path
    raise ConfigError(f"Model file '{name}' not found. Put it in {HERE.parent} (see 'Set up' in README.md).")


def measure_shots(video, folder, state, s, reader, detectors, progress):
    # Shots that are too short can't qualify, so don't spend time on them.
    todo = [x for x in state["shots"] if "measured" not in x and x["end"] - x["start"] >= s["min_duration"]]
    if not todo:
        return
    key = (s["model"], s["person_conf"], s["image_size"], s["device"])
    if key not in detectors:
        detectors[key] = analyze.PersonDetector(find_weights(s["model"]), *key[1:])
    saved = time.monotonic()
    with tqdm(total=sum(round(x["end"] - x["start"]) for x in todo), unit="s", desc="Counting people",
              disable=not progress) as bar:
        for shot in todo:
            shot["measured"] = analyze.measure_shot(reader, detectors[key], shot["start"], shot["end"], s["sample_fps"])
            bar.update(round(shot["end"] - shot["start"]))
            if time.monotonic() - saved > SAVE_EVERY:
                save_state(folder, state)
                saved = time.monotonic()
    save_state(folder, state)


def process(video, folder, title, country, s, force, detectors, progress=True):
    """Returns (state, changed). Picks up where an interrupted run stopped. The
    caller saves the finished state, together with the CSVs."""
    stat = video.stat()
    source = {"size": stat.st_size, "mtime": round(stat.st_mtime)}
    measure = {k: s[k] for k in MEASURE_KEYS}
    filters = {k: s[k] for k in FILTER_KEYS}
    about = {"title": title, "country": country, "video": str(video)}
    state = load_state(folder)
    old_scenes = state["scenes"] if state else []
    same_shots = (state is not None and not force and state["source"] == source
                  and state["shot_threshold"] == s["shot_threshold"])

    if same_shots and state["done"] and state["measure"] == measure and state["filters"] == filters:
        changed = any(state[k] != v for k, v in about.items())
        state.update(about)
        return state, changed

    if not same_shots:
        shots = analyze.detect_shots(video, s["shot_threshold"], progress)
        if not shots:
            raise RuntimeError("no frames could be read")
        state = {"slug": folder.name, "source": source, "shot_threshold": s["shot_threshold"],
                 "scenes": old_scenes, "shots": [{"start": a, "end": b} for a, b in shots]}
    elif state["measure"] != measure:
        for shot in state["shots"]:
            shot.pop("measured", None)
    state.update(about, measure=measure, done=False)
    save_state(folder, state)

    reader = analyze.FrameReader(video)
    try:
        measure_shots(video, folder, state, s, reader, detectors, progress)
        scenes = analyze.build_scenes(state["shots"], s)
        for i, scene in enumerate(scenes, 1):
            scene["id"] = f"{folder.name}_{i:03}"
            scene["labels"] = dict.fromkeys(outputs.LABELS, "")
        lost = carry_labels(old_scenes, scenes)
        if lost:
            backup = folder / f"old_labels_{time.strftime('%Y%m%d_%H%M%S')}.csv"
            outputs.write_csv(backup, [outputs.scene_row(state, o) for o in old_scenes])
            print(f"  {lost} labelled scene(s) no longer match any scene. The old table is in {backup.name}.")
        for thumb in (folder / "thumbs").glob(f"{folder.name}_*.jpg"):
            thumb.unlink()
        for scene in scenes:
            outputs.save_thumbnail(reader, scene, folder / "thumbs" / f"{scene['id']}.jpg")
    finally:
        reader.close()

    state.update(scenes=scenes, filters=filters, done=True)
    outputs.contact_sheet(state, folder / "contact_sheet.html")
    return state, True


def cut_clips(out):
    states = all_states(out)
    if not states:
        raise ConfigError(f"No results in {out} yet. Run the search first.")
    sync_labels(out, states)
    write_tables(out, states)
    approved = [(st, s) for st in states for s in st["scenes"] if s["labels"]["approved"].lower() in ("y", "yes")]
    if not approved:
        print("No scenes are approved yet. Type y in the 'approved' column, save the CSV, then run --clip again.")
        return 0
    ffmpeg = outputs.find_ffmpeg()
    if not ffmpeg:
        raise ConfigError("ffmpeg not found. Run: pip install imageio-ffmpeg")
    made = skipped = failed = 0
    for state, scene in tqdm(approved, unit="clip", desc="Cutting clips"):
        # The times are in the name, so a clip is never confused with another
        # scene that got the same number after re-tuning.
        span = f"{scene['start']:.3f}-{scene['end']:.3f}".replace(".", "_")
        path = out / state["slug"] / "clips" / f"{scene['id']}_{span}s.mp4"
        if path.exists():
            skipped += 1
            continue
        try:
            if not Path(state["video"]).is_file():
                raise RuntimeError(f"{state['video']} is missing. If you moved it, run the search on its new folder.")
            outputs.cut_clip(ffmpeg, state["video"], scene, path)
            made += 1
        except RuntimeError as exc:
            failed += 1
            tqdm.write(f"  FAILED {scene['id']}: {exc}")
    print(f"{made} clip(s) cut, {skipped} already there, {failed} failed. Folder: {out / '<video>' / 'clips'}")
    return 1 if failed else 0


def print_summary(states, failures, out):
    films = defaultdict(lambda: [0, 0, 0.0])
    for state in states:
        seconds = sum(s["end"] - s["start"] for s in state["scenes"])
        for name in (state["title"][:31], "Total"):
            films[name][0] += 1
            films[name][1] += len(state["scenes"])
            films[name][2] += seconds / 60
    total = films.pop("Total", [0, 0, 0.0])
    print(f"\n{'Film':<32}{'Files':>7}{'Scenes':>8}{'Minutes':>9}")
    for name, (files, scenes, minutes) in [*films.items(), ("Total", total)]:
        print(f"{name:<32}{files:>7}{scenes:>8}{minutes:>9.1f}")
    for video, reason in failures:
        print(f"FAILED {video.name}: {reason}")
    if states:
        print(f"\nReview: {out / '<video>' / 'contact_sheet.html'}\nLabel:  {out / 'all_scenes.csv'}")


def run(args):
    if args.clip:
        return cut_clips(args.out)
    defaults, titles = load(args.config)
    flags = check({k: getattr(args, k) for k in DEFAULTS if getattr(args, k) is not None}, "the command line")
    videos = find_videos(args.input, args.out)
    if not videos:
        raise ConfigError(f"No video files (.mp4, .mkv, .avi, .mov, .webm) found in {args.input}.")

    # Save any labels typed since the last run before anything is rewritten.
    states = all_states(args.out)
    if states:
        sync_labels(args.out, states)
        write_tables(args.out, states)

    done, failures, detectors = [], [], {}
    for n, video in enumerate(videos, 1):
        title, country, overrides = match_title(video, titles)
        s = {**defaults, **overrides, **flags}
        print(f"\n[{n}/{len(videos)}] {video.name}  ({title}{', ' + country if country else ''})")
        try:
            state, changed = process(video, output_folder(args.out, video), title, country, s, args.force, detectors)
        except (ConfigError, outputs.FileInUse):
            raise
        except Exception as exc:   # one broken file shouldn't stop the rest
            print(f"  FAILED: {exc}")
            failures.append((video, exc))
            continue
        if changed:
            write_tables(args.out, [x for x in all_states(args.out) if x["slug"] != state["slug"]] + [state])
        print(f"  {'' if changed else 'Already done. '}{len(state['scenes'])} scene(s).")
        done.append(state)
    print_summary(done, failures, args.out)
    return 1 if failures else 0


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = parse_args(argv)
    args.out = args.out.resolve()
    try:
        return run(args)
    except (ConfigError, outputs.FileInUse) as exc:
        print(f"ERROR: {exc}")
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to continue.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
