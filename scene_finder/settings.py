"""Loads config.yaml and works out which film a file is."""
import re
import unicodedata
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
DEFAULTS = {
    "shot_threshold": 27.0, "sample_fps": 1.0, "model": "yolov8n.pt", "person_conf": 0.35,
    "image_size": 640, "device": "auto",
    "min_people": 4.0, "max_motion": 3.0, "min_duration": 3.0, "merge_gap": 5.0,
    "seated_wide_only": False, "max_box_height": 0.55, "max_box_aspect": 2.2,
    "wide_below": 0.45, "close_above": 0.80,
}
# Changing one of these means the frames must be looked at again.
MEASURE_KEYS = ("sample_fps", "model", "person_conf", "image_size")
FILTER_KEYS = ("min_people", "max_motion", "min_duration", "merge_gap", "seated_wide_only",
               "max_box_height", "max_box_aspect", "wide_below", "close_above")


class ConfigError(Exception):
    pass


def check(values, where):
    """Rejects unknown names and wrong types, so a typo can't be silently ignored."""
    clean = {}
    for key, value in (values or {}).items():
        if key not in DEFAULTS:
            raise ConfigError(f"Unknown setting '{key}' in {where}.")
        kind = type(DEFAULTS[key])
        if kind is bool:
            if not isinstance(value, bool):
                raise ConfigError(f"'{key}' in {where} must be true or false.")
        else:
            try:
                value = kind(value)
            except (TypeError, ValueError):
                raise ConfigError(f"'{key}' in {where} must be a {kind.__name__}, not {value!r}.")
        clean[key] = value
    if not 0 < clean.get("sample_fps", 1) <= 4:
        raise ConfigError(f"'sample_fps' in {where} must be above 0 and at most 4.")
    return clean


def load(path):
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Could not read {path}: {exc}")
    titles = data.get("titles") or []
    for t in titles:
        if not t.get("title"):
            raise ConfigError(f"A film in {path} has no title.")
        t["overrides"] = check(t.get("overrides"), f"overrides for {t['title']}")
    return {**DEFAULTS, **check(data.get("defaults"), "defaults")}, titles


def words(text):
    """'Mắt_Biếc.2019' -> 'mat biec 2019'"""
    text = unicodedata.normalize("NFKD", str(text)).replace("đ", "d").replace("Đ", "D")
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"['’`]", "", text)
    return " ".join(re.findall(r"[a-z0-9]+", text))


def match_title(path, titles):
    """Returns (title, country, overrides). The longest match wins, so
    'I Not Stupid Too' isn't mistaken for 'I Not Stupid'. The folder name is
    tried when the filename doesn't match, e.g. Hormones/S01E01.mkv."""
    path = Path(path)
    for name in (path.stem, path.parent.name):
        best = None
        for t in titles:
            for candidate in [t["title"], *(t.get("aliases") or [])]:
                c = words(candidate)
                if c and f" {c} " in f" {words(name)} " and (best is None or len(c) > best[0]):
                    best = (len(c), t)
        if best:
            t = best[1]
            return t["title"], t.get("country", ""), t["overrides"]
    return path.stem, "", {}
