"""
Finds the Pi's camera, also when its address changed because of a different Wi-Fi.

Tries the address in .env, then the Pi's name, then the devices on the laptop's own
hotspot (Windows always uses 192.168.137.x for that).
"""
import os
import re
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import cv2

PI_NAME = os.getenv("PI_NAME", "raspberrypi.local")


def _answers(host, port):
    try:
        with socket.create_connection((host, port), timeout=2):
            return True
    except OSError:
        return False


def _by_name(name):
    try:
        return socket.getaddrinfo(name, None, socket.AF_INET)[0][4][0]
    except OSError:
        return None


def _on_hotspot():
    try:
        out = subprocess.run(["arp", "-a"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [ip for ip in sorted(set(re.findall(r"192\.168\.137\.\d+", out))) if ip.rsplit(".", 1)[1] not in ("1", "255")]


def find(source):
    """`source` with an address that answers right now, or `source` itself if none does."""
    source = str(source)
    if not source.startswith("http"):
        return source
    url = urlparse(source)
    port = url.port or 80
    first = _by_name(url.hostname) or url.hostname
    if _answers(first, port):
        return url._replace(netloc=f"{first}:{port}").geturl()
    others = [h for h in dict.fromkeys([_by_name(PI_NAME), *_on_hotspot()]) if h and h != first]
    if others:
        with ThreadPoolExecutor(16) as pool:
            for host, ok in zip(others, pool.map(lambda h: _answers(h, port), others)):
                if ok:
                    print(f"  Found the droid's camera at {host}.")
                    return url._replace(netloc=f"{host}:{port}").geturl()
    return source


def open_camera(source):
    """A capture that gives up after a few seconds without pictures instead of hanging."""
    source = str(source)
    if source.isdigit():
        return cv2.VideoCapture(int(source))
    if source.startswith("http"):
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG,
                                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 6000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
    return cv2.VideoCapture(source)
