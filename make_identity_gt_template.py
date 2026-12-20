"""
Generates a ground-truth labeling template for RECOGNITION accuracy --
"did the system correctly tell people apart" -- separate from engagement-
level accuracy (make_gt_template.py / evaluate.py already cover that).

Groups predictions.csv (from run_on_video.py) by track_id -- one continuous
physical appearance, regardless of what identity the system assigned it --
and lists each track's time range plus whatever name the system predicted
for it, so you only need to watch the video once per track and say who it
actually was, instead of re-judging identity at every single sample point.

Usage:
    python make_identity_gt_template.py predictions.csv --out identity_ground_truth.csv
"""
import argparse
import csv
from collections import Counter, defaultdict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions_csv")
    parser.add_argument("--out", default="identity_ground_truth.csv")
    args = parser.parse_args()

    with open(args.predictions_csv, newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print("No prediction rows found -- nothing to template.")
        return

    by_track = defaultdict(list)
    for r in rows:
        by_track[r["track_id"]].append(r)

    template_rows = []
    for track_id, track_rows in by_track.items():
        times = [float(r["elapsed_seconds"]) for r in track_rows]
        names = Counter(r["student_name"] for r in track_rows if r["student_name"])
        predicted_name = names.most_common(1)[0][0] if names else "(never recognized)"
        template_rows.append({
            "track_id": track_id,
            "start_seconds": round(min(times), 1),
            "end_seconds": round(max(times), 1),
            "frame_count": len(track_rows),
            "predicted_name": predicted_name,
            "true_identity": "",
        })

    template_rows.sort(key=lambda r: r["start_seconds"])

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "track_id", "start_seconds", "end_seconds", "frame_count", "predicted_name", "true_identity",
        ])
        writer.writeheader()
        writer.writerows(template_rows)

    print(f"Wrote {len(template_rows)} track(s) to {args.out}")
    print("For each row: watch that time range in the video and fill in true_identity")
    print("with the real student's name (or 'unknown person' if it was never a real")
    print("enrolled student, e.g. a passerby). Leave blank and delete the row if you")
    print("genuinely can't tell -- don't guess.")
    print("\nTip: a track with a very short frame_count/time range is often a false")
    print("detection (e.g. a brief misdetection), not a real missed person -- check")
    print("those first, they're usually not worth labeling at all.")


if __name__ == "__main__":
    main()
