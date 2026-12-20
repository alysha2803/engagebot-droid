"""
Generates a ground-truth labeling template for WHOLE-CLASS aggregate
accuracy -- "looking at the room as a whole at this moment, was the general
engagement level high/medium/low" -- a holistic judgment, separate from and
coarser than labeling each student individually (make_gt_template.py).

This is the "as a whole, in a classroom setting" number: it checks whether
the system's class-average score at a given moment matches a human's
overall impression of the room, not whether any one student's score was
exactly right.

Usage:
    python make_class_gt_template.py predictions.csv --out class_ground_truth.csv --interval 10
"""
import argparse
import csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions_csv")
    parser.add_argument("--out", default="class_ground_truth.csv")
    parser.add_argument("--interval", type=float, default=10.0, help="Seconds between label points")
    args = parser.parse_args()

    with open(args.predictions_csv, newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print("No prediction rows found -- nothing to template.")
        return

    max_t = max(float(r["elapsed_seconds"]) for r in rows)

    template_rows = []
    t = 0.0
    while t <= max_t:
        template_rows.append({"elapsed_seconds": round(t, 1), "true_class_level": ""})
        t += args.interval

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["elapsed_seconds", "true_class_level"])
        writer.writeheader()
        writer.writerows(template_rows)

    print(f"Wrote {len(template_rows)} label point(s) to {args.out}")
    print("For each row: watch that moment in the video and judge the ROOM AS A WHOLE")
    print("(not any one student) as high/medium/low engagement. Delete rows you're not")
    print("confident about rather than guessing.")


if __name__ == "__main__":
    main()
