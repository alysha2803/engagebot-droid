"""
The single accuracy report: runs all three evaluations together and prints
one combined document, ready to drop into an FYP evaluation chapter.

    1. IDENTITY ACCURACY       -- "did it correctly tell people apart?"
       (make_identity_gt_template.py)
    2. ENGAGEMENT-LEVEL ACCURACY -- "was each student's score right?"
       (make_gt_template.py, same as evaluate.py)
    3. WHOLE-CLASS ACCURACY    -- "was the room-as-a-whole read right?"
       (make_class_gt_template.py)

These are deliberately kept as three SEPARATE numbers, not one blended
score -- a system can tell people apart perfectly but still misjudge
engagement, or vice versa, and collapsing them into one number would hide
which part actually needs fixing. Any section is optional: pass only the
ground-truth files you've actually prepared.

Usage:
    python generate_accuracy_report.py predictions.csv \\
        --identity-gt identity_ground_truth.csv \\
        --engagement-gt ground_truth.csv \\
        --class-gt class_ground_truth.csv \\
        --out accuracy_report.txt
"""
import argparse
import csv
from collections import defaultdict

from droid import score_to_level
from evaluate import load_predictions, nearest_prediction, score_classification, format_report


def _norm(name):
    return (name or "").strip().lower()


def run_identity_section(predictions_csv, identity_gt_csv):
    with open(identity_gt_csv, newline="") as f:
        rows = list(csv.DictReader(f))

    pairs = []        # (true_identity, predicted_name)
    skipped = 0
    for row in rows:
        true_identity = row["true_identity"].strip()
        if not true_identity:
            skipped += 1
            continue
        pairs.append((true_identity, row["predicted_name"].strip()))

    if not pairs:
        return "\nIDENTITY ACCURACY: no labeled tracks -- nothing to evaluate.\n"

    correct = sum(1 for t, p in pairs if _norm(t) == _norm(p))
    total = len(pairs)
    accuracy = correct / total

    confusions = defaultdict(lambda: defaultdict(int))
    for true_identity, predicted_name in pairs:
        if _norm(true_identity) != _norm(predicted_name):
            confusions[true_identity][predicted_name] += 1

    lines = ["\n" + "=" * 70, "1. IDENTITY ACCURACY -- did it correctly tell people apart?", "=" * 70]
    lines.append(f"Correctly identified: {correct}/{total} tracks ({accuracy:.1%})")
    if skipped:
        lines.append(f"({skipped} track(s) left unlabeled, skipped)")

    if confusions:
        lines.append("\nMisidentifications (true person -> what it was called instead):")
        for true_identity, wrong_preds in confusions.items():
            for predicted_name, count in wrong_preds.items():
                lines.append(f"  {true_identity}  ->  {predicted_name or '(unrecognized)'}   x{count}")
    else:
        lines.append("\nNo misidentifications -- every labeled track was correctly recognized.")

    return "\n".join(lines)


def run_engagement_section(predictions_csv, engagement_gt_csv, tolerance):
    predictions = load_predictions(predictions_csv)
    pairs = []
    unmatched = 0
    with open(engagement_gt_csv, newline="") as f:
        for row in csv.DictReader(f):
            true_level = row["true_level"].strip().lower()
            if not true_level:
                continue
            if true_level not in ["high", "medium", "low"]:
                continue
            pred = nearest_prediction(predictions.get(row["student_name"], []), float(row["elapsed_seconds"]), tolerance)
            if pred is None:
                unmatched += 1
            else:
                pairs.append((true_level, pred))

    result = score_classification(pairs)
    header = "\n" + "=" * 70 + "\n2. PER-STUDENT ENGAGEMENT-LEVEL ACCURACY -- was each score right?\n" + "=" * 70
    if result is None:
        return header + "\nNo matched ground-truth rows -- nothing to evaluate."
    body = format_report(result, title="")
    footer = f"\n({unmatched} ground-truth point(s) unmatched within {tolerance}s)" if unmatched else ""
    return header + body + footer


def run_class_section(predictions_csv, class_gt_csv, tolerance):
    with open(predictions_csv, newline="") as f:
        all_rows = [(float(r["elapsed_seconds"]), float(r["score"])) for r in csv.DictReader(f)]

    pairs = []
    unmatched = 0
    with open(class_gt_csv, newline="") as f:
        for row in csv.DictReader(f):
            true_level = row["true_class_level"].strip().lower()
            if not true_level or true_level not in ["high", "medium", "low"]:
                continue
            t = float(row["elapsed_seconds"])
            nearby_scores = [s for pt, s in all_rows if abs(pt - t) <= tolerance]
            if not nearby_scores:
                unmatched += 1
                continue
            class_avg = sum(nearby_scores) / len(nearby_scores)
            pairs.append((true_level, score_to_level(class_avg)))

    result = score_classification(pairs)
    header = "\n" + "=" * 70 + "\n3. WHOLE-CLASS ACCURACY -- was the room-as-a-whole read right?\n" + "=" * 70
    if result is None:
        return header + "\nNo matched ground-truth rows -- nothing to evaluate."
    body = format_report(result, title="")
    footer = f"\n({unmatched} ground-truth point(s) unmatched -- no predictions near that time)" if unmatched else ""
    return header + body + footer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions_csv")
    parser.add_argument("--identity-gt", help="identity_ground_truth.csv from make_identity_gt_template.py")
    parser.add_argument("--engagement-gt", help="ground_truth.csv from make_gt_template.py")
    parser.add_argument("--class-gt", help="class_ground_truth.csv from make_class_gt_template.py")
    parser.add_argument("--tolerance", type=float, default=5.0)
    parser.add_argument("--out", help="Also write the report to this text file")
    args = parser.parse_args()

    if not any([args.identity_gt, args.engagement_gt, args.class_gt]):
        print("Pass at least one of --identity-gt / --engagement-gt / --class-gt.")
        return

    sections = ["ENGAGEBOT ACCURACY REPORT", f"Predictions: {args.predictions_csv}"]

    if args.identity_gt:
        sections.append(run_identity_section(args.predictions_csv, args.identity_gt))
    if args.engagement_gt:
        sections.append(run_engagement_section(args.predictions_csv, args.engagement_gt, args.tolerance))
    if args.class_gt:
        sections.append(run_class_section(args.predictions_csv, args.class_gt, args.tolerance))

    report = "\n".join(sections) + "\n"
    print(report)

    if args.out:
        with open(args.out, "w") as f:
            f.write(report)
        print(f"\nReport also written to {args.out}")


if __name__ == "__main__":
    main()
