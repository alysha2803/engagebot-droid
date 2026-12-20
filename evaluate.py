"""
Phase 8: compares run_on_video.py's predictions against human-labeled
ground truth and reports precision/recall/F1/confusion matrix for the
engagement level classification (high/medium/low) -- the project's own
NFR02 metric.

Matching: for each ground-truth row (elapsed_seconds, student_name,
true_level), finds that student's nearest prediction in time, within
--tolerance seconds. A ground-truth row with no prediction close enough is
reported as UNMATCHED rather than silently dropped or guessed -- a high
unmatched count usually means recognition lost that student around that
time, which is itself a finding, not just missing data.

No external ML library required (no scikit-learn dependency) -- precision/
recall/F1 for 3 classes is simple enough to compute directly and keeps this
script runnable with nothing beyond the stdlib.

The core scoring function (score_classification) is reused by
generate_accuracy_report.py for the whole-class aggregate accuracy section
too -- "compare predicted vs true category, report a confusion matrix" is
the same computation in both places, just fed different pairs.

Usage:
    python evaluate.py predictions.csv ground_truth.csv --tolerance 5
"""
import argparse
import csv
from collections import defaultdict

LEVELS = ["high", "medium", "low"]


def load_predictions(path):
    by_student = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            by_student[row["student_name"]].append(
                (float(row["elapsed_seconds"]), row["level"])
            )
    for name in by_student:
        by_student[name].sort()
    return by_student


def nearest_prediction(preds_for_student, t, tolerance):
    best = None
    best_dt = None
    for pt, level in preds_for_student:
        dt = abs(pt - t)
        if dt <= tolerance and (best_dt is None or dt < best_dt):
            best, best_dt = level, dt
    return best


def score_classification(pairs, labels=LEVELS):
    """Shared scoring core: `pairs` is a list of (true_label, pred_label).
    Returns a dict with the confusion matrix, per-class precision/recall/F1,
    macro F1, and overall accuracy -- used for engagement-level accuracy
    here, and for whole-class aggregate accuracy in
    generate_accuracy_report.py. Returns None if `pairs` is empty."""
    if not pairs:
        return None

    confusion = {t: {p: 0 for p in labels} for t in labels}
    for true_label, pred_label in pairs:
        confusion[true_label][pred_label] += 1

    total = len(pairs)
    correct = sum(confusion[l][l] for l in labels)
    accuracy = correct / total

    per_class = {}
    f1s = []
    for label in labels:
        tp = confusion[label][label]
        fp = sum(confusion[t][label] for t in labels if t != label)
        fn = sum(confusion[label][p] for p in labels if p != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1}
        f1s.append(f1)

    return {
        "labels": labels,
        "confusion": confusion,
        "total": total,
        "accuracy": accuracy,
        "per_class": per_class,
        "macro_f1": sum(f1s) / len(f1s),
    }


def format_report(result, title="Classification accuracy"):
    """Renders a score_classification() result as the same text report
    evaluate.py has always printed -- factored out so
    generate_accuracy_report.py can reuse the exact same formatting."""
    labels = result["labels"]
    lines = [f"\n{title}", f"Overall accuracy: {result['accuracy']:.1%}  (n={result['total']})\n"]

    lines.append("Confusion matrix (rows=true, cols=predicted):")
    lines.append("            " + "".join(f"{p:>10}" for p in labels))
    for t in labels:
        lines.append(f"{t:>10}  " + "".join(f"{result['confusion'][t][p]:>10}" for p in labels))

    lines.append("\nPer-class precision / recall / F1:")
    for label in labels:
        m = result["per_class"][label]
        lines.append(f"  {label:>8}:  precision={m['precision']:.2f}  recall={m['recall']:.2f}  f1={m['f1']:.2f}")

    lines.append(f"\nMacro-averaged F1: {result['macro_f1']:.2f}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions_csv")
    parser.add_argument("ground_truth_csv")
    parser.add_argument("--tolerance", type=float, default=5.0, help="Max seconds between a ground-truth point and its matched prediction")
    args = parser.parse_args()

    predictions = load_predictions(args.predictions_csv)

    pairs = []       # (true_level, pred_level)
    unmatched = []    # ground-truth rows with no nearby prediction

    with open(args.ground_truth_csv, newline="") as f:
        for row in csv.DictReader(f):
            true_level = row["true_level"].strip().lower()
            if not true_level:
                continue   # left blank on purpose -- not confident, skip
            if true_level not in LEVELS:
                print(f"  [WARN] skipping row with unrecognized true_level={true_level!r}")
                continue

            name = row["student_name"]
            t = float(row["elapsed_seconds"])
            pred = nearest_prediction(predictions.get(name, []), t, args.tolerance)
            if pred is None:
                unmatched.append((t, name))
            else:
                pairs.append((true_level, pred))

    result = score_classification(pairs)
    if result is None:
        print("No matched ground-truth rows -- nothing to evaluate. Check student names match exactly between the two CSVs.")
        return

    print(f"\nMatched {result['total']} ground-truth points ({len(unmatched)} unmatched, tolerance={args.tolerance}s)")
    print(format_report(result, title="Per-student engagement-level accuracy"))

    if unmatched:
        print(f"\n{len(unmatched)} ground-truth point(s) had no prediction within {args.tolerance}s -- "
              "likely a recognition/tracking gap at that moment, worth checking:")
        for t, name in unmatched[:10]:
            print(f"  t={t:.1f}s  student={name}")
        if len(unmatched) > 10:
            print(f"  ... and {len(unmatched) - 10} more")


if __name__ == "__main__":
    main()
