"""
Trains the posture model (models/posture_model.json) on two Roboflow datasets, both CC BY 4.0:
  "classroom behavior detection" v2 by asad-shafqat: 5 people, close up
  https://universe.roboflow.com/asad-shafqat/classroom-behavior-detection/dataset/2
  "Student Behaviour Detection" v6 by Mywork: crowded classrooms (see classroom_photos.py)

    python train_posture.py "path/to/classroom behavior detection.v2i.yolov8" --photos "path/to/Student Behaviour Detection.v6i.yolov8.zip"

The second one stays zipped. Its file names are too long for Windows to unzip.

The model never sees the pictures, only body and face measurements from
student_reader.py, so it can't learn the clothes or the room.

How it is tested: the first dataset has just 5 people, and 110 of its 119 source videos
have frames in more than one of its train / valid / test folders, so its own
split would score the model on near copies of what it trained on. Instead, each
person is held out in turn and scored by a model that never saw them. In the
classroom photos, whole rooms (or whole videos) are held out the same way.
"""
import argparse
import glob
import json
import os
import re
from multiprocessing import Pool

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = ["looking_forward", "raising_hand", "reading", "sleeping", "turned_around"]   # the dataset's class order
# Who is in each source video, in alphabetical order of the videos. Labelled by
# eye; the letters are shirts (Purple, Teal, Green, dark-green Boy, White).
PEOPLE = ("GTPBPPGPPPTPPTP" "BTPGTPBGTBPTPGT" "TPBTTPBBTGGGPTB" "TTBGTGTGPTGGGPP"
          "GPGGGGBBBGTGTGP" "TTTTGBGBBWGWPGP" "GBWPPWBPPTBTTPT" "BPGPPGTTTGPPTP")
HIDDEN = 32


def _measure(paths):
    import torch
    from student_reader import StudentReader, make_features, mirror
    torch.set_num_threads(3)
    reader = StudentReader(image_size=320, person_conf=0.25)
    rows = []
    for path in paths:
        folder, name = os.path.split(path)
        with open(os.path.join(os.path.dirname(folder), "labels", name[:-4] + ".txt")) as f:
            label = f.read().split()
        if not label:
            continue
        img = cv2.copyMakeBorder(cv2.imread(path), 20, 20, 20, 20, cv2.BORDER_REPLICATE)
        students = reader.read(img)
        if not students:
            continue
        s = max(students, key=lambda q: (q.box[2] - q.box[0]) * (q.box[3] - q.box[1]))
        w = img.shape[1]
        flipped = make_features(mirror(s.keypoints, w), (w - s.box[2], s.box[1], w - s.box[0], s.box[3]),
                                s.pitch, None if s.yaw is None else -s.yaw, s.ear, s.mar)
        rows.append((s.features, flipped, int(label[0]), re.sub(r"_frame.*", "", name)))
    return rows


def load(folder, workers):
    images = sorted(glob.glob(os.path.join(glob.escape(folder), "*", "images", "*.jpg")))
    if not images:
        raise SystemExit(f"No images found in {folder}")
    print(f"Measuring {len(images)} images (about 2 minutes)...")
    with Pool(workers) as pool:
        rows = [r for part in pool.map(_measure, [images[i::workers] for i in range(workers)]) for r in part]
    videos = sorted({r[3] for r in rows})
    if len(videos) != len(PEOPLE):
        raise SystemExit(f"Expected {len(PEOPLE)} source videos but found {len(videos)}: this isn't version 2 of the dataset.")
    who = dict(zip(videos, PEOPLE))
    return (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]),
            np.array([r[2] for r in rows], dtype=np.int64), np.array([who[r[3]] for r in rows]))


def fit(x, y, seed=0, epochs=300):
    import torch
    torch.manual_seed(seed)
    n = len(LABELS)
    mean, std = x.mean(0), x.std(0) + 0.05
    a, b = torch.tensor((x - mean) / std, dtype=torch.float32), torch.tensor(y)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], HIDDEN), torch.nn.ReLU(), torch.nn.Dropout(0.3),
                              torch.nn.Linear(HIDDEN, n))
    weight = torch.tensor(len(y) / (n * np.bincount(y, minlength=n)), dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), 1e-2, weight_decay=0.05)
    for _ in range(epochs):
        opt.zero_grad()
        out = net(a + 0.15 * torch.randn_like(a))      # noise: stops it relying on tiny differences
        torch.nn.functional.cross_entropy(out, b, weight, label_smoothing=0.05).backward()
        opt.step()
    layers = [[net[i].weight.detach().numpy().round(5).tolist(), net[i].bias.detach().numpy().round(5).tolist()] for i in (0, 3)]
    return {"labels": LABELS, "mean": mean.round(5).tolist(), "std": std.round(5).tolist(), "layers": layers}


def predict(model, x):
    h = (x - np.array(model["mean"])) / np.array(model["std"])
    (w1, b1), (w2, b2) = [(np.array(w), np.array(b)) for w, b in model["layers"]]
    return (np.maximum(h @ w1.T + b1, 0) @ w2.T + b2).argmax(1)


def f1_scores(confusion):
    return {LABELS[i]: round(float(2 * confusion[i, i] / max(1, confusion[i].sum() + confusion[:, i].sum())), 3) for i in range(5)}


def main():
    import classroom_photos
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", help="Folder with train/, valid/ and test/ in it")
    ap.add_argument("--photos", required=True, help="Student Behaviour Detection v6, still zipped")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(HERE, "models", "posture_model.json"))
    args = ap.parse_args()
    x, mirrored, y, who = load(args.dataset, args.workers)
    px, pmirrored, behaviour, where = classroom_photos.load(args.photos, args.workers)
    py = np.array([LABELS.index(classroom_photos.POSTURE[b]) for b in behaviour])

    def train_on(people, photos):
        """A model trained on these people from the first dataset and a fair pick of these photos."""
        k = classroom_photos.pick(behaviour, where, photos)
        return fit(np.r_[x[people], mirrored[people], px[k], pmirrored[k]], np.r_[y[people], y[people], py[k], py[k]])

    everyone, every_photo = np.ones(len(y), bool), np.ones(len(py), bool)
    confusion, per_person = np.zeros((5, 5), int), {}
    for person in "PTGB":       # W only ever reads, so W can't be a fair test on their own
        train = who != person
        model = train_on(train, every_photo)
        guess = predict(model, x[~train])
        per_person[person] = round(float((guess == y[~train]).mean()), 3)
        np.add.at(confusion, (y[~train], guess), 1)
    f1 = f1_scores(confusion)
    accuracy, macro = round(float(np.trace(confusion) / confusion.sum()), 3), round(float(np.mean(list(f1.values()))), 3)

    print(f"\nOn people the model never saw: accuracy {accuracy:.1%}, macro F1 {macro:.3f}")
    print("  per held-out person:", per_person)
    print(f"\n  {'actual / predicted':<18}" + "".join(f"{n[:9]:>10}" for n in LABELS) + f"{'F1':>8}")
    for i, name in enumerate(LABELS):
        print(f"  {name:<18}" + "".join(f"{v:>10}" for v in confusion[i]) + f"{f1[name]:>8}")

    videos = sorted({w for w in where if not w.startswith("room")})
    order = np.random.default_rng(0).permutation(len(videos))
    folds = [[w] for w in sorted({w for w in where if w.startswith("room")})] + [[videos[i] for i in order[k::5]] for k in range(5)]
    rooms = np.zeros((5, 5), int)
    for fold in folds:
        test = np.isin(where, fold)
        np.add.at(rooms, (py[test], predict(train_on(everyone, ~test), px[test])), 1)
    room_f1 = f1_scores(rooms)
    room_macro = round(float(np.mean(list(room_f1.values()))), 3)
    print(f"\nIn classrooms the model never saw: accuracy {np.trace(rooms) / rooms.sum():.1%}, macro F1 {room_macro:.3f}")
    print("  F1:", room_f1)

    model = train_on(everyone, every_photo)       # the one that's kept learns from everyone
    model["about"] = {"dataset": "roboflow asad-shafqat/classroom-behavior-detection v2 and Mywork Student Behaviour Detection v6 (both CC BY 4.0)",
                      "images": len(x), "classroom_students": len(px),
                      "test": "leave one person out", "accuracy": accuracy, "macro_f1": macro, "f1": f1,
                      "per_person": per_person, "confusion": confusion.tolist(),
                      "unseen_classrooms": {"macro_f1": room_macro, "f1": room_f1, "confusion": rooms.tolist()}}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(model, f)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
