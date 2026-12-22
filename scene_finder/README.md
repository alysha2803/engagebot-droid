# Scene finder

Searches films and TV episodes you already have for likely classroom scenes, and
lists their timestamps so you can review and label them. The results are
supplementary data for EngageBot (pretraining, out-of-domain testing, demos), not
the main training data.

It only reads files you point it at. It never downloads or uploads anything.

## Before you use the clips: get permission

The films are copyrighted, and many of the actors are minors. **Before using any
clip or thumbnail for model training, confirm with your supervisor or the UM
research ethics office that this use is permitted.** Ask about testing and demos
too. Until then, treat the output as private review material:

- Keep `output/` and the films on your own computer. Git ignores both `output/` and `videos/`.
- Don't post or share clips or thumbnails. In reports, cite the film and timestamps.
- Labels describe acted behaviour, not real students. Say so wherever you use them.

## Set up

Needs Python 3.10 or newer. In this folder:

```powershell
python -m pip install -r requirements.txt
```

The YOLOv8 model file, `yolov8n.pt`, is shared with the droid and sits one folder up. The
tool won't fetch it by itself. If it's missing, download it once from
<https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt>.

**How long it takes.** Roughly 15-20 minutes for a 2-hour 1080p film on a laptop
processor, estimated from short samples: about 8 minutes to find the cuts, and the rest to
count people.

**Use the graphics card (optional).** This only speeds up counting people, so it
helps most with `yolov8s.pt` or `image_size: 960`. The normal install of PyTorch on
Windows only uses the processor. For an NVIDIA card, follow the selector at
<https://pytorch.org/get-started/locally/> and pick a CUDA version (RTX 50 cards
need CUDA 12.8 or newer). The tool then uses the card automatically.

## Use it

1. **Search.** Put whole films in a folder, e.g. `videos/`, and run:

   ```powershell
   python find_scenes.py videos
   ```

   You can stop with Ctrl+C. The same command continues where it stopped and
   skips finished films.

2. **Review.** Open `output/<video>/contact_sheet.html` to see a thumbnail and the
   times of each scene.

3. **Label.** Fill in the empty columns of `output/all_scenes.csv`, or of one
   film's own CSV. Type `y` under `approved` for scenes you want as clips. Save as
   CSV and close Excel. Edits in either file are copied to the other.

4. **Cut the approved scenes** into `output/<video>/clips/`:

   ```powershell
   python find_scenes.py --clip
   ```

| Label column | What to type |
|---|---|
| `engagement_label` | `engaged`, `disengaged` or `unsure` |
| `anxiety_cues` | Free text, e.g. fidgeting, looking around, hesitation |
| `camera_angle_similar_to_droid` | `y` or `n` |
| `notes` | Anything |
| `approved` | `y` to cut this scene with `--clip` |

Only edit these columns. The times are kept separately, so changes to the others
are ignored and overwritten (Excel often mangles the times; that's harmless).

## Tune it

Defaults and per-film overrides are in `config.yaml`. Every setting is also a flag:

```powershell
python find_scenes.py videos --min-people 6 --max-motion 5
python find_scenes.py videos/BadGenius.mkv --seated-wide-only
```

| Problem | Try |
|---|---|
| Classroom scenes are missed | Lower `min_people`, raise `max_motion`, or use `yolov8s.pt` or `image_size: 960` |
| Too many crowds, canteens, assemblies | Raise `min_people`, turn on `seated_wide_only` |
| Scenes are cut into pieces | Raise `merge_gap` |
| Too slow | Use the graphics card (above), or a 720p copy of the film |

Changing a filter setting reuses the saved measurements, so it's quick. Labels
move to the new scenes when they overlap by at least 80%. If a labelled scene no
longer has a match, the old table is saved as `old_labels_<date>.csv`.

## How it decides

1. PySceneDetect splits the film into shots.
2. For shots of at least `min_duration`, YOLOv8 counts people in one frame per second.
3. Camera movement is the typical shift of the whole picture between two frames
   0.2 seconds apart, so students moving in front of a still camera hardly count.
4. Shots that pass every threshold are kept, and nearby ones are merged.

## Limits

- It finds *groups of people filmed by a still camera*, not classrooms. Expect
  canteens, meetings and buses too; that's what your review is for.
- A merged scene can include short close-ups between its wide shots.
- `seated_wide_only` guesses from box shapes. It can't really tell who is sitting.
- People at the back or hidden behind others are often missed.

## Test

```powershell
python -m pytest tests
```

This builds a 17-second sample clip with known scenes and runs the whole process on it.
