for now just basic camera, but it uses raspberry pi camera and syncs with db and mobile app

## What the droid decides

For each student, from the last few seconds: `focused`, `engaged` (hand up), `distracted`
(turned away or on a phone), `spacing_out`, `sleepy` or `anxious`. The rules and their limits are at the top of `student_states.py`.
`anxious` only means possible cues (restless, touching the face, glancing around). A camera
can't tell how someone feels, so treat it as "worth a check".

- `student_reader.py` finds every student (YOLOv8-Pose), then zooms in on each face (MediaPipe)
- `models/posture_model.json` is the trained posture model; `train_posture.py` makes it
- `yolov8n.pt` spots phones in hands (downloaded automatically if it's missing)
- `student_states.py` turns several seconds of posture and movement into a state
- `classroom_session.py` (live) and `clip_lab.py` (tests) both use these, so what is tested is what runs

## Testing on videos

Put videos in `clips/` (ignored by Git), then:

    python clip_lab.py run                    # every video at once
    python clip_lab.py label --name khaira    # one key press per student
    python clip_lab.py score                  # accuracy, F1, common mistakes

After changing a rule at the top of `student_states.py`: the `_SHARE` limits, `GLANCES` and
`FIDGET_SPEED` only need `score` again. Anything else needs `run` first.

For the report: the rules were adjusted while looking at the eight Cinemata films, so a score on
those is optimistic. Quote the score on videos that weren't used for adjusting, such as your own
acted recordings (`score` lists each video separately).

Quick code checks: `python -m pytest tests/test_states.py`

## Training data

"classroom behavior detection" v2 by asad-shafqat on Roboflow, CC BY 4.0 (credit it in the report).
It has only 5 people, so the model is tested by leaving out one person at a time.
On people it never saw: 90.1% for the model alone (macro F1 0.897), 89.2% (0.888) with the face checks in
`student_states.py`. The checks are there because the model alone called many front-facing students in the
films "turned around".
