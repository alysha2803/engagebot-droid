for now just basic camera, but it uses raspberry pi camera and syncs with db and mobile app

## What the droid decides

For each student, from the last few seconds: `focused`, `engaged` (hand up), `distracted`
(turned away, on a phone, or chatting with someone beside them), `spacing_out`, `sleepy` or `anxious`. The rules and their limits are at the top of `student_states.py`.
`anxious` only means possible cues (restless, touching the face, glancing around). A camera
can't tell how someone feels, so treat it as "worth a check".

- `student_reader.py` finds every student (YOLOv8-Pose), then zooms in on each face (MediaPipe)
- `models/posture_model.json` is the trained posture model; `train_posture.py` makes it
- `yolov8n.pt` spots phones in hands (downloaded automatically if it's missing)
- `student_states.py` turns several seconds of posture and movement into a state
- `live_view.py` keeps the live picture smooth while the detection runs behind it; it only changes what is shown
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

Two Roboflow datasets, both CC BY 4.0 (credit both in the report):

- "classroom behavior detection" v2 by asad-shafqat: 5 people, close up
- "Student Behaviour Detection" v6 by Mywork: crowded classrooms, read by `classroom_photos.py`

`train_posture.py` says how to run it. It takes several minutes. The model is only ever scored on people or rooms it never saw:

| Posture model | First dataset (macro F1) | Crowded classrooms (macro F1) |
|---|---|---|
| Before, first dataset only | 0.897 | 0.24 |
| Now, both datasets | 0.901 | 0.49 |

It mistakes writing for sleeping much less often, but in crowded classrooms it also misses more students who really are asleep.
The face checks in `student_states.py` are there because the model alone called many front-facing students in the
films "turned around". A hand on the head doesn't count as a raised hand (`ON_HEAD` and the two limits below it).

## If the internet drops during a lesson

The lesson keeps going and is saved in `sessions/` on the laptop. It's sent when the lesson
ends. If that fails, run `python lesson_store.py` later. `sessions/` holds face data and is
never committed.

`python -m pytest tests` checks the matching (`people.py`) and the saving (`lesson_store.py`).
