# Benchmark 01 — inverted split from 2D pose

## Goal and current result

Detect the inverted split phase from the existing pose notebook export. The
original classifier uses leg opening and vertical torso direction. The next
variant adds the smaller of the two knee angles to test whether a folded pose
can be rejected without losing a true split.

Both classifiers were trained on the same labeled windows from one recording
(6 positive and 50 negative frames). Each scored 331 of 443 frames. The other
112 had multiple person detections and were left unknown. Both recovered the
annotated example and produced the same additional folded-pose false positive.
The knee feature alone did not remove the error in this replay. The recording
used for training is a diagnostic replay. Independent validation is pending.

## Reproduce

Run the pose notebook on team-authorized footage to obtain a results ZIP or
`poses.json`. Keep those files and any labels, models fitted on team footage,
and per-frame exports outside this public repository. The CLI also accepts
synthetic pose exports for development.

```bash
python -m pip install numpy==2.3.5 scikit-learn==1.8.0
python experiments/split_benchmark/split_benchmark.py /path/to/poses.json \
  --model /path/to/split_model.json --timeline /path/to/timeline.csv
```

Use the pilot's original `split_model.json` for frozen inference. It is a
classifier on top of pose coordinates. It consumes the pose export and writes
a score, predicted state and pose status at each source timestamp, and prints
candidate intervals as JSON. Unknown frames break an interval. The pilot uses
score threshold 0.5 and a minimum duration of 0.20 seconds.

To train on local labels, add `--labels /path/to/labels.csv`. Use the header
`start_s,end_s,label` with nonoverlapping windows in one recording. Use label
1 for an inverted split and label 0 for a checked non-split. Leave ambiguous
frames outside these windows. Include upright movement and difficult inverted
negatives such as folded poses and partial splits. Add `--with-knees` to train
the knee-angle variant. Without `--labels`, the CLI applies the saved model.

## Plan for the next experiment

1. **Ori — labels and clip selection.** Select a separate performance of the
   original exercise if available. Separately reserve a clear inverted split
   from another entry and a half-straddle/folded example as challenge clips.
   Label start/end before viewing predictions. Record entry, forearm contact,
   roll-down and split in the annotation log as distinct events or intervals.
   Mark uncertain times and obscured contact explicitly. Review definitions
   with a second annotator and resolve disagreements before scoring.
2. **Yonatan — pose coverage.** Run the same pose notebook version on each
   clip. Keep original timestamps and report single detections, multiple
   detections and missing/out-of-frame joints. Review failures on the private
   footage before attempting a one-person tracking comparison.
3. **Itay — fabric signal and scoring.** On separate annotated frames, check
   whether the forearm and each fabric strand are visible. Compare a body-only
   reference with the same reference plus fabric information on the same
   frames. Report unknown contact separately. For phase detection, match
   predicted segments to reference segments one-to-one at temporal IoU ≥ 0.5.
   Report matched, missed and extra segments, boundary errors in seconds and
   pose coverage, with counts for each clip.
4. **Compare before tuning.** Run the two frozen split variants on identical
   held-out clips. Use each full recording as a split unit. Group by performer
   if enough performers are available. Keep alternate crops or entries from
   one video in the same split. Tune thresholds and features on development
   recordings, then score the reserved test recordings.

## Log for each run

Record the Git commit, pose model/checkpoint, anonymous clip ID and split,
label revision, training settings, coverage, segment results and failure
descriptions. Keep the mapping from anonymous IDs to footage in the team's
restricted workspace. Public examples can use synthetic skeletons.
