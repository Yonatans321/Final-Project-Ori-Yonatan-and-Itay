# Body pose: ViTPose vs RTMW (first comparison)

Owner: Yonatan · Date: 2026-12-15 · Branch: `yonatan/body-pose`

## Question
On aerial hammock clips, which pretrained body-pose model is more usable: ViTPose (17 points) or RTMW (RTMPose whole-body, 133 points)? No training, no tuning.

## Setup (how to reproduce)
1. Open `aerial_pose_baseline.ipynb` (repo root) in Colab from this branch, runtime **T4 GPU**.
2. Step 3: `SOURCE = "drive"` and `DRIVE_PATH` to the clip (or `"upload"`). For clips over 60 s set `START_S` / `END_S` in the trim cell.
3. Run all. Section 8 runs RTMW and the comparison cells.

| Part | Model / version |
|---|---|
| Person detector | RT-DETR `PekingU/rtdetr_r50vd_coco_o365` rev `457857c`, threshold 0.30 |
| Pose A | ViTPose `usyd-community/vitpose-base-simple` rev `a93ac0c`, transformers 4.57.6 |
| Pose B | RTMW `rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122` (ONNX), rtmlib 0.0.16, onnxruntime-gpu 1.23.2 |

Both pose models get the **same highest-score RT-DETR box per frame**, so differences come only from the pose model.

Outputs per run (kept in the team Drive folder, not in the repo): `poses.json`, `poses_rtmw.json` (COCO-17 body + feet/face/hands under `extra_keypoints`), `comparison_vitpose_rtmw.json`, `agreement_vitpose_rtmw.json`, `compare_vitpose_rtmw.jpg`, `metadata.json`.

## Measures
- **Jumps**: frame-to-frame movement of a joint above 10% / 25% of the box diagonal. A frame is a "mean jump" when the average over the 17 joints is above the level. Uses positions only, so it is fair across models.
- **Low-score %**: each model's scores are on a different scale (RTMW is almost always above 0.3), so each model gets its own P10 line; per joint, share of frames below it.
- **Agreement**: distance between the two models' points / box diagonal; agree < 5%, disagree > 15%.

None of these is accuracy. Accuracy needs manually labeled frames (next step).

## Results

### Clip A: "כניסה יפה והמשך רצף לאיקס בגב", 10–25 s, 450 frames
| | ViTPose | RTMW |
|---|---|---|
| Mean jumps > 10% | 13 | 1 |
| Mean jumps > 25% | 0 | 0 |
| R_Elbow / L_Ankle / R_Wrist jumps > 10% | 53 / 54 / 51 | 0 / 0 / 3 |

Frame 117: ViTPose drew both legs on the standing leg; RTMW separated the raised leg.

### Clip B: WhatsApp video (19:47), trimmed to 19 s, 570 frames, 480×848
Red striped outfit similar to the red fabric; 108 frames had more than one person box (fabric detected as a person).

| | ViTPose | RTMW |
|---|---|---|
| Frames with a box | 564 / 570 | 564 / 570 |
| Mean jumps > 10% | 68 | 28 |
| Mean jumps > 25% | 3 | 0 |
| Wrist jumps > 25% (L / R) | 62 / 60 | 14 / 25 |
| Knee jumps > 25% (L / R) | 41 / 38 | 34 / 36 |
| Ankle jumps > 25% (L / R) | 76 / 63 | 48 / 44 |
| Weakest joints (low-score %) | L_Ankle, L_Knee, R_Knee | R_Hip, R_Elbow, R_Wrist |

Agreement: median distance 1–4% of the box for all joints. Disagreement is concentrated in frames 75–110 and 215–325 (plus ~411). In most of those frames even the face and shoulders disagree (>30%), which suggests one model flipped the whole body (likely inverted poses). Hips agree most (1.8–5.9% disagreement) although both models score them low.

Frame 116 (one-hand grip, inverted): both found the gripping right hand. Neither found the free hand: ViTPose missed the arm, RTMW put the left wrist on the gripping right hand.

## What worked / what failed
- RTMW is clearly more stable, especially on arms and wrists, and gives hand and foot points that land on the grip (useful for grip detection later).
- Legs wrapped in fabric are hard for both models.
- Both fail on a hidden free hand and on hips in inversions; some frames look like whole-body flips.
- A fixed 0.3 score threshold is not a fair comparison between the models.

## Next
1. Manually label the 20 most-disagreeing frames from the agreement cell **plus a similar number of calm frames** (e.g. 10–60, 350–550), then measure per-joint error for both models.
2. Try running pose on the image rotated 180° for inverted frames (separate experiment).
3. Share with Itay: the striped-outfit clip is a good fabric test case; RTMW hand points can show where to look for grips.
