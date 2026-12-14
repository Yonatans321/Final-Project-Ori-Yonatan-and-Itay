# Exploratory transfer check

Two separate recordings were kept out of training and viewed before predictions
were inspected. These show different exercise entries. They are challenge
examples, rather than repeats of the original exercise. The visual labels below
were assigned for this check and still need a second domain reviewer.

The two saved classifiers were applied without threshold or weight changes.
For a quick CPU check, sampled excerpts were resized to 480 pixels wide at
5 fps, with approximate source timestamps. Person detection used
`PekingU/rtdetr_r50vd_coco_o365` at
`457857cec8ac28ddede40ecee9eed2beca321af8` with threshold 0.30.
Pose used `usyd-community/vitpose-base-simple` at
`a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45`.
The source replay ran on the regular notebook output. Sampling and resizing
in this check may affect pose coverage and prevent a direct boundary comparison.

| Visual reference in selected excerpt | Reviewed samples | Base split / other / unknown | With knee split / other / unknown |
| --- | ---: | ---: | ---: |
| Open legs while inverted, different entry | 13 | 6 / 0 / 7 | 6 / 0 / 7 |
| Folded or partial shape, not the target split | 17 | 6 / 2 / 9 | 6 / 2 / 9 |

Across the full sampled excerpts, both classifiers scored 22/35 frames in the
first and 29/50 in the second. The knee feature did not improve either selected
reference window. Outside those windows one frame changed from split to other.
The results describe individual samples and coverage, not segment accuracy.

## Next comparison

Run full-rate exports on a second performance of the original exercise for
segment timing. Use a second reviewer for the manual labels. On development
clips, log pose failures and build a comparison with single-person tracking
and more labeled folded/partial examples before attempting another knee-feature
change. Keep the new repeated performance reserved for evaluation.
