# Three identity switches | MOT17-11-FRCNN

**Run:** fe89317, camera compensation enabled, public FRCNN boxes. TrackEval CLEAR counted 49 identity switches. These three were selected to illustrate different failure modes. No tracker settings were changed.

**How to read the images.** A person number is a fixed ID from the MOT17 annotations. A track ID is our estimate. Before and after show the last and next successful evaluator matches for that person. Only the third pair is consecutive. The highlighted rectangles are tracker outputs. The comparison panels magnify the same regions from the 960 × 540 preview. The source label coordinates are divided by two for display. Timestamps use (frame − 1) / 30.

## 1. Person 25 | ID 31 → 36

![Frame 362 and frame 400](case-1.jpg)

[Full frame 362](case-1-before.jpg) · [Full frame 400](case-1-after.jpg)

The person in the patterned dark top is walking away near the person in red. ID 31 was last updated on frame 362. No detection updated that track on frames 363–399. That is 37 missed frames. At 30 FPS the one-second limit is 30 misses. Frame 393 was miss 31, so the tracker removed ID 31. By frame 400 there was no ID 31 to reconnect. A new track started as ID 36.

**Code path.** [mot.py](../../mot.py) filters FRCNN scores below 0.50. During the gap, only frames 366 and 399 had a supplied box overlapping the ground-truth box by at least 0.50 IoU. Both scores (0.138 and 0.499) were below the filter. This is a diagnostic check against labels, not a runtime rule. [tracker.py](../../tracker.py#L49-L71) sets the limit at lines 49–51, removes expired tracks at 67 and issues IDs at 68–71.

**Possible improvement.** Test longer retention on tuning clips while checking for mistaken reattachments. Retaining a prediction longer cannot guarantee a correct match.

## 2. Person 31 | ID 32 → 39

![Frame 426 and frame 449](case-2.jpg)

[Full frame 426](case-2-before.jpg) · [Full frame 449](case-2-after.jpg)

The pedestrian in dark clothing is partly hidden by other shoppers. The last correct evaluator match was frame 426. ID 32 still received an update at frame 448, but its predicted position for 449 was too far left. The white rectangle shows that prediction. The orange rectangle is the new track. Their intersection over union (IoU) was 0.167. The minimum accepted overlap was 0.30. No other eligible track claimed the box, so it became ID 39.

**Code path.** [tracker.py](../../tracker.py#L29-L39) predicts each edge. [Lines 15–19](../../tracker.py#L15-L19) reject insufficient overlap. Lines 64–71 update accepted pairs and create tracks for the rest. A recent update does not prove the track was still following the correct person.

**Possible improvement.** Inspect the recent motion and box dimensions when overlap is weak. Test a fallback only for unambiguous candidates. Globally lowering the threshold can increase incorrect matches in crowds.

## 3. Person 70 | ID 64 → 73

![Frame 887 and frame 888](case-3.jpg)

[Full frame 887](case-3-before.jpg) · [Full frame 888](case-3-after.jpg)

The small pedestrian behind the railing has two plausible tracks. At frame 887, ID 64 won with 0.911 overlap against 0.779 for ID 73. One frame later, ID 64 still had a good overlap of 0.772, but ID 73 scored 0.857. ID 73 had missed eight updates. It was already an existing track. Neither track had another eligible detection at frame 888.

**Code path.** [tracker.py](../../tracker.py#L15-L19) minimizes 1 − IoU for eligible pairs. [Lines 60–66](../../tracker.py#L60-L66) put active and missing tracks into the same assignment. Miss count affects expiration, but does not affect the match cost. Here the old prediction wins on geometry alone.

**Possible improvement.** Test a modest cost for stale predictions when multiple tracks compete. Strong evidence should still let a missing track return. Prioritizing all active tracks unconditionally can prevent genuine recoveries.

## Verification and limitations

Run mot.py with MOT17-11-FRCNN once without and once with --motion, then run evaluate.py MOT17-11-FRCNN. Use --data to point each command to the folder containing MOT17Labels.zip and the raw preview. The replay matched the saved motion predictions numerically. Switches were taken from CLEAR's actual is_idsw events and mapped back to the original annotation and track IDs using their boxes. TrackEval's 0.50 evaluator overlap and the tracker's 0.30 association threshold serve different purposes. All three examples concern the benchmark pipeline. The uploaded-video YOLO detector is a separate input path.

Source: [MOTChallenge MOT17](https://motchallenge.net/data/MOT17/), sequence MOT17-11-FRCNN. These stills are for the requested assessment and error analysis.
