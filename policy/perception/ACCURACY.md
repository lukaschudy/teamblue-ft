# policy.perception accuracy (sim, eval set v2 + wrist-survey frames)

Scored with `vision/score.py` against exact sim poses. Inputs: JPEGs + joint_pos only (wrist camera from FK,
side cameras nominal). Fixture ok = ≤5 mm and ≤1°; part ok = right id, ≤10 mm xy, ≤10° yaw.
3 mm/3° = right id, ≤3 mm 3D and ≤3° (symmetry-aware); that's the rcskills tolerance.

## Wrist-survey pose (palm TCP 0.66, -0.20, 0.55, tool down), 260 frames, wrist + side views

| split | n | wristvision.py fixture ok | net fixture ok (median) | wristvision.py parts det / id | net parts ok | net det / id / state | net 3 mm/3° | net 6 mm/6° |
|---|---|---|---|---|---|---|---|---|
| pub_fix | 60 | 52% | 100% (1.43 mm, 0.09°) | 93% / – | 92% | 99 / 97 / 99% | 57% | 87% |
| pub_tray | 60 | 52% | 100% (1.44 mm) | 87% / – | 85% | 98 / 91 / 100% | 47% | 75% |
| wide_fix | 40 | 42% | 100% (1.47 mm) | 89% / – | 92% | 100 / 95 / 98% | 59% | 89% |
| wide_tray | 40 | 42% | 100% (1.47 mm) | 84% / – | 79% | 100 / 91 / 98% | 51% | 72% |
| seated_fix | 30 | 43% | 100% (1.18 mm) | 35% / – | 56% | 75 / 90 / 87% | 30% | 48% |
| seated_tray | 30 | 43% | 100% (1.34 mm) | 26% / – | 45% | 82 / 69 / 88% | 32% | 40% |

wristvision.py gives no part identity or state. The net's part xy error at the survey pose is about 1.3–2.5 mm
median; at the home pose with side views it is 0.4–0.6 mm (below).

## Home pose, all three views (envelope run of this module)

| split | fixture ok | parts ok | det / id / state | 3 mm/3° | goal (seats+moved) |
|---|---|---|---|---|---|
| pub_fix | 100% | 98% | 100 / 98 / 100% | 93% | 100% |
| pub_tray | 100% | 85% | 99 / 94 / 99% | 75% | 100% |
| wide_fix | 100% | 96% | 100 / 96 / 98% | 90% | 100% |
| wide_tray | 100% | 86% | 98 / 95 / 95% | 69% | 100% |
| seated_fix | 100% | 86% | 97 / 92 / 97% | 73% | – |
| seated_tray | 100% | 77% | 93 / 93 / 95% | 58% | – |
| occl_fix | 80% | 90% | 98 / 95 / 100% | 74% | – |
| occl_tray | 73% | 78% | 100 / 95 / 100% | 56% | – |
| close survey refine (≤1.5 mm/1°) | 100%, median 0.15 mm | | | | |

Goal reading on the updated pack (goal images at HOME, a4979fc): 100% of 100 pub/wide episodes.

## Runtime
- L40S GPU (Option C measurement): about 350–365 ms for a full 3-view estimate; the net is 15–40 ms, the rest is CPU solving.
- CPU only (8-core VM, torch CPU): about 1.3–3 s per 3-view estimate, about 2 s wrist only.

## Multi-view wrist survey (`observe_many`), 1 vs 2 vs 3 poses
100 sim episodes on the updated pack (pub 40, wide 30, seated 30; each rendered from 9 candidate poses, all
inside the safety box and J1/J3 ranges). Every frame uses wrist + side views; frames are fused by
`fuse_frames`. A part counts if it is ≥30 px in any of the 9 frames. "Seated" (parts already in bores, pockets
and the tray) is the occlusion-heavy split.

| poses (`SURVEY_POSES`) | fixture ok | parts ok | det / id / state | seated parts ok | 3 mm/3° | GT parts missed |
|---|---|---|---|---|---|---|
| 1: v2/v3 survey (fingers −y) | 100% | 79% | 92 / 94 / 96% | 48% | 45% | 21 / 303 |
| 1: same TCP, fingers +y (best single) | 100% | 88% | 97 / 96 / 99% | 74% | 69% | 3 / 303 |
| 2: both of the above | 100% | 91% | 98 / 96 / 99% | 77% | 68% | 1 / 303 |
| 3: + TCP (0.80, −0.20, 0.50), fingers −y | 100% | 92% | 98 / 98 / 99% | 80% | 66% | 0 / 303 |

- Turning the tool 180° at the same survey position puts the offset wrist camera on the other side of the
  flange. It sees the seated parts and the far side of the table much better.
- Fusion is a per-object median, so adding views mostly fixes detection and identity. Precision stays at
  the best single view's level (about 1–1.4 mm median 3D).
- `needs_view` (in view but missed in most frames, or fused conf < 0.7) flags 79% of wrong parts and 14% of
  right ones with 2 poses (89% / 16% with 3). `World.occluded()` lists those ids, so the policy can ask for
  another pose.
- CPU runtime is about 1.3–2 s per frame (L40S about 0.35 s), so 2 poses cost about 0.7 s on the judged GPU.

## Held part in the gripper: `held_offset` (v7)

`held_offset(obs, part_kind, joint_pos=None)` (also `NetPerception.held_offset`) returns the held part's pose in the
palm frame (`gripperframe`, the rcskills `r.inhand` convention): `xy_tool`, `z_tool`, `Tp` (4x4), bolt
`axis_tilt_deg` (shank vs world vertical, via FK) / `axis_tilt_tool_deg` (shank vs palm approach) / `tilted`
(`axis_tilt_deg > 10`), nut `yaw_deg` (mod 60), `pos_world`, `conf`, `ms`. Wrist image only (the camera is rigid to
the palm, so no calibration is needed; side views add nothing here). ResNet18 regressor on a 240x320 crop of the
wrist image; weights `perception/held.pt` (51 MB).

Data: physics grasps from rcskills @ 17c4905 episodes (11 tasks incl. the hs_* packs, 2 mm / 2 deg perception noise
on the grasp), GT = part pose in the palm frame from the sim. Train 21,939 frames, held-out 2,196 frames from
different seeds. "hover" = palm 2-9 cm above the target seat, before the final descent. Scored through this module
(JPEG in, dict out) on an L40S.

| subset | n | xy med / p90 mm | <=0.5 mm | <=1 mm | conf>=0.5: kept, <=0.5 mm | bolt tilt err med/p90 | tilt>10 flag: correct, missed/tilted, false | nut yaw med, <=1 deg |
|---|---|---|---|---|---|---|---|---|
| bolt_m16x50 hover | 337 | 0.08 / 0.28 | 97% | 98% | 100%, 97% | 0.08 / 0.33 deg | 99.4%, 0/0, 2 | - |
| bolt_m24x70 hover | 210 | 0.15 / 0.46 | 90% | 99% | 100%, 90% | 0.11 / 0.44 deg | 100%, 0/0, 0 | - |
| bolt_m30x100 hover | 231 | 0.18 / 0.89 | 81% | 90% | 99%, 81% | 0.15 / 1.02 deg | 99.6%, 0/19, 1 | - |
| nut_m24 hover | 82 | 0.53 / 1.95 | 49% | 74% | 0%, - | - | - | 0.08 deg, 100% |
| nut_m30 hover | 67 | 0.48 / 1.94 | 52% | 70% | 0%, - | - | - | 0.03 deg, 100% |
| nut_m36 hover | 160 | 0.56 / 1.58 | 45% | 78% | 0%, - | - | - | 0.00 deg, 100% |
| washer_m33 hover | 58 | 0.10 / 0.27 | 95% | 97% | 100%, 95% | - | - | - |
| all hover | 1145 | 0.16 / 0.97 | 79% | 90% | 73%, 91% | 0.10 / 0.52 deg | 99.6%, 0/19, 3 | 0.01 deg, 100% |
| all frames | 2196 | 0.16 / 0.85 | 81% | 92% | 81%, 88% | 0.11 / 0.79 deg | 99.7%, 0/296, 4 | 0.02 deg, 98% |

The rcskills modelled in-hand pose (from the pre-grasp perception) is off by 1.35 / 3.35 mm (median / p90) on the
same hover frames. Runtime: 3.2 ms median per call on an L40S (decode + net + FK); one look. Nut xy is the weak
case (about 0.5 mm median): conf is low for nuts at hover, so keep the modelled pose or take a second look there.
