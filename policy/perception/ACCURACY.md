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
