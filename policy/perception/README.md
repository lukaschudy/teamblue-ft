# policy.perception

Learned sim perception (Option C net) behind the `World` interface rcskills consumes. Works from the obs
envelope only: wrist/left/right JPEGs plus `proprio.joint_pos`. The wrist camera comes from FK of the measured
joints (exact); the side cameras start from nominal `cell.json` and are refined jointly with the fixture.

```python
from policy.perception import NetPerception
P = NetPerception()                      # loads $RC_WEIGHTS_DIR/perception/net.pt (default /weights); cuda if available
W = P.observe(obs)                       # one frame; fixture is median-fused over all frames since reset()
W.fixture(); W.seats(); W.part_pose("bolt_m24x70")   # -> FixturePose, seats_for(...), (pos (3,), R (3,3))
W.parts                                  # [{part_id, pos, R, yaw, state, seat, score}]
W = P.observe_many([obs_a, obs_b, obs_c])  # several wrist poses (+ side views): fused poses,
W.parts[i]["conf"], W.parts[i]["occluded"], W.fixture_info, W.occluded()  # per-object confidence / occlusion
P.read_goal(obs)                         # goal wrist image (arm at HOME) -> {"seats": [...], "moved": [...]}
P.refine(obs, seat_id)                   # close wrist view -> {"xy", "yaw"} of that seat
P.reset()                                # new episode
```

Part ids: `bolt_m16x50 bolt_m24x70 bolt_m30x100`, nuts `nut_m12..nut_m36`, washers `washer_m12..washer_m33`
(`kpdefs.PART_IDS`); states: bolts `lying leaning standing head_up`, nuts/washers `flat on_edge` (`infer.py`). Map task part names with
`NetPerception(aliases={"large_bolt": "bolt_m30x100", ...})`.

Weights: `perception/net.pt` (99 MB) in the HF weights repo. Never commit it here.
Accuracy and runtime: see `ACCURACY.md`.
