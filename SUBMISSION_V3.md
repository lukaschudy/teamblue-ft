# submission_v3 (v2 + safety compliance for the updated sim)

Entry point: `policy.classical:ClassicalPolicyV2` (unchanged class name; manifest.json, schema v3).
Built for contestant pack PUBLISHED_FROM a4979fc, which adds an always-on protective stop
(contestants/SAFETY.md: joint-origin safety box, J1/J3 ranges, 0.6 m/s flange speed).

Changes from v2:
- Trajectory generator caps the flange (tool0) speed at 0.40 m/s (path length of tool0 along each joint-space segment).
- Every IK waypoint is checked against the safety box (2 cm margin) and J1/J3 ranges (2° margin); unsafe plans are skipped.
- Starter sample observations updated from the new pack.

Components otherwise as in SUBMISSION_V2.md (wrist-camera survey perception, regex parser, MuJoCo IK, pick/tray/hex-pocket skills).

Practice on the updated engine (in-process, seeds 0-7), 0 protective stops:
- bolt_to_tray: 7/8 success; seeds 0-3 mean 101.1
- bolt_and_nut_to_fixture: 0/8 success, nut seated on 4/8 (7.5 each); seeds 0-3 mean 2.9 (no bolt-into-hole skill yet)
v2 on the same engine protective-stopped once (fixture seed 3, flange 0.604 m/s).
