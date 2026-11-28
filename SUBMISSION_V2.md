# submission_v2 (classical, wrist-camera survey)

Entry point: `policy.classical:ClassicalPolicyV2` (manifest.json, schema v3).

| Component | v2 choice |
|---|---|
| Instruction → goals | Regex grammar over the engine's goal vocabulary (`policy/parse.py`) |
| Scene survey | Arm moves to a survey pose (gripperframe at 0.66, -0.20, 0.55 m, tool down) and holds; the wrist camera pose comes exactly from FK of the measured joints |
| Fixture pose | Cyan top face back-projected onto z = 0.115 m, `minAreaRect` → yaw (nearest to nominal) and centre, fixed fixture-frame offset (`policy/wristvision.py`) |
| Part detection | Light-grey segmentation back-projected onto the table plane; blobs classified by elongation/size |
| Motion | DLS IK on the simulator's own UR12e + 2F-140 MuJoCo model (`policy/rcmodel`), joint-space interpolation ≤ 0.045 rad/step |
| Skills | Top-down pick with preshaped gripper; place in tray; drop nut over the M30 hex pocket |
| Not in v2 | Bolt into hole, washer stacks, leaning/on-edge starts, goal-image check, closed-loop re-detection |

Practice (in-process engine, public seeds 0–3): bolt_to_tray 4/4 success, mean 101.6;
bolt_and_nut_to_fixture 0/4, mean 2.9 (no bolt-into-hole skill yet).

Weights: the policy loads no model, but `/weights` must be non-empty (upload a `config.json`).
