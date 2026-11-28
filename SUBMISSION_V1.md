# submission_v1 (classical, no learned model)

Entry point: `policy.classical:ClassicalPolicy` (manifest.json, schema v3).

| Component | v1 choice |
|---|---|
| Instruction → goals | Regex grammar over the engine's goal vocabulary (`policy/parse.py`) |
| Fixture pose | Cyan segmentation in the right tripod camera (nominal `cell.json` pose), median back-projection + calibrated bias; nominal yaw |
| Part detection | Light-grey segmentation in the right camera, back-projected to the table plane; blobs classified by elongation/size |
| Motion | DLS IK on the simulator's own UR12e + 2F-140 MuJoCo model (`policy/rcmodel`, vendored from the contestant pack), joint-space interpolation ≤ 0.045 rad/step |
| Skills | Top-down pick with preshaped gripper; place in tray; drop nut over the M30 hex pocket |
| Not in v1 | Bolt into hole, washer stacks, leaning/on-edge starts, goal-image check, wrist-camera refinement |

The whole trajectory is planned at step 0 and streamed as 16-action chunks.

Weights: the policy loads no model, but the judged runner requires a non-empty `/weights` snapshot.
Upload any small file (e.g. `config.json`) to a public, ungated Hugging Face model repo and submit that.
