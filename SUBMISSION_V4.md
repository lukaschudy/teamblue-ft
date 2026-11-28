# submission_v4 (perception net + skill library + replay/retry)

Entry point: `policy.v4:ClassicalPolicyV4R` (manifest.json, schema v3). Built for contestant pack PUBLISHED_FROM a4979fc
(always-on protective stop, contestants/SAFETY.md) and run rules V7 (60 s cumulative `/act` budget).

Weights: https://huggingface.co/nikgeo/teamblue-weights, mounted at `/weights`:

```
/weights/config.json            placeholder (keeps the snapshot non-empty)
/weights/perception/net.pt      Option C ResNet34 U-Net, sim-trained (99 MB)
/weights/parser_llm/            optional Qwen3-1.7B parser fallback (not uploaded yet; rules-only without it)
```

| Component | v4 |
|---|---|
| Instruction parsing | `policy/rcparse` rule grammar, validated against the engine goal rules; resolver grounds refs (size, rank, position, coreference) on perceived parts; legacy parser fills any unresolved slot; optional constrained LLM fallback from `/weights/parser_llm` |
| Perception | `policy/perception` net: fixture (x, y, yaw) and parts (id, state, xy, yaw) from the wrist survey frame plus both side views. Survey pose has the tool turned 180 deg (fingers +y) so the offset wrist camera sees more. Falls back to v3 colour segmentation if torch or the weights are missing |
| Planning | Perceived digital twin (vendored engine) + `policy/rcskills` skill library: tray, standing-in-tray, bolt into bore (also leaning/standing starts), nut flat or on edge into hex pocket, washer over hole, bolt through washer, washer onto standing bolt; held-part collision checks |
| Replay / retry | One goal at a time: plan it in the twin, execute it, return to the survey pose, re-perceive. A goal whose part is still on the table is re-planned from the new view (up to 3 tries) while steps and `/act` budget remain. If the twin cannot plan the first goal, the whole-episode v3 script runs instead |
| Safety | rcskills: J1/J3 ranges and safety box with 1 cm margin, flange speed 0.30 m/s (0.20 m/s near the table) with soft start, servo-lag guard; planning from the commanded joint target |
