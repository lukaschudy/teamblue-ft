"""Entry points: parse(text) -> spec; resolve(spec, dets, scene) -> engine Goals; parse_legacy(text) -> old parse.py format."""
import os
from dataclasses import dataclass
from . import rules, validate, resolver
from .schema import canonical, GOAL_SIZES

LLM_DIR = os.path.join(os.environ.get("RC_WEIGHTS_DIR", "/weights"), "parser_llm")
_llm = None

def _get_llm():
    """Lazy-load the fallback LLM if /weights/parser_llm exists (recommended: Qwen3-1.7B, Apache-2.0)."""
    global _llm
    if _llm is None:
        _llm = False
        if os.path.isfile(os.path.join(LLM_DIR, "config.json")) and not os.environ.get("RC_PARSE_NO_LLM"):
            try:
                from .llm import LLMParser
                _llm = LLMParser(LLM_DIR)
            except Exception as e:  # never let the fallback break the policy
                print(f"[rcparse] LLM fallback unavailable: {e}", flush=True)
    return _llm or None

def parse(text, use_llm=True):
    """Rules first; if their spec breaks the engine's goal rules, try the constrained LLM; keep whichever is valid."""
    spec = rules.parse(text); spec["source"] = "rules"
    errs = validate.errors(spec)
    if errs and use_llm and (llm := _get_llm()) is not None:
        out = llm.parse(text)
        if out:
            out = canonical(out)
            if not validate.errors(out):
                out["source"] = "llm"; return out
    spec["errors"] = errs
    return spec

@dataclass(frozen=True)
class Goal:
    """Engine Goal (tabletop.Goal): part/seat/on are engine names, e.g. part 'bolt_m30x100', seat 'bore_m30'."""
    part: str
    seat: str = ""
    on: str = ""
    pose: str = ""

def resolve(spec, dets, scene, seat_scores=None):
    """dets: [{id, kind, size: 'M24', xy: (x, y) world, state?}]; scene: {tray_xy, fixture_xy, seats: {seat_id: (x, y)}}.
    seat_scores: optional goal-image coverage-lost scores per fixture seat (goalseat.py) to confirm/fill/override.
    Returns (goals: [Goal], info: {decoys, unresolved, ordered, status})."""
    g = resolver.ground(spec, dets, scene)
    status = "unchecked"
    if seat_scores:
        g, status = resolver.fuse(g, seat_scores, dets)
    goals = [Goal(x["part"] or "", x.get("seat") or "", x.get("on") or "", x.get("pose", "")) for x in g["goals"]]
    return goals, {"decoys": g["decoys"], "unresolved": g["unresolved"], "ordered": g["ordered"], "status": status}

def parse_legacy(text):
    """The bundled parse.py output format, for code written against it (classical.py submission_v2)."""
    spec = parse(text); goals = []
    for g in spec["goals"]:
        p = g["part"]; part = {"kind": p["kind"]}
        if p.get("rank"): part["size"] = {"smallest": "smaller", "largest": "larger", "middle": "middle"}[p["rank"]]
        elif p.get("size") in GOAL_SIZES[p["kind"]]:
            part["size"] = "smaller" if p["size"] == GOAL_SIZES[p["kind"]][0] else "larger"
        if p.get("pos") in ("near_tray", "far_tray", "near_robot", "far_robot", "near_fixture", "far_fixture"):
            rel, a = p["pos"].split("_"); part["near"] = f"{'nearer' if rel == 'near' else 'farther'} the {a}"
        out = {"part": part}
        if g.get("seat"):
            out["seat"] = g["seat"]["kind"]
            if g["seat"]["kind"] != "tray": out["match"] = "size"
        if g.get("on"):
            if g["on"]["kind"] == "washer": out["through"] = "washer"
            else: out["on"] = "bolt"
        if g.get("pose"): out["pose"] = g["pose"]
        goals.append(out)
    return {"goals": goals, "ordered": spec["ordered"]}
