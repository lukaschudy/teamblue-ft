"""Entry points: parse(text) -> spec; resolve(spec, dets, scene) -> engine Goals; parse_legacy(text) -> old parse.py format."""
import copy, os, re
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

_llm_specs = {}

def parse_llm(text):
    """The constrained LLM's spec for `text` if the LLM is loaded and the spec passes the engine's goal rules, else None.
    Cached per text: the policy resolves goals again every round."""
    if text not in _llm_specs:
        out = None
        if (llm := _get_llm()) is not None and (out := llm.parse(text)):
            out = canonical(out)
            out = None if validate.errors(out) else {**out, "source": "llm"}
        _llm_specs[text] = out
    return copy.deepcopy(_llm_specs[text])

def parse(text, use_llm=True):
    """Rules first; if their spec breaks the engine's goal rules, try the constrained LLM; keep whichever is valid."""
    spec = rules.parse(text); spec["source"] = "rules"
    errs = validate.errors(spec)
    if errs and use_llm and (out := parse_llm(text)) is not None:
        return out
    spec["errors"] = errs
    return spec

_NOUN = r"(?:bolt|nut|washer)"
_MOD = r"(?:smallest|smaller|littlest|little|small|tiniest|tiny|shortest|shorter|thinnest|thinner|narrowest|narrower|lesser|"\
       r"largest|larger|biggest|bigger|big|large|longest|longer|widest|wider|thickest|thicker|middle|medium|mid-sized|"\
       r"middle-sized|medium-sized|second[- ]\w+|m\d\d|\d+ ?mm(?: long)?)"
# a part noun right after one of these words (and its article/modifiers) is a reference, not a part that gets a goal
_REF = r"(?:through|on|onto|over|into|in|under|beneath|for|fits?|fitting|match(?:es)?|matching|of|to|than|near|nearer|"\
       r"nearest|closer|closest|farther|farthest|further|furthest|next|beside|by|from|with|holds?|holding|that|this|same|said)"

def named_parts(text):
    """Lower bound on how many parts the instruction gives a goal, counted independently of the rule grammar (for the
    parser safety net). 0 when it cannot tell ("all", "each", "every", "everything"). Counts part nouns that are not
    references ("through the washer", "the hole that matches the bolt", "nearer the nut", "that bolt"), "both/two X" as
    2, "three X" as 3, a modifier list "the smallest, the middle and the largest bolt" as one per modifier, and
    "the other one" / "the larger one" as 1. Parts the instruction says to leave alone are dropped first."""
    t = " " + text.lower().replace("’", "'") + " "
    if re.search(r"\b(?:all|each|every|everything|any)\b", t): return 0
    t = re.sub(r"\b(?:leave|ignore|don't|do not|without|not|except|but not)\b[^.;]*", " ", t)
    n, counted = 0, False
    np_re = (rf"(?P<of>\b{_MOD}\s+(?:one\s+)?of\s+(?:the\s+)?(?:two|three|2|3)\s+(?:\w+\s+)?{_NOUN}s\b)"
             rf"|(?:\b(?P<num>both|two|three)\s+(?:of\s+the\s+)?(?:{_MOD}\s+)*{_NOUN}s\b"
             rf"|(?P<list>(?:(?:the\s+)?{_MOD}\s*(?:,\s*|\s+and\s+|,\s*and\s+))+(?:the\s+)?{_MOD}\s+{_NOUN}s?\b)"
             rf"|(?:\b(?:the|a|an)\s+)?(?:(?:{_MOD}|standing|upright|lying|leaning|hex|other)\s+)*(?:{_NOUN}(?!'s)\b|(?<=other )one\b|(?<=[a-z]er )one\b|(?<=[a-z]est )one\b))")
    for m in re.finditer(np_re, t):
        before = t[:m.start()].split()
        while before and before[-1] in ("the", "a", "an"): before.pop()
        if before and re.fullmatch(_REF, before[-1]): continue
        if m.group("of"): n += 1
        elif m.group("num"): n += {"both": 2, "two": 2, "three": 3}[m.group("num")]; counted = True
        elif counted and m.group(0).endswith("one"): continue   # "both bolts, the smaller one before the larger one"
        elif m.group("list"): n += len(re.findall(rf"(?<![\w-]){_MOD}(?![\w-])", m.group("list")))
        else: n += 1
    return n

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
    Returns (goals: [Goal], info: {decoys, unresolved, ordered, status, spec_index}); goals are in execution order and
    spec_index[i] is the spec goal that goals[i] came from (a quant="all" goal expands into several engine goals)."""
    g = resolver.ground(spec, dets, scene)
    status = "unchecked"
    if seat_scores:
        g, status = resolver.fuse(g, seat_scores, dets)
    goals = [Goal(x["part"] or "", x.get("seat") or "", x.get("on") or "", x.get("pose", "")) for x in g["goals"]]
    return goals, {"decoys": g["decoys"], "unresolved": g["unresolved"], "ordered": g["ordered"], "status": status,
                   "spec_index": [x["spec_index"] for x in g["goals"]]}

def resolve_goals(spec, dets, scene, legacy=(), seat_scores=None):
    """Engine goal dicts for the skill library: resolve(), then fill only the slots the resolver left empty from
    `legacy` (another planner's goal dicts {part, seat?, on?, pose?} over the same detection ids). A legacy goal is
    used only for a slot of the same kind (part kind from dets, seat type), never re-uses a part already assigned,
    and is matched by content rather than by list index. Goals still missing a part or a destination are dropped."""
    goals, info = resolve(spec, dets, scene, seat_scores)
    kind = {d["id"]: d["kind"] for d in dets}
    want_kind = lambda si: spec["goals"][si]["part"]["kind"]
    used = {x for g in goals for x in (g.part, g.on) if x}
    out = []
    for g, si in zip(goals, info["spec_index"]):
        sg = spec["goals"][si]; d = {k: v for k, v in dict(part=g.part, seat=g.seat, on=g.on, pose=g.pose).items() if v}
        if "part" not in d or ("seat" in sg and "seat" not in d) or ("on" in sg and "on" not in d):
            for lg in legacy:
                lp = lg.get("part")
                if "part" not in d:
                    if not lp or lp in used or want_kind(si) not in (kind.get(lp), "part"): continue
                    if ("seat" in sg) != bool(lg.get("seat")) or ("on" in sg) != bool(lg.get("on")): continue
                    d["part"] = lp; used.add(lp)
                elif lp != d["part"]:
                    continue
                for k in ("seat", "on"):
                    if k in sg and k not in d and lg.get(k) and not (k == "seat" and sg["seat"]["kind"] == "tray" and lg[k] != "tray"):
                        d[k] = lg[k]
                break
        if "part" in d and ("seat" in d or "on" in d):
            out.append(d)
    return out, info

def parse_legacy(text):
    """The bundled parse.py output format, for code written against it (classical.py submission_v2)."""
    spec = parse(text); goals = []
    for g in spec["goals"]:
        p = dict(g["part"])
        if p["kind"] == "part":  # kind not stated: the only goal kind with that size, else bolt
            p["kind"] = next((k for k in ("bolt", "nut", "washer") if p.get("size") in GOAL_SIZES[k]), "bolt")
        part = {"kind": p["kind"]}
        if p.get("rank"): part["size"] = {"smallest": "smaller", "largest": "larger", "middle": "middle",
                                          "second_smallest": "middle", "second_largest": "middle"}[p["rank"]]
        elif p.get("size") in GOAL_SIZES[p["kind"]]:
            part["size"] = "smaller" if p["size"] == GOAL_SIZES[p["kind"]][0] else "larger"
        if p.get("pos") in ("near_tray", "far_tray", "near_robot", "far_robot", "near_fixture", "far_fixture"):
            rel, a = p["pos"].split("_"); part["near"] = f"{'nearer' if rel == 'near' else 'farther'} the {a}"
        out = {"part": part}
        if g.get("seat"):
            out["seat"] = g["seat"]["kind"] if g["seat"]["kind"] != "seat" else ("hex_pocket" if p["kind"] == "nut" else "hole")
            if g["seat"]["kind"] != "tray": out["match"] = "size"
        if g.get("on"):
            if g["on"]["kind"] == "washer": out["through"] = "washer"
            else: out["on"] = "bolt"
        if g.get("pose"): out["pose"] = g["pose"]
        goals.append(out)
    return {"goals": goals, "ordered": spec["ordered"]}
