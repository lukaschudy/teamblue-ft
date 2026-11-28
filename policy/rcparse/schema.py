"""Structured goal spec for Reality Check instructions (1:1 with the engine's tabletop Goal).

Spec    = {"goals": [Goal, ...], "ordered": bool}       goals listed in the order to execute them
Goal    = {"part": PartRef, "seat"?: SeatRef, "on"?: PartRef, "pose"?: "standing"}
          engine forms: {part, seat} | {part, seat: tray, pose: standing} | {part: bolt, seat: hole, on: washer}
                        | {part: washer, on: bolt}
PartRef = {"kind", "size"?, "rank"?, "pos"?, "state"?, "quant"?}  referring expression for one part on the table
          kind "part" = kind not stated; quant "all" = every goal-size part matching the ref (one goal each)
SeatRef = {"kind", "for"?, "size"?, "rank"?, "pos"?}    referring expression for one fixture seat
          kind hole/hex_pocket with no qualifier = the part's own (matching) seat; "for" = the seat matching
          another part ("the hole that matches the smaller bolt"); size = nominal M-size of the seat.
Optional keys are omitted (never null); keys appear in the order above. Coreference ("it", "that bolt")
is resolved in the parse by repeating the antecedent's description, so equal PartRefs = the same part.
"""
from __future__ import annotations
import copy, json

KINDS = ["bolt", "nut", "washer"]
SIZES = ["M12", "M16", "M20", "M24", "M30", "M33", "M36"]
RANKS = ["smallest", "largest", "middle", "second_smallest", "second_largest"]
PART_POS = ["near_tray", "far_tray", "near_robot", "far_robot", "near_fixture", "far_fixture", "left", "right", "middle",
            "near_bolt", "far_bolt", "near_nut", "far_nut", "near_washer", "far_washer"]
STATES = ["standing", "lying", "leaning", "on_edge"]
PART_KINDS = KINDS + ["part"]           # "part" = kind not stated ("the M24 one", "all the parts")
QUANTS = ["all"]
SEAT_KINDS = ["tray", "hole", "hex_pocket", "seat"]  # "seat" = the part's own fixture seat, kind unknown ("its place in the fixture")
SEAT_POS = ["middle", "near_robot", "far_robot", "left", "right"]
POSES = ["standing"]
PART_KEYS = ["kind", "size", "rank", "pos", "state", "quant"]
SEAT_KEYS = ["kind", "for", "size", "rank", "pos"]
GOAL_KEYS = ["part", "seat", "on", "pose"]

# Kit facts (engine assets): what each kit size is, seat sizes, and the mm aliases phrasings may use.
KIT = {  # kind -> sizes in the kit (goal-capable first)
    "bolt": ["M16", "M24", "M30"], "nut": ["M24", "M30", "M36", "M12", "M16", "M20"],
    "washer": ["M33", "M12", "M16", "M20"]}
GOAL_SIZES = {"bolt": ["M16", "M24", "M30"], "nut": ["M24", "M30", "M36"], "washer": ["M33"]}
HOLE_SIZES = ["M16", "M24", "M30"]           # bore_m16 (20 mm), bore_m24 (28 mm), bore_m30 (35 mm)
POCKET_SIZES = ["M24", "M30", "M36"]         # hex_m24 (41 mm AF), hex_m30 (51), hex_m36 (60)
BOLT_LENGTH_MM = {50: "M16", 70: "M24", 100: "M30"}
HOLE_MM = {20: "M16", 28: "M24", 35: "M30"}
POCKET_MM = {41: "M24", 51: "M30", 60: "M36"}

def _ref_schema(keys, enums, nested=None):
    props = {k: {"enum": v} for k, v in enums.items()}
    if nested:
        props.update(nested)
    return {"type": "object", "properties": props, "required": ["kind"], "additionalProperties": False}

PART_SCHEMA = _ref_schema(PART_KEYS, {"kind": PART_KINDS, "size": SIZES, "rank": RANKS, "pos": PART_POS, "state": STATES, "quant": QUANTS})
SEAT_SCHEMA = _ref_schema(SEAT_KEYS, {"kind": SEAT_KINDS, "size": SIZES, "rank": RANKS, "pos": SEAT_POS},
                          {"for": PART_SCHEMA})
GOAL_SCHEMA = {"type": "object", "properties": {"part": PART_SCHEMA, "seat": SEAT_SCHEMA, "on": PART_SCHEMA,
                                                "pose": {"enum": POSES}},
               "required": ["part"], "additionalProperties": False}
SPEC_SCHEMA = {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": "RC instruction goal spec",
               "type": "object", "properties": {"goals": {"type": "array", "items": GOAL_SCHEMA, "minItems": 1, "maxItems": 4},
                                                "ordered": {"type": "boolean"}},
               "required": ["goals", "ordered"], "additionalProperties": False}


def _order(d, keys):
    return {k: d[k] for k in keys if k in d and d[k] not in (None, "", {})}

def canon_part(p):
    return _order(p, PART_KEYS) if p else None

def canonical(spec):
    """Normalise a spec for comparison: drop own-seat qualifiers, fixed key order."""
    spec = copy.deepcopy(spec)
    goals = []
    for g in spec.get("goals", []):
        part = canon_part(g.get("part") or {})
        out = {"part": part}
        seat = g.get("seat")
        if seat:
            seat = dict(seat)
            if seat.get("for"):
                seat["for"] = canon_part(seat["for"])
                if seat["for"] == part:
                    del seat["for"]
            if seat["kind"] in ("hole", "hex_pocket", "seat") and seat.get("size") and seat.get("size") == part.get("size") \
                    and part["kind"] != "washer":
                del seat["size"]
            if seat["kind"] == "tray":
                seat = {"kind": "tray"}
            out["seat"] = _order(seat, SEAT_KEYS)
        if g.get("on"):
            out["on"] = canon_part(g["on"])
        if g.get("pose"):
            out["pose"] = g["pose"]
        goals.append(out)
    return {"goals": goals, "ordered": bool(spec.get("ordered", False))}

def key(x):
    return json.dumps(x, sort_keys=False, separators=(",", ":"))

# ---------------------------------------------------------------- gold label DSL
# goals separated by ";", optional "ORD" prefix:  PART > SEAT [on PART] [standing]  |  PART on PART
# PART: kind[k=v,...] keys s=size r=rank p=pos st=state;  SEAT: tray | hole[...] | hex[...] (keys + for=PART)
_SHORT = {"s": "size", "r": "rank", "p": "pos", "st": "state", "q": "quant", "for": "for"}

def _split_top(s, sep):
    out, depth, cur = [], 0, ""
    i = 0
    while i < len(s):
        c = s[i]
        if c == "[": depth += 1
        if c == "]": depth -= 1
        if depth == 0 and s.startswith(sep, i):
            out.append(cur); cur = ""; i += len(sep); continue
        cur += c; i += 1
    out.append(cur)
    return [x.strip() for x in out]

def _ref(s, seat=False):
    s = s.strip()
    name, _, rest = s.partition("[")
    name = name.strip()
    d = {"kind": {"hex": "hex_pocket"}.get(name, name)}
    if rest:
        for kv in _split_top(rest[:-1], ","):
            k, v = kv.split("=", 1)
            k = _SHORT[k.strip()]
            d[k] = _ref(v) if k == "for" else v.strip()
    return _order(d, SEAT_KEYS if seat else PART_KEYS)

def gold(dsl):
    dsl = dsl.strip(); ordered = dsl.startswith("ORD ")
    if ordered:
        dsl = dsl[4:]
    goals = []
    for g in _split_top(dsl, ";"):
        standing = g.endswith(" standing")
        if standing:
            g = g[: -len(" standing")]
        if ">" in g:
            part, rest = _split_top(g, ">")
            bits = _split_top(rest, " on ")
            goal = {"part": _ref(part), "seat": _ref(bits[0], seat=True)}
            if len(bits) > 1:
                goal["on"] = _ref(bits[1])
        else:
            part, on = _split_top(g, " on ")
            goal = {"part": _ref(part), "on": _ref(on)}
        if standing:
            goal["pose"] = "standing"
        goals.append(goal)
    return canonical({"goals": goals, "ordered": ordered})

def to_dsl(spec):
    def r(p, seat=False):
        name = {"hex_pocket": "hex"}.get(p["kind"], p["kind"])
        inv = {v: k for k, v in _SHORT.items()}
        kv = [f"{inv[k]}={r(v) if k == 'for' else v}" for k, v in p.items() if k != "kind"]
        return name + (f"[{','.join(kv)}]" if kv else "")
    parts = []
    for g in spec["goals"]:
        if "seat" in g:
            s = f"{r(g['part'])} > {r(g['seat'], True)}" + (f" on {r(g['on'])}" if "on" in g else "")
        else:
            s = f"{r(g['part'])} on {r(g['on'])}"
        parts.append(s + (" standing" if g.get("pose") else ""))
    return ("ORD " if spec.get("ordered") else "") + " ; ".join(parts)
