"""Ground a parsed spec onto the scene: PartRef/SeatRef -> concrete part ids / engine seat ids, then
compile engine goals ({part, seat, on, pose}) and decoys; fuse with the goal-image seat check."""
import math
from .schema import GOAL_SIZES, HOLE_SIZES, POCKET_SIZES, canon_part

def msize(s):  # "M24" -> 24
    return int(s[1:]) if s else 0

def _rf(xy, fx):  # world xy -> robot-base frame (base at origin, x forward, y left)
    return xy

def resolve_part(ref, dets, scene):
    """dets: [{id, kind, size, xy, state}]. Returns (id or None, n_candidates)."""
    c = [d for d in dets if d["kind"] == ref["kind"] or (ref["kind"] == "part" and d["size"] in GOAL_SIZES.get(d["kind"], ()))]
    if ref.get("size"): c = [d for d in c if d["size"] == ref["size"]]
    if ref.get("state"): c = [d for d in c if d.get("state") == ref["state"]] or c
    if not c: return None, 0
    if ref.get("rank"):
        g = [d for d in c if _goal(d)] or c  # clutter never makes a phrasing ambiguous
        g = sorted(g, key=lambda d: msize(d["size"]))
        i = {"smallest": 0, "largest": -1, "second_smallest": 1, "second_largest": -2}.get(ref["rank"], len(g) // 2)
        c = [g[i]] if -len(g) <= i < len(g) else []
    pos = ref.get("pos")
    if pos and len(c) > 1:
        anchor = {"tray": scene["tray_xy"], "robot": (0.0, 0.0), "fixture": scene["fixture_xy"]}
        if pos in ("left", "right"):
            c = sorted(c, key=lambda d: d["xy"][1]); c = [c[-1] if pos == "left" else c[0]]
        elif pos == "middle":
            c = sorted(c, key=lambda d: d["xy"][1]); c = [c[len(c) // 2]]
        else:
            rel, a = pos.split("_")
            if a in anchor:
                ax = anchor[a]; dist = lambda d: math.hypot(d["xy"][0] - ax[0], d["xy"][1] - ax[1])
            else:  # relative to the nearest other goal-size part of kind a
                others = [o for o in dets if o["kind"] == a and _goal(o)] or [o for o in dets if o["kind"] == a]
                dist = lambda d: min((math.hypot(d["xy"][0] - o["xy"][0], d["xy"][1] - o["xy"][1]) for o in others if o["id"] != d["id"]), default=1e9)
            c = [min(c, key=dist) if rel == "near" else max(c, key=dist)]
    if len(c) > 1:
        g = [d for d in c if _goal(d)]
        if len(g) == 1: c = g
    return (c[0]["id"] if len(c) == 1 else None), len(c)

def _goal(d):
    return d["size"] in GOAL_SIZES.get(d["kind"], ())

def resolve_seat(seat, part_id, dets, scene):
    """scene["seats"]: {seat_id: (x, y)} world. Returns a seat id or None (unresolved -> goal image)."""
    if seat["kind"] == "tray": return "tray"
    if seat["kind"] == "seat":  # the part's own seat, kind unknown at parse time
        d = next((d for d in dets if d["id"] == part_id), None)
        if not d or d["kind"] not in ("bolt", "nut"): return None
        seat = {**seat, "kind": "hole" if d["kind"] == "bolt" else "hex_pocket"}
    sizes = HOLE_SIZES if seat["kind"] == "hole" else POCKET_SIZES
    prefix = "bore_m" if seat["kind"] == "hole" else "hex_m"
    ids = [prefix + s[1:] for s in sizes]
    if seat.get("size"): return prefix + seat["size"][1:] if seat["size"] in sizes else None
    if seat.get("for"):
        pid, _ = resolve_part(seat["for"], dets, scene)
        d = next((d for d in dets if d["id"] == pid), None)
        return prefix + d["size"][1:] if d and d["size"] in sizes else None
    if seat.get("rank"):
        s = sorted(ids, key=lambda i: int(i.split("_m")[1]))
        return {"smallest": s[0], "largest": s[-1], "middle": s[1], "second_smallest": s[1], "second_largest": s[-2]}[seat["rank"]]
    if seat.get("pos") in ("left", "right"):
        by_y = sorted(ids, key=lambda i: scene["seats"][i][1])  # robot frame: +y is left
        y = [scene["seats"][i][1] for i in by_y]
        if (y[-1] - y[-2] if seat["pos"] == "left" else y[1] - y[0]) < 0.02: return None  # no clear side -> goal image
        return by_y[-1] if seat["pos"] == "left" else by_y[0]
    if seat.get("pos"):
        by_dist = sorted(ids, key=lambda i: math.hypot(*scene["seats"][i]))  # distance from the robot base
        return {"near_robot": by_dist[0], "middle": by_dist[1], "far_robot": by_dist[-1]}[seat["pos"]]
    d = next((d for d in dets if d["id"] == part_id), None)  # own seat
    if d and d["kind"] != "washer" and d["size"] in sizes: return prefix + d["size"][1:]
    return None

def _expand(spec, dets, scene):
    """quant=all -> one goal per matching goal-size part (smallest first); returns [(spec_index, goal, part_id or None, n)]."""
    out = []
    for si, g in enumerate(spec["goals"]):
        ref = g["part"]
        if ref.get("quant") == "all":
            base = {k: v for k, v in ref.items() if k != "quant"}
            tray = g.get("seat", {}).get("kind") == "tray"
            c = [d for d in dets if (d["kind"] == base["kind"] or base["kind"] == "part") and (tray or _goal(d))
                 and (not base.get("size") or d["size"] == base["size"]) and (not base.get("state") or d.get("state") == base["state"])]
            if g.get("seat", {}).get("kind") == "hole": c = [d for d in c if d["kind"] == "bolt"]
            if g.get("seat", {}).get("kind") == "hex_pocket": c = [d for d in c if d["kind"] == "nut"]
            for d in sorted(c, key=lambda d: msize(d["size"])):
                out.append((si, {**g, "part": {"kind": d["kind"], "size": d["size"]}}, d["id"], 1))
            if not c: out.append((si, g, None, 0))
        else:
            pid, n = resolve_part(ref, dets, scene); out.append((si, g, pid, n))
    return out

def ground(spec, dets, scene):
    goals, unresolved = [], []
    for si, g, pid, n in _expand(spec, dets, scene):
        out = {"part": pid, "spec_index": si}
        if pid is None: unresolved.append(("part", canon_part(g["part"]), n))
        if g.get("seat"):
            out["seat"] = resolve_seat(g["seat"], pid, dets, scene)
            if out["seat"] is None: unresolved.append(("seat", g["seat"]))
        if g.get("on"):
            out["on"], n2 = resolve_part(g["on"], dets, scene)
            if out["on"] is None: unresolved.append(("on", canon_part(g["on"]), n2))
        if g.get("pose"): out["pose"] = g["pose"]
        goals.append(out)
    used = {x for g in goals for x in (g.get("part"), g.get("on"))}
    kinds = {g["part"]["kind"] for g in spec["goals"]}
    decoys = [d["id"] for d in dets if (d["kind"] in kinds or "part" in kinds) and d["id"] not in used and _goal(d)]
    return {"goals": goals, "decoys": decoys, "unresolved": unresolved, "ordered": spec["ordered"]}

def fuse(grounded, seat_scores, dets, margin=0.08, min_score=0.15):
    """Goal-image check (goalseat.py: cyan coverage lost per fixture seat, current vs goal side views).
    - fill: an unresolved fixture seat takes the best-scoring free seat of the right kind;
    - confirm: every parsed fixture seat scores >= min_score;
    - override: a parsed seat scoring < min_score while an unclaimed seat of the same kind scores > it + margin
      and holds the matching size of another candidate part -> re-target that part (e.g. smaller/larger mix-up)."""
    g = grounded; status = "confirmed"; claimed = {x["seat"] for x in g["goals"] if x.get("seat")}
    for x in g["goals"]:
        s = x.get("seat")
        if s == "tray": continue
        kind = "bore" if dets_kind(x, dets) in ("bolt", "washer") else "hex"
        free = {k: v for k, v in seat_scores.items() if k.startswith(kind) and k not in claimed}
        if s is None:
            if free:
                x["seat"] = max(free, key=free.get); claimed.add(x["seat"]); status = "filled"
            continue
        if seat_scores.get(s, 0) < min_score and free:
            best = max(free, key=free.get)
            if free[best] > seat_scores.get(s, 0) + margin:
                size = "M" + best.split("_m")[1]
                alt = [d for d in dets if d["kind"] == dets_kind(x, dets) and d["size"] == size]
                if dets_kind(x, dets) == "washer" or alt:
                    if alt and dets_kind(x, dets) != "washer": x["part"] = alt[0]["id"]
                    claimed.discard(s); x["seat"] = best; claimed.add(best); status = "overridden"
                else:
                    status = "conflict"
    return g, status

def dets_kind(goal, dets):
    d = next((d for d in dets if d["id"] == goal.get("part")), None)
    return d["kind"] if d else None
