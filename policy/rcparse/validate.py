"""Spec-level checks mirroring the engine's goal rules (tabletop._parse_goal / _check_fit / _check_stacks)."""
from .schema import KIT, HOLE_SIZES, POCKET_SIZES, canon_part

SEAT_OK = {"bolt": {"tray", "hole"}, "nut": {"tray", "hex_pocket"}, "washer": {"tray", "hole"}, "part": {"tray", "seat"}}
ALL_SIZES = {s for v in KIT.values() for s in v}

def errors(spec):
    errs = []
    goals = spec.get("goals") or []
    if not goals: return ["no goals"]
    if len(goals) > 4: errs.append("more than 4 goals")
    parts = [canon_part(g["part"]) for g in goals]
    for i, p in enumerate(parts):
        if p in parts[:i] and not p.get("rank") is None: errs.append(f"part {p} has two goals")
    for g in goals:
        p, seat, on = g["part"], g.get("seat"), g.get("on")
        k = p["kind"]
        if p.get("size") and p["size"] not in KIT.get(k, ALL_SIZES): errs.append(f"no {p['size']} {k} in the kit")
        if k == "part" and (on or g.get("pose")): errs.append("unstated kind in a stack or pose goal")
        if not seat and not on: errs.append("goal without seat or on")
        if g.get("pose") and (k != "bolt" or not seat or seat["kind"] != "tray"): errs.append("pose standing only for a bolt in the tray")
        if seat:
            if seat["kind"] not in SEAT_OK[k]: errs.append(f"{k} cannot go in {seat['kind']}")
            if seat.get("size") and seat["kind"] == "hole" and seat["size"] not in HOLE_SIZES: errs.append("no such hole")
            if seat.get("size") and seat["kind"] == "hex_pocket" and seat["size"] not in POCKET_SIZES: errs.append("no such pocket")
            if seat["kind"] != "tray" and k != "washer" and seat.get("size") and p.get("size") and seat["size"] != p["size"]:
                errs.append("part in another part's seat")
            if k == "washer" and seat["kind"] == "hole" and not any(seat.get(x) for x in ("for", "size", "rank", "pos")):
                errs.append("washer over an unspecified hole")
        if on:
            if seat:
                if not (k == "bolt" and on["kind"] == "washer" and seat["kind"] == "hole"): errs.append("on with a seat is a bolt in a hole on a washer")
                elif not any(x["part"]["kind"] == "washer" and x.get("seat", {}).get("kind") == "hole" and canon_part(x["part"]) == canon_part(on) for x in goals):
                    errs.append("bolt on washer needs the washer's goal over the hole")
                if p.get("size") == "M16": errs.append("M33 washer does not fit an M16 bolt")
            else:
                if not (k == "washer" and on["kind"] == "bolt"): errs.append("on without a seat is a washer on a bolt")
                if any(canon_part(x["part"]) == canon_part(on) for x in goals): errs.append("bolt under a washer must have no goal")
                if on.get("size") == "M16": errs.append("M33 washer does not fit an M16 bolt")
    return errs
