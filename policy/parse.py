"""Rule-based instruction -> structured goals over the engine's goal vocabulary."""
import re, json, glob
SIZE = r"(smaller|smallest|shorter|larger|largest|longer|bigger|small|large|big)"
def parse(text):
    t = text.lower(); goals = []
    clauses = re.split(r",? then |,? and (?=(?:seat|put|place|insert|drop|move|set)\b)|,? and (?=the (?:\w+ )?(?:nut|bolt|washer))|(?<=hole) and |(?<=tray) and |(?<=ocket) and ", t)
    for c in clauses:
        part = re.search(r"(washer|nut|bolt)", c)
        if not part or re.match(r"\s*(?:\w+ )?(?:it|that \w+)\b", re.sub(r"^(pick up|put|place|set|drop|move|insert|carry)\s*", "", c)):
            if goals and part is None or (part and re.search(r"\b(it|that \w+)\b", c[:part.start()])):
                pass
            if not part:
                if goals and goals[-1].get("seat") == "?":
                    goals[-1].update(seat="tray" if "tray" in c else "hole" if "hole" in c else "hex_pocket" if "pocket" in c else "?")
                continue
        rest = re.sub(r"(nearer|closer|farther|further) (?:to )?the (tray|fixture|robot)", "", c[part.end():])
        # the part named first is the subject; a later bolt/washer is a target
        sub = {"kind": part.group(1)}
        m = re.search(SIZE + r"(?: of the two)?\s*(?:\w+\s)?" + part.group(1), c)
        if m: sub["size"] = m.group(1)
        m = re.search(r"(nearer|closer|farther|further) (?:to )?the (tray|fixture|robot)", c)
        if m: sub["near"] = m.group(0)
        if "tray" in rest: seat = {"seat": "tray"}
        elif "hex pocket" in rest or "pocket" in rest: seat = {"seat": "hex_pocket", "match": "size"}
        elif "hole" in rest: seat = {"seat": "hole", "match": "size"}
        elif re.search(r"(onto|over|on) the .*bolt", rest): seat = {"on": "bolt"}
        else: seat = {"seat": "?"}
        if re.search(r"through the washer|on the washer|onto the washer", rest): seat["through"] = "washer"
        if re.search(r"(stand|upright|on its head|head down)", c[:part.end()+25]) and "standing bolt" not in c: seat["pose"] = "standing"
        goals.append({"part": sub, **seat})
    return {"goals": goals, "ordered": bool(re.search(r"\bthen\b|\bfirst\b|\bbefore\b|\bafter\b", t))}
if __name__ == "__main__":
    for f in sorted(glob.glob("/home/ubuntu/repos/rc-pack/reality-check-practice/engine/rc_engine/assets/tasks/*.json")):
        d = json.load(open(f))
        for e in d.get("instructions") or [i for v in d["variants"] for i in v["instructions"]]:
            s = e if isinstance(e, str) else e["text"]; print(json.dumps(parse(s))[:230], "<-", s[:70])
    for s in ["Place the washer over the hole that matches the smaller bolt, then insert that bolt through it.",
              "Drop the washer onto the standing bolt.", "Stand the larger bolt on its head in the tray."]:
        print(json.dumps(parse(s)), "<-", s)
