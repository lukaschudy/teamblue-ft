"""Rule grammar: instruction -> goal spec (schema.py). Placeholder chunking + clause skeleton interpretation."""
import re, copy
from .schema import BOLT_LENGTH_MM, HOLE_MM, POCKET_MM, GOAL_SIZES, canonical

RANKW = {"smaller": "smallest", "smallest": "smallest", "shorter": "smallest", "shortest": "smallest", "little": "smallest",
         "thinner": "smallest", "thinnest": "smallest", "small": "smallest", "tiniest": "smallest", "tiny": "smallest", "narrowest": "smallest", "narrower": "smallest",
         "larger": "largest", "largest": "largest", "longer": "largest", "longest": "largest", "bigger": "largest",
         "biggest": "largest", "big": "largest", "widest": "largest", "wider": "largest", "large": "largest", "thicker": "largest", "thickest": "largest",
         "middle-sized": "middle", "medium": "middle", "medium-sized": "middle", "mid-sized": "middle"}
KINDW = {"bolt": "bolt", "bolts": "bolt", "screw": "bolt", "nut": "nut", "nuts": "nut", "washer": "washer", "washers": "washer"}
SEATW = {"tray": "tray", "hole": "hole", "holes": "hole", "bore": "hole", "pocket": "hex_pocket", "pockets": "hex_pocket"}
NUMW = {"both": 2, "two": 2, "three": 3, "all": 0}
PICKUP = {"pick", "grab", "take", "get", "lift"}
ON_PREP = {"onto", "on", "over", "around", "of", "along", "down"}

def _norm(t):
    t = " " + t.lower().strip().rstrip(".?!") + " "
    t = t.replace("×", "x").replace("’", "'")
    t = re.sub(r"\bm(\d\d)\s*x\s*\d+\b", r"m\1", t)
    t = re.sub(r"(\d+)\s*-?\s*mm(?:[- ]long)?\b", r"\1mm", t)
    t = re.sub(r"\. (?=\w)", " ; ", t)
    t = re.sub(r"\b(that|which|it|what)'s\b", r"\1 is", t)
    t = re.sub(r"\bopenings?\b", "hole", t)
    t = re.sub(r"\bthe (left|right)(?:most|-most|-hand)? (bolt|nut|washer)\b", r"the \2 on the \1", t)
    t = re.sub(r"\s*,?\s*with (?:its|the) head (?:facing|pointing|turned) down(?:ward|wards)?\b|\s*,?\s*head(?:[- ]first|[- ]down)\b", " upright ", t)
    t = re.sub(r",\s*(?:and\s+)?(?:(?:positioned|placed|set|stood) )?(?:upright|standing(?: up)?|on its head|vertical(?:ly)?)\b", " upright ", t)
    t = re.sub(r",?\s*with (?:its|the) head (?:resting|touching|on|against) (?:the )?(?:surface|bottom|tray floor|floor|tray)\b", " upright ", t)
    t = re.sub(r"\bvertical\b", "standing", t)
    t = re.sub(r" (?:that|which) (?:can )?(?:hold|holds|fit|fits|take|takes|accept|accepts|receive|receives) (?:it|them)\b", " ", t)
    t = re.sub(r"(?: upright)+(?: (?:and|,) (?:upright|standing))*", " upright", t)
    t = re.sub(r" (?:that|which) is (?:the right size|the correct size|suitable|sized|appropriate|right|meant) for (?:it|them)\b", " ", t)
    t = re.sub(r" (holes?|pockets?) (?:that |which |where )?(the (?:\S+ ){0,5}?(?:bolts?|nuts?)) (?:goes|fits|slides|belongs|is inserted)(?: in| into| through| to)?(?=[\s,;])", r" \1 for \2", t)
    t = re.sub(r"\b(?:after that|afterwards|once that is done|once done|once that's done|when that is done|when done)\b", " then ", t)
    t = re.sub(r"\b(?:centre|center|central)\b", "middle", t)
    t = re.sub(r"\bhex nut", "nut", t)
    t = re.sub(r" (holes?|pockets?) (the (?:\S+ ){0,5}?(?:bolts?|nuts?)) (?:fits|fit|goes in|belongs in)(?=[\s,;])", r" \1 for \2", t)
    t = re.sub(r"(?<=[;,]) also\b|^ also\b", " ", t)
    t = re.sub(r"\bmiddle[- ]sized?\b", "middle-sized", t)
    t = re.sub(r"\bmedium[- ]sized\b", "middle-sized", t)
    t = re.sub(r"\bhead[- ](down|up|first)\b", r"head \1", t)
    t = re.sub(r"\bhex(?:agonal)?[- ](?:pocket|recess|socket)s?\b|\bpockets?\b", "pocket", t)
    t = re.sub(r"\bpick (\w+ )?up\b|\bpick up\b", "pick", t)
    t = re.sub(r"\b(?:could|can|would) you (?:please )?|\bplease\b|\byour task\s*:|\bnext to\b", " ", t)
    t = re.sub(r"\s*([,;:])\s*", r" \1 ", t)
    t = re.sub(r"(\w)'s\b", r"\1 's", t)
    return " " + re.sub(r"\s+", " ", t).strip() + " "

POS_RE = re.compile(r" (?:that is |which is |the one )?(nearer|nearest|closer|closest|farther|farthest|further|furthest)"
                    r"(?: (?:away )?(?:from|to))? the (tray|robot(?: base)?|base|fixture) ")
SIDE_RE = re.compile(r" (?:that is |which is )?(?:on the |to the |from the |at the )(left|right)(?: side| hand side)? ")
STATE_REL = re.compile(r" (bolt|nut|washer) (?:that|which) (?:is )?(standing|stands|upright|leaning|leans|lying|lies|resting|rests)"
                       r"((?: up| upright| flat| on (?:its|a|an|one of its) (?:head|edge|side|flat)s?| against the fixture)*) ")
NUT_EDGE = re.compile(r" nut (?:standing|resting|sitting) on (?:its|a|an|one of its) (?:edge|side|flat)s? ")
LEAN_POST = re.compile(r" (bolt|nut|washer) (?:that is |which is )?leaning against the fixture ")
OF_THE = re.compile(r" (\w+) of the (?:two|three|\d) (bolt|nut|washer)s ")

class Ref(dict):
    pass

def _state(word, rest, kind):
    if word.startswith(("lean",)): return "leaning"
    if word.startswith(("ly", "lie")): return "lying"
    if kind == "nut" and re.search(r"edge|flat|side", rest): return "on_edge"
    return "standing"

def chunk(t):
    """Replace referring expressions by placeholders; returns tokens and the ref table."""
    refs = []
    def add(d):
        refs.append(d); return f" §{len(refs)-1} "
    t = POS_RE.sub(lambda m: f" @pos={'near' if m.group(1)[0] in 'nc' else 'far'}_{'robot' if m.group(2) in ('robot', 'robot base', 'base') else m.group(2)} ", t)
    t = SIDE_RE.sub(lambda m: f" @pos={m.group(1)} ", t)
    t = re.sub(r" in the middle (?!(?:hole|holes|pocket|pockets|tray)\b)", " @pos=middle ", t)
    t = STATE_REL.sub(lambda m: f" {m.group(1)} @st={_state(m.group(2), m.group(3), m.group(1))} ", t)
    t = NUT_EDGE.sub(" nut @st=on_edge ", t)
    t = LEAN_POST.sub(lambda m: f" {m.group(1)} @st=leaning ", t)
    t = OF_THE.sub(lambda m: f" {m.group(1)} {m.group(2)} " if m.group(1) in RANKW else m.group(0), t)
    toks = t.split()
    # part NPs: [det] [mods]* head [post]*
    out, i = [], 0
    DET = {"the", "a", "an", "that", "this", "same", "its", "their", "both", "all", "three", "two", "other"}
    def mods_to(d, words, head_kind):
        for w in words:
            if w in RANKW: d["rank"] = RANKW[w]
            elif re.fullmatch(r"m\d\d", w): d["size"] = w.upper()
            elif re.fullmatch(r"\d+mm", w):
                n = int(w[:-2]); table = {"bolt": BOLT_LENGTH_MM, "hole": HOLE_MM, "hex_pocket": POCKET_MM}.get(head_kind, {})
                if n in table: d["size"] = table[n]
            elif w in ("standing", "upright"): d["state"] = "standing"
            elif w == "leaning": d["state"] = "leaning"
            elif w == "lying": d["state"] = "lying"
            elif w == "middle": d["pos"] = "middle"
            elif w.startswith("@pos="): d["pos"] = w[5:]
            elif w.startswith("@st="): d["state"] = w[4:]
            elif w in ("same", "that", "this"): d["coref"] = True
            elif w in NUMW: d["num"] = NUMW[w] or d.get("num", 0)
            elif w in ("own", "matching", "its", "their"): d["own"] = True
    while i < len(toks):
        w = toks[i]
        is_seat = w in SEATW and not (w == "tray" and i + 1 < len(toks) and toks[i + 1] == "floor")
        is_part = w in KINDW or w in ("it", "one", "them") or (re.fullmatch(r"m\d\d", w) and (i + 1 == len(toks) or toks[i + 1] not in KINDW and toks[i + 1] not in SEATW))
        if not (is_seat or is_part):
            out.append(w); i += 1; continue
        # collect pre-modifiers backwards from out
        j = len(out)
        while j > 0 and (out[j-1] in RANKW or out[j-1] in DET or re.fullmatch(r"m\d\d|\d+mm|@.*", out[j-1]) or out[j-1] in
                         ("standing", "upright", "leaning", "lying", "middle", "own", "matching", "same", "other")):
            j -= 1
        pre = out[j:]; del out[j:]
        if is_seat:
            d = Ref(kind=SEATW[w], seat=True)
            if pre and pre[0] in ("that", "this", "same") or "same" in pre: d["coref"] = True
            mods_to(d, [p for p in pre if p not in ("that", "this", "same")], d["kind"])
            # possessive "the X 's hole": out ends with part placeholder + 's
            if len(out) >= 2 and out[-1] == "'s" and out[-2].startswith("§"):
                d["for"] = refs[int(out[-2][1:])]; out.pop(); out.pop()
            i += 1
            post = toks[i:]
            if post and post[0].startswith("@pos="):
                d["pos"] = {"near_robot": "near_robot", "far_robot": "far_robot", "middle": "middle"}.get(post[0][5:]); i += 1
            m = re.match(r"(?:that |which )?(?:matches|matching|fits|fit|for|sized for|of)( its| their)?( own)? size ", " ".join(toks[i:]) + " ")
            m2 = re.match(r"(?:that |which )?(?:matches|matching|fits|fit|sized for|for|meant for) (it|them) ", " ".join(toks[i:]) + " ")
            m3 = re.match(r"(?:that |which )?(?:matches|matching|fits|fit|sized for|for|meant for|of) (?=the |that |this )", " ".join(toks[i:]) + " ")
            if m:
                d["own"] = True; i += len(m.group(0).split())
            elif m2:
                d["own"] = True; i += len(m2.group(0).split())
            elif m3 and d["kind"] != "tray":
                i += len(m3.group(0).split())
                # parse the embedded part NP recursively: take tokens up to the next clause boundary
                k = i
                while k < len(toks) and toks[k] not in (",", ";", "then", "and", "into", "in", "onto", "with", "through", "before", "after", "once"):
                    k += 1
                sub_toks, sub_refs = chunk_tokens(toks[i:k])
                if sub_refs:
                    d["for"] = sub_refs[0]
                i = k
            out.append(add(d).strip())
            continue
        d = Ref(kind=KINDW.get(w, None), seat=False)
        if w in ("it", "them"): d["pron"] = True
        if w == "one": d["one"] = True
        if re.fullmatch(r"m\d\d", w): d["size"] = w.upper(); d["kind"] = None
        mods_to(d, pre, d["kind"])
        i += 1
        while i < len(toks) and (toks[i].startswith("@pos=") or toks[i].startswith("@st=")):
            mods_to(d, [toks[i]], d["kind"]); i += 1
        if w in ("bolts", "nuts", "washers") and "num" not in d: d["num"] = 0
        out.append(add(d).strip())
    return out, refs

def chunk_tokens(toks):
    return chunk(" " + " ".join(toks) + " ")

def _clean(d):
    if d is None: return None
    return {k: d[k] for k in ("kind", "size", "rank", "pos", "state") if d.get(k)}

BOUND = {",", ";", "then", "and", "finally", "next", "afterwards", "before", "after", "once", "first", "while"}

def parse(text):
    t = _norm(text)
    ordered = bool(re.search(r"\b(then|first|finally|next|afterwards|after|before|once|in that order|followed by)\b", t))
    if re.search(r"\bin (?:either|any) order\b", t): ordered = False
    t = re.sub(r"\b(?:,\s*)?in (?:either|any|that) order\b", " ", t)
    toks, refs = chunk(t)
    # split into fragments at boundaries
    frags, cur, marks = [], [], []
    for w in toks:
        if w in BOUND:
            if cur: frags.append((cur, marks)); cur, marks = [], []
            if w in ("before", "after", "once"): marks = marks + [w]
            continue
        cur.append(w)
    if cur: frags.append((cur, marks))
    # merge seat-only fragments forward ("in the tray, stand ...") and part-only fragments that share a seat
    merged = []
    for f, m in frags:
        has_part = any(w.startswith("§") and not refs[int(w[1:])]["seat"] for w in f)
        has_seat = any(w.startswith("§") and refs[int(w[1:])]["seat"] for w in f)
        merged.append({"toks": f, "marks": m, "part": has_part, "seat": has_seat})
    frs = []
    pending_seat = None
    for k, fr in enumerate(merged):
        if not fr["part"] and fr["seat"] and k + 1 < len(merged) and not frs:
            pending_seat = fr["toks"]; continue
        if pending_seat:
            fr["toks"] = fr["toks"] + pending_seat; fr["seat"] = True; pending_seat = None
        frs.append(fr)
    # shared seat: "put §0 and §1 in §2": fragment with only parts (and maybe verb) followed by a verbless part+seat fragment
    i = 0
    while i < len(frs) - 1:
        a, b = frs[i], frs[i + 1]
        bverb = b["toks"][0] if b["toks"] else ""
        if a["part"] and not a["seat"] and b["seat"] and b["toks"] and b["toks"][0].startswith("§") and \
                not refs[int(b["toks"][0][1:])].get("pron") and a["toks"][0] not in PICKUP:
            seat_w = [w for w in b["toks"] if w.startswith("§") and refs[int(w[1:])]["seat"]]
            a["toks"] = a["toks"] + ["in"] + seat_w[:1]; a["seat"] = True; a["shared"] = True
        i += 1
    mentions, goals, kinds_seen = [], [], []
    last_seat = None
    def resolve(d, subject=None):
        d = copy.copy(d)
        if d.get("kind") is None and not d.get("pron") and not d.get("one"):
            d["kind"] = None
        if d.get("pron"):
            for mnt in reversed(mentions):
                if subject is None or _clean(mnt) != _clean(subject):
                    return mnt
            return mentions[-1] if mentions else Ref(kind="bolt")
        if d.get("one"):
            d["kind"] = kinds_seen[-1] if kinds_seen else "bolt"
        if d.get("kind") and (d.get("coref") or len(_clean(d)) == 1) and not d.get("num"):
            for mnt in reversed(mentions):
                if mnt.get("kind") == d["kind"]:
                    if d.get("coref") or len(_clean(mnt)) > 1:
                        return mnt
                    break
        return d
    for fr in frs:
        f = fr["toks"]
        fgoals = []
        subj = None; seat = None; on = None; implicit_washer = False; target_part = None
        for idx, w in enumerate(f):
            if not w.startswith("§"):
                continue
            r = refs[int(w[1:])]
            prev = f[idx - 1] if idx else ""
            if r["seat"]:
                if seat is None: seat = r
                continue
            if r.get("kind") is None and r.get("size") and not r.get("pron"):
                sz = r["size"]
                cands = [k for k in ("bolt", "nut", "washer") if sz in GOAL_SIZES[k]]
                r = Ref(r); r["kind"] = cands[0] if len(cands) == 1 else None
            if subj is None and prev not in ON_PREP | {"through", "with", "under"} and not (prev == "in" and fr.get("shared") is None and False):
                subj = resolve(r); subj_tok = idx
                if subj.get("kind"): kinds_seen.append(subj["kind"])
                continue
            rr = resolve(r, subject=subj)
            if prev == "through":
                on = rr
            elif prev == "with" and subj is not None and f[0] == "cover":
                subj, target_part = rr, None
            elif prev == "with":
                if rr.get("kind") == "washer": on = rr; implicit_washer = True
            elif prev in ON_PREP:
                target_part = rr
            elif fr.get("shared") or prev == "and" or (prev.startswith("§")):
                fgoals.append(rr)
            elif subj is not None and rr.get("kind"):
                fgoals.append(rr)
            if rr.get("kind"): kinds_seen.append(rr["kind"])
        # register mentions in text order
        for w in f:
            if w.startswith("§"):
                r = refs[int(w[1:])]
                if r["seat"] and r.get("for"): mentions.append(resolve(r["for"]))
        if subj is None and seat is None:
            for w in f:
                if w.startswith("§") and refs[int(w[1:])].get("kind") and not refs[int(w[1:])]["seat"]:
                    kinds_seen.append(refs[int(w[1:])]["kind"])
            continue
        if f and f[0] == "cover" and seat is not None and subj is not None and subj.get("kind") != "washer":
            # "cover the hole ... with the washer": the washer is the moved part
            pass
        subjects = [subj] + fgoals if subj is not None else []
        for s in subjects:
            if s is not None and s not in mentions: mentions.append(s)
        words = set(f)
        pose = bool(words & {"stand", "stands", "standing", "upright"} or re.search(r"on its head|head down", " ".join(f)))
        if subj is None:
            continue
        if seat is None and target_part is None and on is None:
            # no destination: pose update for an existing goal ("... and stand it on its head") or ellipsis/pickup
            prev_goal = next((g for g in reversed(goals) if _clean(g["part"]) == _clean(subj)), None)
            if prev_goal is not None:
                if pose: prev_goal["pose_hint"] = True
                continue
            if f[0] in PICKUP:
                continue
            if goals and fr["marks"] == [] and goals[-1].get("seat"):
                seat = goals[-1]["seat_ref"]
            else:
                continue
        expanded = []
        for s in subjects:
            n = s.get("num")
            if n is not None and s.get("kind"):
                ranks = ["smallest", "largest"] if n in (0, 2) else ["smallest", "middle", "largest"]
                expanded += [Ref(kind=s["kind"], rank=rk) for rk in ranks]
            else:
                expanded.append(s)
        for s in expanded:
            g = {"part": s, "marks": fr["marks"], "frag": len(goals)}
            if seat is not None:
                g["seat_ref"] = seat
                sd = {"kind": seat["kind"]}
                for kk in ("size", "rank", "pos"):
                    if seat.get(kk): sd[kk] = seat[kk]
                if seat.get("for"):
                    sd["for"] = _clean(resolve(seat["for"]))
                elif seat.get("coref") and last_seat is not None and s.get("kind") == "washer":
                    sd = dict(last_seat)
                elif seat["kind"] == "hole" and s.get("kind") == "washer" and not any(sd.get(x) for x in ("size", "rank", "pos")) \
                        and last_seat is not None:
                    sd = dict(last_seat)
                g["seat"] = sd
                if seat["kind"] != "tray":
                    ls = dict(sd)
                    if not any(ls.get(x) for x in ("for", "size", "rank", "pos")):
                        ls["for"] = _clean(s)
                    last_seat = ls
            if on is not None:
                g["on"] = on
                if implicit_washer: g["implicit_washer"] = True
            elif target_part is not None and s.get("kind") == "washer" and target_part.get("kind") == "bolt" and seat is None:
                g["on"] = target_part
            elif target_part is not None and seat is None:
                g["seat"] = {"kind": "tray"} if False else None
            if pose and g.get("seat", {}) and g["seat"].get("kind") == "tray" and s.get("kind") == "bolt":
                g["pose"] = "standing"
            goals.append(g)
    # pose hints, implicit washer goals, ordering marks
    final = []
    for g in goals:
        if g.get("pose_hint") and g.get("seat", {}) and g["seat"]["kind"] == "tray" and g["part"].get("kind") == "bolt":
            g["pose"] = "standing"
        if g.get("on") and g["part"].get("kind") == "bolt" and not g.get("seat"):
            g["seat"] = {"kind": "hole"}
        if g.get("on") and g["part"].get("kind") == "bolt" and g.get("seat"):
            g["seat"] = {"kind": g["seat"]["kind"]} if not g["seat"].get("for") else g["seat"]
            if not any(x["part"].get("kind") == "washer" and x.get("seat") for x in goals):
                final.append({"part": _clean(g["on"]), "seat": {"kind": "hole", "for": _clean(g["part"])}, "marks": g["marks"]})
        final.append(g)
    # execution order: "before X, Y" -> Y first; "X after/once Y" or "after Y, X" -> Y first
    out = list(final)
    fr_marks = [g["marks"] for g in out]
    if any("before" in m for m in fr_marks) and fr_marks and "before" in fr_marks[0]:
        n = sum(1 for m in fr_marks if "before" in m)
        out = out[n:] + out[:n]
    elif any(("after" in m or "once" in m) for m in fr_marks[1:]):
        k = next(i for i, m in enumerate(fr_marks) if i > 0 and ("after" in m or "once" in m))
        out = out[k:] + out[:k]
    spec = {"goals": [], "ordered": ordered}
    for g in out:
        goal = {"part": _clean(g["part"]) or {"kind": "bolt"}}
        if goal["part"].get("kind") is None: goal["part"]["kind"] = "bolt"
        if g.get("seat"): goal["seat"] = {k: v for k, v in g["seat"].items() if v}
        if g.get("on"): goal["on"] = _clean(g["on"])
        if g.get("pose"): goal["pose"] = "standing"
        if goal.get("seat") or goal.get("on"):
            spec["goals"].append(goal)
    return canonical(spec)
