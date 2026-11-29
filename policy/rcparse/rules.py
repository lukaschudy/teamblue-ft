"""Rule grammar: instruction -> goal spec (schema.py). Placeholder chunking + clause skeleton interpretation."""
import re, copy
from .schema import BOLT_LENGTH_MM, HOLE_MM, POCKET_MM, GOAL_SIZES, canonical

RANKW = {"smaller": "smallest", "smallest": "smallest", "shorter": "smallest", "shortest": "smallest", "little": "smallest",
         "thinner": "smallest", "thinnest": "smallest", "small": "smallest", "tiniest": "smallest", "tiny": "smallest", "littlest": "smallest", "lesser": "smallest", "narrowest": "smallest", "narrower": "smallest",
         "larger": "largest", "largest": "largest", "longer": "largest", "longest": "largest", "bigger": "largest",
         "biggest": "largest", "big": "largest", "widest": "largest", "wider": "largest", "large": "largest", "thicker": "largest", "thickest": "largest",
         "middle-sized": "middle", "medium": "middle", "medium-sized": "middle", "mid-sized": "middle",
         "long": "largest", "short": "smallest", "second-largest": "second_largest", "second-smallest": "second_smallest"}
KINDW = {"bolt": "bolt", "bolts": "bolt", "screw": "bolt", "nut": "nut", "nuts": "nut", "washer": "washer", "washers": "washer",
         "part": "part", "parts": "part", "piece": "part", "pieces": "part", "item": "part", "items": "part", "component": "part", "components": "part"}
SEATW = {"tray": "tray", "hole": "hole", "holes": "hole", "bore": "hole", "pocket": "hex_pocket", "pockets": "hex_pocket",
         "fixture": "seat", "seat": "seat", "seats": "seat", "slot": "seat", "slots": "seat", "spot": "seat", "spots": "seat"}
NUMW = {"both": 2, "two": 2, "three": 3, "all": 0, "each": 0, "every": 0}
PLURAL = {"bolts", "nuts", "washers", "parts", "pieces", "items", "components"}
SEAT_DET = {"its", "their", "the", "a", "matching", "own", "correct", "right", "proper", "same"}
PICKUP = {"pick", "grab", "take", "get", "lift"}
ON_PREP = {"onto", "on", "over", "around", "of", "along", "down"}

def _norm(t):
    t = " " + t.lower().strip().rstrip(".?!") + " "
    t = t.replace("×", "x").replace("’", "'")
    t = re.sub(r"\bm(\d\d)\s*x\s*\d+\b", r"m\1", t)
    # "the 16 mm bolt" / "16-millimetre nut": a fastener named by its nominal size (holes keep their bore in mm);
    # only kit sizes, so "the 50 mm / 70 mm bolt" stays a bolt length
    t = re.sub(r"\b(12|16|20|24|30|33|36)[- ]?(?:mm|millimet(?:er|re)s?)[- ](bolt|nut|washer)s?\b", r"m\1 \2", t)
    # "the nut that fits the larger bolt": a size reference to the matching bolt, not a second goal
    t = re.sub(r"\b(nut|washer) (?:that|which) (?:fits|matches|goes (?:on|with)|belongs (?:on|to|with)) the "
               r"(m\d\d|smaller|smallest|larger|largest|shorter|shortest|longer|longest|bigger|biggest|thinner|thicker) bolt\b",
               r"\2 \1", t)
    t = re.sub(r"\b(?:parts|storage|parts storage) tray\b", "tray", t)
    t = re.sub(r"\b(all|each|both) of the\b", r"\1 the", t)
    t = re.sub(r"\bcover (the [^,;]*?) (?:with|using) (the washer)\b", r"put \2 over \1", t)
    t = re.sub(r"\buse (the washer) to cover (the [^,;]*?)(?=\s*[,;]|\s*$| then\b| and\b)", r"put \1 over \2", t)
    t = re.sub(r"\s*,?\s*(?:so|such)(?: that)? it (?:is |ends up |will be |stays )?(?:stands?|standing)(?: up| upright)?(?: on its head| head[- ]down)?\b", " upright ", t)
    t = re.sub(r"^\s*(.*?)\s*,?\s*but (?:first|before that|beforehand)\s*,?\s*(.*?)\s*$", r" \2 then \1 ", t)
    # "the larger of the two upright bolts" -> "the larger upright bolt": the 'of the two' form lost its rank when it
    # named the base a washer goes `on` (the parser then picked either standing bolt)
    t = re.sub(r"\bthe ((?:smaller|smallest|larger|largest|bigger|biggest|shorter|shortest|longer|longest|thinner|thicker)) "
               r"of the (?:two|2|three|3) ((?:standing |upright |lying |leaning )?)(bolt|nut|washer)s\b", r"the \1 \2\3", t)
    # "middle" always means the middle size: the engine's only position phrasings are 'nearer the tray / robot',
    # so "the middle bolt" / "the middle hole" is the middle-sized one, never the one physically in the middle
    t = re.sub(r"\b(?:mid|medium|intermediate)[- ]?(?:size|sized)\b", "middle-sized", t)
    t = re.sub(r"\bneither[- ](?:the[- ])?(?:largest|biggest|longest)[- ]nor[- ](?:the[- ])?(?:smallest|shortest)\b", "middle-sized", t)
    t = re.sub(r"\b(bolt|nut|washer|hole|pocket)s? of (?:the )?(?:middle|medium|intermediate) size\b", r"middle-sized \1", t)
    t = re.sub(r"\bthe middle-sized (bolt|nut|washer|hole|pocket)\b", r"the middle-sized \1", t)
    t = re.sub(r"\bthe (bolt|nut|washer|hole|pocket) of middle size\b", r"the middle-sized \1", t)
    t = re.sub(r"\bthe middle ((?:hex )?(?:bolt|nut|washer|hole|pocket))\b", r"the middle-sized \1", t)
    t = re.sub(r"\bthe ((?:hex )?(?:bolt|nut|washer|hole|pocket)) (?:that|which) is (?:the )?middle-sized(?: one)?\b", r"the middle-sized \1", t)
    t = re.sub(r"\bsecond[- ](?:largest|biggest|longest|widest)\b", "second-largest", t)
    t = re.sub(r"\bsecond[- ](?:smallest|shortest|tiniest|narrowest)\b", "second-smallest", t)
    t = re.sub(r"\bhex(?:agonal|-shaped| shaped)?[- ](?:holes?|recess(?:es)?|sockets?|slots?)\b", "pocket", t)
    # plain synonyms: a recess is a hex pocket, a ring is a washer, a bin/box/container is the tray,
    # "everything" / "all parts" means every part
    t = re.sub(r"\b(?:matching |its |their |own )*recess(?:es)?\b", "pocket", t)
    t = re.sub(r"\brings?\b", lambda m: "washers" if m.group(0).endswith("s") else "washer", t)
    t = re.sub(r"\b(?:the )?(?:bin|box|container|basket)\b", "the tray", t)
    t = re.sub(r"\beverything\b", "all the parts", t)
    t = re.sub(r"^\s*(?:last|lastly|finally)\s*,?\s*(.*?)\s*[.;]\s*first\s*,?\s*(.*?)\s*$", r" \2 then \1 ", t)
    t = re.sub(r"\bstart(?:ing)? with\b", "put", t)
    t = re.sub(r"(?:,\s*)?(?:and )?(?:finish|end)(?:ing)? with\b", " then put", t)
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
    t = re.sub(r"\b(its|their|the) (?:places?|spots?|positions?|locations?)(?= (?:in|on|at) the fixture|\s*$|\s*[,;])", r"\1 seat", t)
    t = re.sub(r"\b(seats?|slots?|spots?) (?:in|on|at) the fixture\b", r"\1", t)
    t = re.sub(r"\bwhere (?:it|they) (?:belongs?|goes|go|fits?)(?: in| on| at)?(?: the fixture)?\b", " in their seat", t)
    t = re.sub(r"\bboth (?=the [\w-]+ (?:[\w-]+ )?and )", "", t)
    t = re.sub(r"\b(nearest|closest|nearer|closer|farthest|furthest|farther|further)(?: to| from)? you\b", r"\1 the robot", t)
    t = re.sub(r"\bthe (nearest|closest|farthest|furthest) (hole|pocket|bolt|nut|washer) (to|from) the (robot|tray|fixture)\b", r"the \2 \1 \3 the \4", t)
    t = re.sub(r"\bthe right (hole|pocket)\b", r"the correct \1", t)
    t = re.sub(r"\bthe (left|right)(?:most|-most|-hand)? (hole|pocket)\b", r"the \2 on the \1", t)
    t = re.sub(r"\bthe (left|right)(?:most|-most|-hand) (hole|pocket)\b", r"the \2 on the \1", t)
    t = re.sub(r"\bon the far (left|right)\b", r"on the \1", t)
    t = re.sub(r"(?:,| and| but)? leave [^;]*? (?:alone|where (?:it|they) (?:is|are)|untouched|in place|as (?:it|they) (?:is|are))\b", " ", t)
    t = re.sub(r"(?:[,;.]| and| but)?\s*\bleave\b([^.;]*)", lambda m: m.group(0) if re.search(r"\b(?:tray|hole|pocket|fixture|bore|seat)s?\b", m.group(1)) else " ", t)
    t = re.sub(r"\b(?:the )?(\w+(?:est|er)|small|large|big|middle(?:-sized)?|medium|mid-sized|second-(?:largest|smallest)), (?:the )?(\w+(?:est|er)|small|large|big|middle(?:-sized)?|medium|mid-sized|second-(?:largest|smallest)),? and (?:the )?(\w+(?:est|er)|small|large|big|middle(?:-sized)?|medium|mid-sized|second-(?:largest|smallest)) (bolt|nut|washer)s?\b", r"the \1 \4, the \2 \4 and the \3 \4", t)
    t = re.sub(r"\b(?:the )?(\w+(?:est|er)|small|large|big|middle(?:-sized)?) and (?:the )?(\w+(?:est|er)|small|large|big|middle(?:-sized)?) (bolt|nut|washer)s?\b", r"the \1 \3 and the \2 \3", t)
    t = re.sub(r"\b(the (?:\w+ )?(?:bolt|nut|washer)), (the (?:\w+ )?(?:bolt|nut|washer)),? and ", r"\1 and \2 and ", t)
    t = re.sub(r"(?:[,;]| and| but)? (?:ignore|don't touch|do not touch|don't move|do not move|without touching|without moving)\b[^;]*", " ", t)
    t = re.sub(r"\s*,\s*not the [^,;]*?\s*,", " ", t)
    t = re.sub(r",? (?:but )?not the [^,;]*?(?=\s*[,;]|\s*$)", " ", t)
    t = _ellipsis(t)
    t = re.sub(r"\s*([,;:])\s*", r" \1 ", t)
    t = re.sub(r"(\w)'s\b", r"\1 's", t)
    return " " + re.sub(r"\s+", " ", t).strip() + " "

def _ellipsis(t):
    def dest(m):
        prev = re.findall(r"\b(tray|hole|pocket|seat|fixture)s?\b", t[:m.start()])
        return f" put {m.group(1)} " + ("in the tray" if prev and prev[-1] == "tray" else "in its seat")
    t = re.sub(r"\bdo the same (?:with|for) (the [\w-]+(?: (?:bolt|nut|washer|one))?)", dest, t)
    return re.sub(r"(?:,\s*)?(?:\band )?\b(the [\w-]+(?: (?:bolt|nut|washer|one))?) (?:as well|too)\b", dest, t)

POS_RE = re.compile(r" (?:that is |which is |the one )?(nearer|nearest|closer|closest|farther|farthest|further|furthest)"
                    r"(?: (?:away )?(?:from|to))? the (tray|robot(?: base)?|base|fixture|bolt|nut|washer) ")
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
    DET = {"the", "a", "an", "that", "this", "same", "its", "their", "both", "all", "three", "two", "other", "each", "every"}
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
            elif w == "middle":  # engine phrasings have no "middle" position (only nearer the tray/robot): a size rank
                if head_kind in ("bolt", "nut", "washer"): d["rank"] = "middle"
                else: d["pos"] = "middle"
            elif w.startswith("@pos="): d["pos"] = w[5:]
            elif w.startswith("@st="): d["state"] = w[4:]
            elif w in ("same", "that", "this"): d["coref"] = True
            elif w in ("other", "remaining"): d["other"] = True
            elif w in NUMW: d["num"] = NUMW[w] or d.get("num", 0)
            elif w in ("own", "matching", "its", "their"): d["own"] = True
    while i < len(toks):
        w = toks[i]
        is_seat = w in SEATW and not (w == "tray" and i + 1 < len(toks) and toks[i + 1] == "floor") and \
            not (SEATW[w] == "seat" and w != "fixture" and not (out and out[-1] in SEAT_DET))
        is_part = w in KINDW or w in ("it", "one", "them") or (re.fullmatch(r"m\d\d", w) and (i + 1 == len(toks) or toks[i + 1] not in KINDW and toks[i + 1] not in SEATW and toks[i + 1] != "one"))
        if not (is_seat or is_part):
            out.append(w); i += 1; continue
        # collect pre-modifiers backwards from out
        j = len(out)
        while j > 0 and (out[j-1] in RANKW or out[j-1] in DET or re.fullmatch(r"m\d\d|\d+mm|@.*", out[j-1]) or out[j-1] in
                         ("standing", "upright", "leaning", "lying", "middle", "own", "matching", "same", "other", "remaining")):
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
                d["pos"] = {"near_robot": "near_robot", "far_robot": "far_robot", "middle": "middle", "left": "left", "right": "right"}.get(post[0][5:]); i += 1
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
        if w in PLURAL and "num" not in d: d["num"] = 0
        out.append(add(d).strip())
    return out, refs

def chunk_tokens(toks):
    return chunk(" " + " ".join(toks) + " ")

def _clean(d):
    if d is None: return None
    return {k: d[k] for k in ("kind", "size", "rank", "pos", "state", "quant") if d.get(k)}

BOUND = {",", ";", "then", "and", "finally", "next", "afterwards", "before", "after", "once", "first", "while"}

HEADER = re.compile(r"^\s*(?:sort|clear|tidy|organi[sz]e|arrange)\b[^:.]*:\s*", re.I)

def parse(text):
    text = HEADER.sub("", text)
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
    for i in range(len(frs) - 2, -1, -1):   # right to left so "§0 and §1 and §2 in §3" chains the seat back
        a, b = frs[i], frs[i + 1]
        bverb = b["toks"][0] if b["toks"] else ""
        if a["part"] and not a["seat"] and b["seat"] and b["toks"] and b["toks"][0].startswith("§") and \
                not any(w in ("onto", "on", "over", "around", "through") for w in a["toks"]) and \
                not refs[int(b["toks"][0][1:])].get("pron") and a["toks"][0] not in PICKUP:
            seat_w = [w for w in b["toks"] if w.startswith("§") and refs[int(w[1:])]["seat"]]
            a["toks"] = a["toks"] + ["in"] + seat_w[:1]; a["seat"] = True; a["shared"] = True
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
            d["kind"] = kinds_seen[-1] if kinds_seen else (None if d.get("size") else "bolt")
        if d.get("other") and d.get("kind"):  # "the other/remaining bolt": the complement of the last one described
            FLIP = {"smallest": "largest", "largest": "smallest", "left": "right", "right": "left"}
            for mnt in reversed(mentions):
                if mnt.get("kind") == d["kind"]:
                    if mnt.get("rank") in FLIP: return Ref(kind=d["kind"], rank=FLIP[mnt["rank"]])
                    p = mnt.get("pos") or ""
                    if p in FLIP: return Ref(kind=d["kind"], pos=FLIP[p])
                    if p.startswith(("near_", "far_")): return Ref(kind=d["kind"], pos=("far_" if p.startswith("near_") else "near_") + p.split("_", 1)[1])
                    break
            return Ref(kind=d["kind"])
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
                r = Ref(r); r["kind"] = "part"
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
            if f[0] in ("seat", "seating", "insert", "inserting", "fit", "fitting") and subj.get("kind") in ("bolt", "nut", "part", None):
                seat = Ref(kind="seat", seat=True)
            elif goals and fr["marks"] == [] and goals[-1].get("seat"):
                seat = goals[-1]["seat_ref"]
            else:
                continue
        expanded = []
        for s in subjects:
            n = s.get("num")
            if n == 0 and s.get("kind"):
                expanded.append(Ref(kind=s["kind"], quant="all", **{k: s[k] for k in ("size", "state") if s.get(k)}))
            elif n is not None and s.get("kind"):
                ranks = {None: ["smallest", "largest"], "smallest": ["smallest", "second_smallest"], "largest": ["largest", "second_largest"]}.get(s.get("rank"), ["smallest", "largest"]) \
                    if n == 2 else ["smallest", "middle", "largest"]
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
            elif target_part is not None and s.get("kind") == "washer" and target_part.get("kind") in ("bolt", "part") and seat is None:
                g["on"] = Ref(target_part, kind="bolt")
            elif target_part is not None and seat is None:
                g["seat"] = {"kind": "tray"} if False else None
            if pose and g.get("seat", {}) and g["seat"].get("kind") == "tray" and s.get("kind") in ("bolt", "part", None):
                g["pose"] = "standing"
            goals.append(g)
    # pose hints, implicit washer goals, ordering marks
    final = []
    for g in goals:
        if g.get("pose_hint") and g.get("seat", {}) and g["seat"]["kind"] == "tray" and g["part"].get("kind") in ("bolt", "part", None):
            g["pose"] = "standing"
        if g["part"].get("kind") in (None, "part") and g.get("on"):
            g["part"] = Ref(g["part"], kind="bolt" if g["on"].get("kind") == "washer" else "washer")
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
        goal = {"part": _clean(g["part"]) or {"kind": "part"}}
        if g.get("seat"): goal["seat"] = {k: v for k, v in g["seat"].items() if v}
        sk = goal.get("seat", {}).get("kind")
        if goal["part"].get("kind") in (None, "part"):
            k = "part"
            if sk == "hole": k = "washer" if goal["part"].get("size") == "M33" else "bolt"
            elif sk == "hex_pocket": k = "nut"
            elif g.get("pose") or (g.get("on") and sk): k = "bolt"
            elif g.get("on"): k = "washer"
            goal["part"] = {"kind": k, **{x: v for x, v in goal["part"].items() if x != "kind"}}
        if sk == "seat" and goal["part"]["kind"] in ("bolt", "nut"):
            goal["seat"]["kind"] = "hole" if goal["part"]["kind"] == "bolt" else "hex_pocket"
        if g.get("on"): goal["on"] = _clean(g["on"])
        if g.get("pose"): goal["pose"] = "standing"
        if goal.get("seat") or goal.get("on"):
            spec["goals"].append(goal)
    return canonical(spec)
