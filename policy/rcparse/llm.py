"""Small instruction-tuned LLM + grammar-constrained greedy decoding (pure transformers, no extra deps)."""
import copy, json, os, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from .grammar import Matcher

SYSTEM = """You convert robot instructions into JSON goals. Parts: bolt, nut, washer. Seats: tray, hole, hex_pocket.
Output {"goals":[goal,...],"ordered":bool}; goals in the order they should be done; ordered=true only if the instruction states a sequence (then, first, before, after, once, finally, in that order).
goal = {"part":PART,"seat":SEAT,"on":PART,"pose":"standing"}; omit keys that do not apply.
- part in tray: {"part":P,"seat":{"kind":"tray"}}; bolt standing on its head in the tray: add "pose":"standing" (only for bolts in the tray).
- bolt in its hole / nut in its hex pocket: seat {"kind":"hole"} / {"kind":"hex_pocket"} (no qualifier = the part's own matching seat).
- washer over a hole: {"part":{"kind":"washer"},"seat":{"kind":"hole",...qualifier}}.
- bolt through the washer into a hole: two goals, the washer over the hole and {"part":BOLT,"seat":{"kind":"hole"},"on":{"kind":"washer"}}.
- washer onto a standing bolt: {"part":{"kind":"washer"},"on":BOLT} with no seat.
PART = {"kind":bolt|nut|washer|part,"size":M12..M36,"rank":smallest|largest|middle|second_smallest|second_largest,"pos":near_tray|far_tray|near_robot|far_robot|near_fixture|far_fixture|left|right|middle|near_bolt|far_bolt|near_nut|far_nut|near_washer|far_washer,"state":standing|lying|leaning|on_edge,"quant":all}
SEAT = {"kind":tray|hole|hex_pocket|seat,"for":PART (the seat matching another part),"size":M16..M36,"rank":smallest|largest|middle|second_smallest|second_largest,"pos":middle|near_robot|far_robot|left|right}
kind "part" = the kind is not stated ("the M24 one"); seat "seat" = that part's own fixture seat ("its place in the fixture"); a stated bolt/nut going "into the fixture" uses hole/hex_pocket. quant "all" = every such part ("all the nuts", "each bolt"). Ignore parts the instruction says to leave alone.
Sizes: smaller/shorter -> rank smallest, larger/longer/bigger -> largest. Bolt lengths 50/70/100 mm = M16/M24/M30; holes 20/28/35 mm = M16/M24/M30; hex pockets 41/51/60 mm = M24/M30/M36.
"state" describes how a part is lying now (the standing bolt, the leaning bolt). Pronouns (it, that bolt) repeat the referred part's description. "both bolts" = two goals (smallest, largest)."""

FEWSHOT = [
    ("Carry the nut over to the tray.", '{"goals":[{"part":{"kind":"nut"},"seat":{"kind":"tray"}}],"ordered":false}'),
    ("Insert the longer bolt into the hole that matches its size.", '{"goals":[{"part":{"kind":"bolt","rank":"largest"},"seat":{"kind":"hole"}}],"ordered":false}'),
    ("Seat the M30 nut in its hex pocket, then put the bolt farther from the robot in the tray.", '{"goals":[{"part":{"kind":"nut","size":"M30"},"seat":{"kind":"hex_pocket"}},{"part":{"kind":"bolt","pos":"far_robot"},"seat":{"kind":"tray"}}],"ordered":true}'),
    ("Stand the smaller bolt on its head in the tray.", '{"goals":[{"part":{"kind":"bolt","rank":"smallest"},"seat":{"kind":"tray"},"pose":"standing"}],"ordered":false}'),
    ("Move the standing bolt into the tray.", '{"goals":[{"part":{"kind":"bolt","state":"standing"},"seat":{"kind":"tray"}}],"ordered":false}'),
    ("Lay the washer over the hole that fits the smaller bolt.", '{"goals":[{"part":{"kind":"washer"},"seat":{"kind":"hole","for":{"kind":"bolt","rank":"smallest"}}}],"ordered":false}'),
    ("Put the washer over the M30 hole, then slide the M30 bolt through it into the hole.", '{"goals":[{"part":{"kind":"washer"},"seat":{"kind":"hole","size":"M30"}},{"part":{"kind":"bolt","size":"M30"},"seat":{"kind":"hole"},"on":{"kind":"washer"}}],"ordered":true}'),
    ("Lower the washer onto the bolt that is standing on its head.", '{"goals":[{"part":{"kind":"washer"},"on":{"kind":"bolt","state":"standing"}}],"ordered":false}'),
    ("After seating the nut in the middle hex pocket, put the leaning bolt in the tray.", '{"goals":[{"part":{"kind":"nut"},"seat":{"kind":"hex_pocket","pos":"middle"}},{"part":{"kind":"bolt","state":"leaning"},"seat":{"kind":"tray"}}],"ordered":true}'),
]

class LLMParser:
    def __init__(self, path, device=None, dtype=None, topk=48, cache_prefix=True):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = dtype or (torch.bfloat16 if self.device == "cuda" else torch.float32)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(self.device).eval()
        self.m = Matcher(); self.topk = topk
        self.strs = [self.tok.decode([i]) for i in range(len(self.tok))]
        special = set(self.tok.all_special_ids)
        self.strs = ["" if i in special else s for i, s in enumerate(self.strs)]
        n_out = self.model.get_output_embeddings().weight.shape[0]
        self.strs += [""] * max(0, n_out - len(self.strs))
        msgs = [{"role": "system", "content": SYSTEM}]
        for u, a in FEWSHOT:
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        self.msgs = msgs
        kw = {"enable_thinking": False}
        probe = self.tok.apply_chat_template(msgs + [{"role": "user", "content": "XQXQ"}], tokenize=False, add_generation_prompt=True, **kw)
        self.prefix_text, self.suffix_tmpl = probe.split("XQXQ")
        self.prefix_ids = self.tok(self.prefix_text, add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)
        self.cache = None
        if cache_prefix:
            with torch.no_grad():
                out = self.model(self.prefix_ids, use_cache=True)
            self.cache = out.past_key_values

    @torch.no_grad()
    def generate(self, text, max_steps=400):
        ids = self.tok(text + self.suffix_tmpl, add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)
        if self.cache is not None:
            cache = copy.deepcopy(self.cache)
        else:
            cache = None; ids = torch.cat([self.prefix_ids, ids], 1)
        states = self.m.init(); out = ""; forwards = 0
        out_ids = self.model(ids, past_key_values=cache, use_cache=True); forwards += 1
        cache = out_ids.past_key_values; logits = out_ids.logits[0, -1]
        while not self.m.done(states) and forwards < max_steps:
            forced, st2 = self.m.forced(states) if not out else ("", None)
            if forced:
                fids = self.tok(forced, add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)
                out += forced; states = st2
                if self.m.done(states): break
                o = self.model(fids, past_key_values=cache, use_cache=True); forwards += 1
                cache = o.past_key_values; logits = o.logits[0, -1]; continue
            order = torch.topk(logits.float(), self.topk).indices.tolist()
            pick = None
            for tid in order:
                s = self.strs[tid]
                if s and (ns := self.m.step(states, s)) is not None:
                    pick, nstates = tid, ns; break
            if pick is None:
                for tid in torch.argsort(logits.float(), descending=True).tolist():
                    s = self.strs[tid]
                    if s and (ns := self.m.step(states, s)) is not None:
                        pick, nstates = tid, ns; break
            out += self.strs[pick]; states = nstates
            if self.m.done(states): break
            o = self.model(torch.tensor([[pick]], device=self.device), past_key_values=cache, use_cache=True); forwards += 1
            cache = o.past_key_values; logits = o.logits[0, -1]
        return out, forwards

    def parse(self, text):
        out, _ = self.generate(text)
        try:
            return json.loads(out)
        except Exception:
            return None
