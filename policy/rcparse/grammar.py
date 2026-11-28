"""Character NFA for the goal-spec JSON (compact, fixed key order, optional keys omitted)."""
from .schema import PART_KINDS, QUANTS, SIZES, RANKS, PART_POS, STATES, SEAT_KINDS, SEAT_POS

class NFA:
    def __init__(self):
        self.eps, self.tr = [], []
    def new(self):
        self.eps.append([]); self.tr.append({}); return len(self.eps) - 1
    def build(self, node, a, b):
        op = node[0]
        if op == "lit":
            cur = a
            for ch in node[1]:
                n = self.new(); self.tr[cur].setdefault(ch, []).append(n); cur = n
            self.eps[cur].append(b)
        elif op == "seq":
            cur = a
            for x in node[1]:
                n = self.new(); self.build(x, cur, n); cur = n
            self.eps[cur].append(b)
        elif op == "alt":
            for x in node[1]:
                self.build(x, a, b)
        elif op == "opt":
            self.eps[a].append(b); self.build(node[1], a, b)

def lit(s): return ("lit", s)
def seq(*x): return ("seq", list(x))
def alt(*x): return ("alt", list(x))
def opt(x): return ("opt", x)
def enum(vals): return alt(*[lit(f'"{v}"') for v in vals])
def field(name, val): return opt(seq(lit(f',"{name}":'), val))

PART = seq(lit('{"kind":'), enum(PART_KINDS), field("size", enum(SIZES)), field("rank", enum(RANKS)),
           field("pos", enum(PART_POS)), field("state", enum(STATES)), field("quant", enum(QUANTS)), lit("}"))
SEAT = seq(lit('{"kind":'), enum(SEAT_KINDS), field("for", PART), field("size", enum(SIZES)), field("rank", enum(RANKS)),
           field("pos", enum(SEAT_POS)), lit("}"))
GOAL = seq(lit('{"part":'), PART, field("seat", SEAT), field("on", PART), field("pose", enum(["standing"])), lit("}"))
SPEC = seq(lit('{"goals":['), GOAL, opt(seq(lit(","), GOAL, opt(seq(lit(","), GOAL, opt(seq(lit(","), GOAL)))))),
           lit('],"ordered":'), alt(lit("true"), lit("false")), lit("}"))

class Matcher:
    def __init__(self, node=SPEC):
        self.n = NFA(); self.start = self.n.new(); self.final = self.n.new(); self.n.build(node, self.start, self.final)
        self._cl = {}
    def closure(self, states):
        stack, seen = list(states), set(states)
        while stack:
            s = stack.pop()
            for t in self.n.eps[s]:
                if t not in seen: seen.add(t); stack.append(t)
        return frozenset(seen)
    def init(self):
        return self.closure([self.start])
    def step(self, states, text):
        for ch in text:
            nxt = []
            for s in states:
                nxt += self.n.tr[s].get(ch, [])
            if not nxt: return None
            key = frozenset(nxt)
            if key not in self._cl: self._cl[key] = self.closure(key)
            states = self._cl[key]
        return states
    def done(self, states):
        return self.final in states
    def next_chars(self, states):
        return {ch for s in states for ch in self.n.tr[s]}
    def forced(self, states):
        out = ""
        while not self.done(states):
            nc = self.next_chars(states)
            if len(nc) != 1: break
            ch = nc.pop(); out += ch; states = self.step(states, ch)
        return out, states
