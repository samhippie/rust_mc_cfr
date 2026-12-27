"""Topic 89, part 2: the measures for gates 2 and 3 (C:/Users/Sam/.venvs/t29-torch). Reads kept weights and policies alone, no error of a player

    python t89_gates.py try                  on F18's stored S-l0 and KS-l0, against the critic's numbers (research_topics_13/critic-scripts/c1_credit.txt), with two checks of the counting
    python t89_gates.py parts PASS STEM ...  the two measures for parts of topic 89, part 2, as lines of JSON (PASS 300 or 1000)

All in payoffs with a range of 2, with the latest weights, for the player's own play on both sides, added up over every end of the game: no luck in it.
GATE 2, how far the credit is off. For every real choice and legal move: credit expected at the arm's lambda with the stored guesses, less the guess at the place = what training writes down on average; from it the true worth of the move
less that of the place; from the difference the part that all moves of the place share (its mean over the moves as they are played). Root mean square, each move weighted by the visits to its place: `played` moves chosen with 10 to 50%,
`rare` under 1%, `all`. `spread`: the same after taking off the class's own mean, too, which is how the critic counts. `misjudged`: all moves weighted by how often they are really played, the critic's as well.
GATE 3, how far the guesses are off. Root mean square of guess less worth over the own places that directly follow a real choice, empty ones included, weighted by visits; by round and in all. `first`: the guesses that only empty moves
are credited by (first choices of rounds 2 and 3), which matter for the value's targets alone.
"""

import json
import sys

sys.dont_write_bytecode = True
BIN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t89/part2/bin"
sys.path.insert(0, BIN)
import t89_part2_core as K
import b12_f18_learn as R

L, N, V, torch = R.L, R.N, R.V, R.torch
D = torch.float64


class Ends:
    """The game's ends seen by both seats: rows are ends for seat 0, then for seat 1; columns a seat's own moves in order"""

    def __init__(self, path):
        self.game = g = L.Game(str(path))
        self.none, self.K = g.NI * g.A, g.slots.shape[1]
        self.pay, self.chance = torch.cat([g.value, -g.value]), torch.cat([g.chance, g.chance])
        assert g.value.dtype == D and abs((g.value.max() - g.value.min()).item() - 2) < 1e-12
        self.choice = g.legal.sum(1) > 1
        before = torch.tensor(json.load(open(path))["before"])
        self.after_choice = (before >= 0) & self.choice[(before // g.A).clamp_min(0)]
        self.start = before < 0
        rounds = g.inputs[:, 1:4 if g.inputs.shape[1] == 40 else 3]
        assert (rounds.sum(1) == 1).all()
        self.round = rounds.argmax(1)

    def count(self, q, guess, lam):
        """-> by slot: expected aim of a move (what it is credited with before the place's own guess is taken off); by place: how often a game comes by"""
        g, none = self.game, self.none
        y = torch.cat([torch.where(g.legal, q, 0).flatten(), torch.ones(1, dtype=D)])[g.slots]      # chance of every own move
        own = y.prod(1)
        others = self.chance * torch.cat([own[g.L:], own[:g.L]])
        v = torch.cat([guess, torch.zeros(1, dtype=D)])[g.infosets]
        aim, later, num, den, visits = self.pay, torch.ones_like(own), torch.zeros(none + 1, dtype=D), torch.zeros(none + 1, dtype=D), torch.zeros(g.NI + 1, dtype=D)
        for k in reversed(range(self.K)):                                   # `aim`: what the move before this place is credited with; `later`: chance of the own moves after this one
            num.index_add_(0, g.slots[:, k], others * later * aim)
            den.index_add_(0, g.slots[:, k], others * later)
            visits.index_add_(0, g.infosets[:, k], others * own)
            aim, later = torch.where(g.valid[:, k], (1 - lam) * v[:, k] + lam * aim, aim), later * y[:, k]
        return torch.where(den > 0, num / den, 0)[:-1].view(g.NI, g.A), visits[:-1], (den[:-1] > 0).view(g.NI, g.A)


def rms(e, w):
    return ((w * e * e).sum() / w.sum()).sqrt().item()


def gates(ends, q, guess, lam):
    g = ends.game
    q = q / q.sum(1, keepdim=True)
    credit, visits, seen = ends.count(q, guess, lam)
    truth, _, _ = ends.count(q, guess, 1.0)                                 # with lambda 1 every aim is the result
    off = torch.where(g.legal, (credit - guess[:, None]) - (truth - (q * truth).sum(1, keepdim=True)), 0)
    off = off - (q * off).sum(1, keepdim=True)
    w = torch.where(g.legal & seen & ends.choice[:, None], visits[:, None], 0)
    out = {}
    for name, here in (("played", (q >= 0.1) & (q <= 0.5)), ("rare", q < 0.01), ("all", q >= 0), ("under_0.5%", q < 0.005)):
        u = w * here
        mean = (u * off).sum() / u.sum()
        out[name] = dict(off=rms(off, u), spread=rms(off - mean, u), moves=int((u > 0).sum()))
    out["misjudged"] = rms(off, w * q)
    miss, worth = guess - (q * truth).sum(1), {}
    for name, here in [("all", ends.after_choice)] + [(f"round_{r + 1}", ends.after_choice & (ends.round == r)) for r in range(int(ends.round.max()) + 1)] + [("first", ~ends.after_choice & ~ends.start)]:
        worth[name] = rms(miss, visits * here) if here.any() else None
    out["guesses"] = worth
    return out, truth, visits


def guess_of(stem, ends, t):
    """The value output of the latest weights after pass t -> runs x places"""
    w = torch.load(f"{stem}.pt")["at"][t]["weights"]
    h = ends.game.inputs
    for k in range(3):
        h = torch.matmul(h, w[k]) + w[3 + k]
        h = torch.nn.functional.gelu(h) if k < 2 else h
    logits = torch.where(ends.game.legal, h[..., :-1], L.MASKED)
    return h[..., -1].double(), torch.log_softmax(logits, 2).double().exp()


def of_part(stem, ends, t, lam):
    m, plays = json.load(open(f"{stem}.json")), V.policies(str(stem))
    guess, again = guess_of(stem, ends, t)
    seeds = list(dict.fromkeys(s for w, s, _ in m["index"] if w == "net"))
    for r, s in enumerate(seeds):
        q = plays["net", s, t]
        assert (again[r] - q).abs().max() < 1e-6, "the weights don't give the kept play"
        yield s, q, guess[r], gates(ends, q, guess[r], lam)


def slowly(path, q, guess, lam, slots):
    """The expected aim of some moves, end by end in plain Python"""
    g, q, guess, sums = json.load(open(path)), q.flatten().tolist(), guess.tolist(), {s: [0.0, 0.0] for s in slots}
    A = g["actions"]
    for c, v, own in zip(g["chance"], g["value"], g["own"]):
        for p in (0, 1):
            for k, s in enumerate(own[p]):
                if s in sums:
                    w = c
                    for z in own[1 - p] + own[p][k + 1:]:
                        w *= q[z]
                    rest, x, trust = own[p][k + 1:], 0.0, 1.0
                    for z in rest:                                          # (1 - lambda) of the trust that is left goes to each next guess, the rest to the result
                        x, trust = x + trust * (1 - lam) * guess[z // A], trust * lam
                    x += trust * v * (1 - 2 * p)
                    sums[s][0] += w * x
                    sums[s][1] += w
    return {s: a / b for s, (a, b) in sums.items()}


def try_():
    critic = {"S-l0": (0.054, 0.179, 0.0244), "KS-l0": (0.031, 0.142, 0.0149)}
    got, checks = {a: [] for a in critic}, []
    for bet in K.F.BETS:
        path = K.F18 / "games" / f"thin_{bet.replace('-', '_')}.json"
        ends = Ends(path)
        for arm in critic:
            for s, q, guess, (x, truth, visits) in of_part(K.F18 / "parts" / K.F.name(bet, arm), ends, 1000, 0.0):
                got[arm].append(x)
                if s == 1 and bet == "1-4":
                    q = q / q.sum(1, keepdim=True)
                    theirs = sum(torch.where((ends.game.player == p)[:, None], N.values(ends.game, q, p)[0], 0) for p in (0, 1))
                    checks.append(("true worth of a move against the trainer's own `values`", (theirs - truth)[ends.game.legal].abs().max().item()))
                    slots = [i * 3 + a for i in range(3, ends.game.NI, 1207) for a in range(3) if ends.game.legal[i, a]]
                    for lam in (0.0, 0.95):
                        fast = ends.count(q, guess, lam)[0].flatten()
                        checks.append((f"expected credit of {len(slots)} moves at lambda {lam:g} against plain Python", max(abs(fast[i].item() - y) for i, y in slowly(path, q, guess, lam, slots).items())))
    mean = lambda arm, f: sum(map(f, got[arm])) / len(got[arm])             # noqa: E731
    ok = all(x < 1e-9 for _, x in checks)
    for arm, (played, rare, misjudged) in critic.items():
        mine = [mean(arm, f) for f in (lambda x: x["played"]["spread"], lambda x: x["under_0.5%"]["spread"], lambda x: x["misjudged"])]
        same = abs(mine[0] - played) <= 0.00051 and abs(mine[1] - rare) <= 0.00051 and abs(mine[2] - misjudged) <= 0.000051
        ok = ok and same and len(got[arm]) == 12
        print(f"{'ok  ' if same else 'FAIL'} {arm}, 12 runs, the critic's way: played {mine[0]:.4f} ({played}), under 0.5% {mine[1]:.4f} ({rare}), misjudged {mine[2]:.4f} ({misjudged}). The gate's way (the class's mean left in): "
              f"played {mean(arm, lambda x: x['played']['off']):.4f}, under 1% {mean(arm, lambda x: x['rare']['off']):.4f}, all moves {mean(arm, lambda x: x['all']['off']):.4f}; guesses off after a choice {mean(arm, lambda x: x['guesses']['all']):.4f}")
    for what, x in checks:
        print(f"{'ok  ' if x < 1e-9 else 'FAIL'} {what}: off by at most {x:.0e}")
    return ok


def parts(t, *stems):
    ends = {}
    for stem in stems:
        m = json.load(open(f"{stem}.json"))
        ends = ends if m["file"] in ends else {m["file"]: Ends(m["file"])}
        for s, _, _, (x, _, _) in of_part(stem, ends[m["file"]], int(t), m["lambda"]):
            print(json.dumps(dict(part=stem.replace("\\", "/").split("/")[-1], seed=s, t=int(t), lam=m["lambda"], lambda_value=m["lambda_value"]) | x), flush=True)
    return True


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    sys.exit(not dict([("try", try_), ("parts", parts)])[what](*rest))
