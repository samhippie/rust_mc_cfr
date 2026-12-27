"""Topic 94: the measures for the gates (C:/Users/Sam/.venvs/t29-torch). Reads kept weights and policies alone, no error of a player. Stands on t89_gates.py (`Ends`, `of_part`, `gates`)

    python t94_gates.py try                 on topic 89's stored players: the counts against plain Python with every toss written out, and the prices with a coin of 0.6 beside the coordinator's sampled ones
    python t94_gates.py parts STEM ...      parts of one game: a line of JSON for each part, pass (300, 995, 1000) and seed

All in payoffs with a range of 2, latest weights, the player's own play on both sides, added up over every end of the game: no luck in it. The coin's tosses are independent and fair, so what they add to a square is SIZE^2 x the sum of their squared weights.
price      variance of the credit at the real choices (places with two legal moves; empty places left out), every choice and move weighted by how often a game of this play brings it: aim of the move at that lambda with the stored guesses less the guess at the place,
           which is what the trainer writes down. `var` by lambda with the coin, `price` the ratios of two lambdas on this same player; `var_bare`, `price_bare` without a coin. `within`: the same after taking off the mean of each place and move, so luck alone
           L0's player answers for 0.6 over 0, L75's for 0.95 over 0.75; both are given for every player
scatter    root mean square of one result (lambda 1, the tosses still to come in it) round the true worth of the place it is seen from, over the real choices, weighted alike; `scatter_bare` without a coin
guesses    t89_gates.py's: root mean square of guess less worth over the own places that directly follow a real choice, empty ones included; by round, and `first`. The coin changes no worth
credit_off t89_gates.py's `played`: how far the credit at the part's own lambda is off for moves chosen with 10 to 50%
"""

import json
import sys

sys.dont_write_bytecode = True
import t89_gates as Q

K, L, torch, D = Q.K, Q.L, Q.torch, Q.D
SIZE, LAMBDAS, PAIRS, PASSES = 0.6, (0.0, 0.6, 0.75, 0.95, 1.0), (("0.6", "0"), ("0.95", "0.75"), ("0.95", "0")), (300, 995, 1000)


def spreads(ends, q, guess, lam, truth):
    """-> (mean square less squared mean, the same place by place and move by move, the coin's part of a square for SIZE 1, the square round the worth of the place, visits of real choices)"""
    g = ends.game
    chance = torch.cat([torch.where(g.legal, q, 0).flatten(), torch.ones(1, dtype=D)])[g.slots]
    own = chance.prod(1)
    come = ends.chance * own * torch.cat([own[g.L:], own[:g.L]])            # how often this end comes, for either seat's row
    v, worth = (torch.cat([x, torch.zeros(1, dtype=D)])[g.infosets] for x in (guess, (q * truth).sum(1)))
    choice = torch.cat([ends.choice, torch.zeros(1, dtype=torch.bool)])[g.infosets]
    empty = g.valid & ~choice
    aim, tosses = ends.pay, torch.zeros_like(own)                           # tosses: sum of the squared weights they have in `aim`
    n = ends.none + 1
    sums = torch.zeros(3, n, dtype=D)
    luck = far = 0.0
    for k in reversed(range(ends.K)):
        tosses = tosses + empty[:, k]                                       # paid at this place, before its guess is taken off
        w, x = come * choice[:, k], aim - v[:, k]
        for s, y in zip(sums, (w, w * x, w * x * x)):
            s.index_add_(0, g.slots[:, k], y)
        luck += (w * tosses).sum()
        far += (w * (aim - worth[:, k]) ** 2).sum()
        aim, tosses = torch.where(g.valid[:, k], (1 - lam) * v[:, k] + lam * aim, aim), torch.where(g.valid[:, k], lam * lam * tosses, tosses)
    n, one, two = sums
    all_ = n.sum()
    return (two.sum() / all_ - (one.sum() / all_) ** 2).item(), ((two - one * one / n.clamp_min(1e-300)).sum() / all_).item(), (luck / all_).item(), (far / all_).item(), all_.item()


def measured(ends, q, guess, lam):
    """The three measures for one play and its guesses"""
    q = q / q.sum(1, keepdim=True)
    old, truth, _ = Q.gates(ends, q, guess, lam)
    at = {f"{x:g}": spreads(ends, q, guess, x, truth) for x in LAMBDAS}
    out = dict(var={k: a + SIZE ** 2 * c for k, (a, _, c, _, _) in at.items()}, var_bare={k: x[0] for k, x in at.items()}, within={k: b + SIZE ** 2 * c for k, (_, b, c, _, _) in at.items()}, within_bare={k: x[1] for k, x in at.items()})
    out |= {f"price{e}": {f"{a}/{b}": out[f"var{e}"][a] / out[f"var{e}"][b] for a, b in PAIRS} for e in ("", "_bare")} | {f"price_within{e}": {f"{a}/{b}": out[f"within{e}"][a] / out[f"within{e}"][b] for a, b in PAIRS} for e in ("", "_bare")}
    _, _, c, far, _ = at["1"]
    return out | dict(scatter=(far + SIZE ** 2 * c) ** 0.5, scatter_bare=far ** 0.5, guesses=old["guesses"], credit_off=old["played"]["off"])


def parts(*stems):
    ends = {}
    for stem in stems:
        m = json.load(open(f"{stem}.json"))
        ends = ends if m["file"] in ends else {m["file"]: Q.Ends(m["file"])}
        for t in PASSES:
            for s, q, guess, _ in Q.of_part(stem, ends[m["file"]], t, m["lambda"]):
                print(json.dumps(dict(part=stem.replace("\\", "/").split("/")[-1], arm=m["arm"], seed=s, t=t, lam=m["lambda"], coin=m["coin"]) | measured(ends[m["file"]], q, guess, m["lambda"])), flush=True)
    return True


def slowly(path, q, guess, lam):
    """Every end, seat, choice and all four throws of two tosses, written out in plain Python -> variance of the credit, scatter of a result round the worth of the place"""
    g, q, guess = json.load(open(path)), q.flatten().tolist(), guess.tolist()
    A, real = g["actions"], [len(x) > 1 for x in g["legal"]]
    n = one = two = 0.0
    seen, worth = [], {}
    for c, v, own in zip(g["chance"], g["value"], g["own"]):
        for z in own[0] + own[1]:
            c *= q[z]
        if not c:
            continue
        for side, way in zip((1, -1), own):
            way = [z // A for z in way]
            for a in (SIZE, -SIZE):
                for b in (SIZE, -SIZE):
                    pay, throws = [], [a, b]
                    for p in way:
                        pay.append(0.0 if real[p] else side * throws.pop(0))
                    pay[-1] += side * v
                    for k, p in enumerate(way):
                        if not real[p]:
                            continue
                        aim, trust = 0.0, 1.0                               # what is paid here and later, (1 - lambda) of the trust left to each next guess
                        for j in range(k, len(way)):
                            aim += trust * pay[j]
                            if j + 1 < len(way):
                                aim += trust * (1 - lam) * guess[way[j + 1]]
                                trust *= lam
                        x, w, result = aim - guess[p], c / 4, sum(pay[k:])
                        n += w; one += w * x; two += w * x * x
                        seen.append((p, w, result))
                        z = worth.setdefault(p, [0.0, 0.0])
                        z[0] += w * result; z[1] += w
    return two / n - (one / n) ** 2, (sum(w * (r - worth[p][0] / worth[p][1]) ** 2 for p, w, r in seen) / n) ** 0.5


def try_():
    rows, ok = [], True
    top = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t89/parts2/"
    for bet in ("1_1_1", "2_3_4"):
        ends = Q.Ends(f"F:/claude-hdd-scratch/rust_mc_cfr-lab/t89/part2/games/T_{bet}.json")
        for arm in ("P-short", "P-long", "A"):
            for t in (300, 1000):
                for s, q, guess, _ in Q.of_part(f"{top}T-{bet}-{arm}", ends, t, 0.0):
                    x = measured(ends, q, guess, 0.0)
                    rows.append((f"T-{bet}-{arm}", t, s, x))
                    if (bet, arm, t, s) == ("1_1_1", "P-short", 1000, 1):
                        off = 0.0
                        for lam in (0.0, 0.6, 0.95):
                            var, scatter = slowly(f"F:/claude-hdd-scratch/rust_mc_cfr-lab/t89/part2/games/T_{bet}.json", q / q.sum(1, keepdim=True), guess, lam)
                            off = max(off, abs(var - x["var"][f"{lam:g}"]), abs(scatter - x["scatter"]))
                        ok = ok and off < 1e-10
                        print(f"{'ok  ' if off < 1e-10 else 'FAIL'} against plain Python: T-{bet}-{arm}, pass {t}, seed {s}: variance of the credit at lambda 0, 0.6 and 0.95 and scatter of a result, every end with all four throws of two tosses, off by at most {off:.0e}")
    for name, t, s, x in rows:
        print(f"     {name} pass {t} seed {s}: 0.6 over 0 {x['price']['0.6/0']:.3f} (no coin {x['price_bare']['0.6/0']:.3f}), 0.95 over 0.75 {x['price']['0.95/0.75']:.3f} (no coin {x['price_bare']['0.95/0.75']:.3f}), scatter {x['scatter']:.3f} (no coin {x['scatter_bare']:.3f}), guesses off {x['guesses']['all']:.4f}")
    sampled = {("T-1_1_1-P-short", 300): (2.15, 1.42, 1.92, 1.86), ("T-2_3_4-P-short", 1000): (2.55, 1.41, 1.99, 1.91), ("T-2_3_4-A", 300): (2.56, 1.44, 1.90, 1.85)}      # t94_sum.py price BET ARM PASS: seed 1, 4,000 drawn games
    exact = {(name, t): (x["price"]["0.6/0"], x["price_bare"]["0.6/0"], x["price"]["0.95/0.75"], x["price_bare"]["0.95/0.75"]) for name, t, s, x in rows if s == 1 and (name, t) in sampled}
    far = max(abs(a / b - 1) for k, y in sampled.items() for a, b in zip(exact[k], y))
    ok = ok and far < 0.05
    print(f"{'ok  ' if far < 0.05 else 'FAIL'} beside the coordinator's sampled prices of the same three players, with and without a coin: at most {100 * far:.1f}% off")
    first, second, scatter = ([f(x) for _, _, _, x in rows] for f in (lambda x: x["price"]["0.6/0"], lambda x: x["price"]["0.95/0.75"], lambda x: x["scatter"]))
    print(f"     these {len(rows)} runs of topic 89, two bets: 0.6 over 0 {min(first):.2f} to {max(first):.2f}, 0.95 over 0.75 {min(second):.2f} to {max(second):.2f}, scatter {min(scatter):.2f} to {max(scatter):.2f}")
    return ok


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    sys.exit(not dict([("try", try_), ("parts", parts)])[what](*rest))
