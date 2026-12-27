"""Topic 96: the tests, all before any part. Started by t96_runs.py tests, one section at a time under the lock. Prints no result of a player. Everything on the old bet 1-2

    python t96_tests.py games      (cfr-lab) the files: the plain one against topic 64's stored one, number for number, and with a fee of 0; the fees against a count of the raises read from the places' inputs; zero-sum; one worth by hand
    python t96_tests.py marks      (cfr-lab) the tenth and its half against a count written separately
    python t96_tests.py short      (t29-torch, as the rest) three short first phases the other sections start from, 20 passes; no part starts from them
    python t96_tests.py zero       with 0% tries, Tries is Scattered bit for bit; with 20% it isn't, and the usual games of the first pass are the same
    python t96_tests.py tries      the extra push against its exact expectation; what every minibatch gets against the same added up by hand
    python t96_tests.py again      topic 64's stored run once more, and what of it a constant rate can repeat
    python t96_tests.py beside     two seeds side by side against each alone
    python t96_tests.py settings   every arm's settings; what the loss is given in arms without the share, with the table and with the share; the optimizer's steps replayed by hand
"""

import json
import math
import random
import struct
import sys

sys.dont_write_bytecode = True
BIN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t96/bin"
FAILED = []


def say(name, ok, text):
    FAILED.append(name) if not ok else None
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


# ---------------------------------------------------------------- the files


def view(g, K):
    """Every place by what its inputs say: (own card, public card or None, round, moves so far in both rounds). t64_games.cards, then the flags of the moves"""
    import t64_games as G
    R, look = K.RANKS, []
    longest = (len(g["inputs"][0]) - 3 - 2 * R - 2) // 4
    for x in g["inputs"]:
        own, seen, turn = G.cards(x[:-2], R)
        f = x[3 + 2 * R:3 + 2 * R + 4 * longest]
        look.append((own, seen, turn, tuple("".join("c" if f[2 * (r * longest + m)] else "r" if f[2 * (r * longest + m) + 1] else "" for m in range(longest)) for r in (0, 1))))
    return look


def games():
    import numpy as np
    import t96_core as K
    import t96_games as T
    import t64_games as G
    stored = T.read(K.OLDER / "games/thin_1_2.json")
    plain, m = T.read(K.plain("1-2")), T.read(K.marks("1-2"))
    same = lambda a, b: a.keys() == b.keys() and all(a[k] == b[k] for k in a)      # noqa: E731
    say("plain file", same(plain, stored), f"built anew: {len(plain['player']):,} places, {len(plain['value']):,} ends, every field as in topic 64's stored file, number for number")
    say("a fee of 0", all(same(T.changed(stored, T.pays(k, m, 0.0, 0.0)), stored) for k in K.KINDS), "the three files made with fee and gift 0 are the stored file, number for number")
    look = view(plain, K)
    place = {(own, seen if turn else None, moves[0], moves[1] if turn else None): i for i, (own, seen, turn, moves) in enumerate(look)}
    tenth, stake = set(m["tenth"]), {}
    rules = G.by_rules(K.RANKS, "1-2")

    def raises(key):
        """(seat, place) of every raise on the way, from the cards and the moves' letters alone; player 1 moves first in both rounds"""
        a, b, p, moves = key
        for r in (0, 1):
            for n, letter in enumerate(moves[r]):
                if letter == "r":
                    seat = n % 2
                    yield seat, place[(a, b)[seat], p if r else None, moves[0] if r else moves[0][:n], moves[1][:n] if r else None]
    draw = random.Random(96)
    for kind in K.KINDS:
        g = T.read(K.game("1-2", kind))
        others = all(g[k] == plain[k] for k in plain if k != "value") and g.keys() == plain.keys()
        found, most = G.ends(g | dict(inputs=[x[:-2] for x in g["inputs"]]), K.RANKS)
        off, seen_raises, twice, mixed = 0.0, 0, 0, 0
        for key, (chance, value) in found.items():
            two = [0.0, 0.0]                                                # both seats' payoffs, each added up on its own
            two[0] += rules[key][1]
            two[1] -= rules[key][1]
            way = list(raises(key))
            for seat, i in way:
                earns = 0.1 if kind == "all" or kind == "scattered" and i in tenth else -0.2
                two[seat] += earns
                two[1 - seat] -= earns
            off = max(off, abs(two[0] - value), abs(two[1] + value), abs(chance / rules[key][0] - 1))
            seen_raises, twice, mixed = seen_raises + len(way), twice + (len(way) == 2), mixed + (len({i in tenth for _, i in way}) == 2)
        say(f"fees, {kind}", others and most == 1 and len(found) == len(plain["value"]) and off < 1e-12,
            f"all {len(found):,} ends against the rules and the raises read from the places' inputs: both seats' payoffs off by {off:.0e} at most; {seen_raises:,} raises, {twice:,} ends with two" + (f", {mixed:,} of these with one in the tenth and one not" if kind == "scattered" else "")
            + f"; payoffs {min(g['value']):.2f} to {max(g['value']):.2f}; all other fields as in the plain file")
        if kind == "scattered":
            for e in draw.sample([k for k in found if "r" in "".join(k[3])], 12):
                way = list(raises(e))
                print(f"       cards {e[0]:2d} {e[1]:2d}, public {'-' if e[2] is None else e[2]}, moves {'/'.join(e[3])}: {rules[e][1]:+.2f}, raises by seat (in the tenth) {', '.join(f'{s + 1} ({i in tenth})' for s, i in way)} -> {found[e][1]:+.2f}")
    # one worth by hand: the leads the gates read
    q = np.random.default_rng(96).random((K.PLACES, K.MOVES)) ** 2
    reader = T.reader(K.game("1-2", "scattered"))
    q = np.where(reader.ok, q, 0)
    q /= q.sum(1, keepdims=True)
    at, lead, visits = T.lead(reader, q)
    g, worst = T.read(K.game("1-2", "scattered")), 0.0
    some = draw.sample(m["tenth"], 6) + draw.sample(m["raise"], 6)
    for i in some:
        w = []
        for a in (1, 2):
            top = low = 0.0
            for c, v, own in zip(g["chance"], g["value"], g["own"]):
                for p in (0, 1):
                    if i * 3 + a in own[p]:
                        x = c * math.prod(q[s // 3, s % 3] for s in own[1 - p]) * math.prod(q[s // 3, s % 3] for s in own[p][own[p].index(i * 3 + a) + 1:])
                        top, low = top + x * v * (1 - 2 * p), low + x
            w.append(top / low)
        worst = max(worst, abs(w[1] - w[0] - lead[list(at).index(i)]))
    say("leads", worst < 1e-12, f"the raise's lead over its rival at {len(some)} places, with the fees and not rescaled, against a sum over the file's ends: off by {worst:.0e} at most")


def marks():
    import hashlib

    import t96_core as K
    import t96_games as T
    g, m = T.read(K.plain("1-2")), T.read(K.marks("1-2"))

    def rest(text, n):
        """The whole digest as one number, left byte first, by hand: remainder after division by n"""
        left = 0
        for byte in hashlib.new("sha256", bytes(text, "ascii")).digest():
            left = (left * 256 + byte) % n
        return left
    raises = [i for i, moves in enumerate(view(g, K)) if "r" not in moves[3][moves[2]]]      # cap 1: a raise is there where none was made yet in this round
    tenth = [i for i in raises if rest("t96 1-2 " + str(i), 10) == 0]
    tries = [i for i in tenth if rest("t96 try 1-2 " + str(i), 2) == 0]
    say("the tenth and its half", (m["raise"], m["tenth"], m["tries"]) == (raises, tenth, tries) and sorted(m["tries"] + m["rest"]) == tenth and not set(m["tries"]) & set(m["rest"]),
        f"{len(raises):,} places with a raise, {len(tenth)} in the tenth, {len(tries)} with tries and {len(m['rest'])} without; the same lists by a second count")


# ---------------------------------------------------------------- with PyTorch


def pinned():
    global K, T, N, L, V, torch
    sys.path.insert(0, BIN)
    import t96_core as K
    import t96_learn as T
    N, L, V, torch = T.N, T.L, T.V, T.torch
    assert all(x.__file__.replace("\\", "/").startswith(BIN) for x in (K, T, N, L, V, K.C))


SHORT = 20


def job(arm, passes, keep, more=""):
    """The arm's own job on 1-2 with fewer passes; the second phase begins at the short first phase"""
    j = K.job("1-2", arm, folder="tests/short") | dict(passes=passes, keep=list(keep), start_pass=SHORT)
    return j | dict(variant=j["variant"] + more)


def short():
    (K.HOME / "tests/short").mkdir(parents=True, exist_ok=True)
    for arm in ("One", "One-0", "One-T"):
        T.train(str(K.HOME / "tests/short" / K.name("1-2", arm)), json.dumps(job(arm, SHORT, (0, SHORT))))
    say("short first phases", True, f"{SHORT} passes each")


def equal(a, b):
    """Everything two runs kept, bit for bit"""
    parts = {}
    for k in ("keep", "kept_seen"):
        parts[k] = list(a[2][k]) == list(b[2][k]) and all(torch.equal(x, y) for x, y in zip(a[2][k].values(), b[2][k].values()))
    parts["weights"] = all(torch.equal(x, y) for t in a[2]["kept_weights"] for x, y in zip(a[2]["kept_weights"][t], b[2]["kept_weights"][t], strict=True))
    parts["readings"] = a[3] == b[3]
    return parts


def zero():
    keep = (0, 1, 10, 30)
    runs = {}
    for name, arm, more in (("Scattered", "Scattered", ""), ("0%", "Tries", ""), ("Tries", "Tries", ""), ("Tries-20", "Tries-20", "")):
        j = job(arm, 30, keep, more)
        if name == "0%":
            j["variant"] = j["variant"].replace("tries:0.02", "tries:0")
        runs[name] = T.learn(j)
    say("the arms' chances", [runs[n][1]["tries"] for n in runs] == [0, 0, 0.02, 0.2], "0 (no such code), 0, 0.02 and 0.2")
    same = equal(runs["Scattered"], runs["0%"])
    say("0% tries", all(same.values()) and not any(x.any() for x in runs["0%"][2]["kept_tries"].values()), f"30 passes from the short first phase, two seeds: play, visits, weights and {len(runs['0%'][3])} readings are Scattered's bit for bit {same}")
    for name in ("Tries", "Tries-20"):
        x = equal(runs["Scattered"], runs[name])
        tries = torch.stack(list(runs[name][2]["kept_tries"].values())).long()
        first = torch.equal(runs[name][2]["kept_seen"][1], runs["Scattered"][2]["kept_seen"][1])
        say(f"{name} is another run", not x["keep"] and not x["weights"] and first and tries.sum() > 0, f"{tries.sum(2).double().mean():.1f} tries a pass; the usual games of pass 1 are the same draws, visit for visit")
    a, b = (runs[n][2]["kept_tries"][1] for n in ("Tries", "Tries-20"))
    say("2% among the 20%", bool((a <= b).all()) and a.sum() > 0, f"in pass 1 at every place: {a.sum(1).tolist()} of {b.sum(1).tolist()}")


def ways(g, slots):
    """slot -> [(end, seat, which of the seat's moves)] from the file's lists"""
    out = {s: [] for s in slots}
    for leaf, own in enumerate(g["own"]):
        for p in (0, 1):
            for k, s in enumerate(own[p]):
                if s in out:
                    out[s].append((leaf, p, k))
    return out


def credit(own, value, values, A=3):
    """The generalised advantage (lambda 0.95) of each of a seat's moves on one way, from the last backwards"""
    out, after, later = [], 0.0, value
    for s in reversed(own):
        after = later - values[s // A] + 0.95 * after
        later = values[s // A]
        out.append(after)
    return out[::-1]


def exact(g, x, values, way):
    """The exact credit of a move if both seats go on by x: over every end with it, by chance's part, the other seat's part and the seat's own chances after it"""
    top, low = [], []
    for leaf, p, k in way:
        own = g["own"][leaf]
        w = g["chance"][leaf] * math.prod(x[s // 3][s % 3] for s in own[1 - p]) * math.prod(x[s // 3][s % 3] for s in own[p][k + 1:])
        top.append(w * credit(own[p], g["value"][leaf] * (1 - 2 * p), values)[k])
        low.append(w)
    return math.fsum(top) / math.fsum(low)


def model_of(game, kind, weights):
    model = kind(game, [1, 2]).double()
    if kind is L.Network:
        model.x = model.x.double()
    with torch.no_grad():
        for p, w in zip(model.parameters(), weights, strict=True):
            p.copy_(w)
        logits, guess = model()
    return torch.softmax(torch.where(game.legal, logits, L.MASKED), 2), guess


def push(g, game, slots):
    """The mean of the extra push over many draws for one pass's games, against visits x chance x exact credit"""
    play, guess = model_of(game, L.Network, torch.load(str(K.HOME / "tests/short" / K.name("1-2", "One")) + ".pt")["at"][SHORT]["weights"])
    draws, chance, plan = 3000, 0.2, game.plan(play[0])
    ends = game.reach(plan).cumsum(0)
    leaves = torch.searchsorted(ends, torch.rand(2000, dtype=torch.float64, generator=torch.Generator().manual_seed(5)) * ends[-1], right=True).clamp_max(game.L - 1)
    forced, drawn, source = N.Forced(game, slots), N.Drawn(game, leaves), torch.Generator().manual_seed(6)
    total, square, count = (torch.zeros(game.NI, dtype=torch.float64) for _ in range(3))
    for _ in range(draws):
        t = forced.draw(game, drawn, plan, play[0], guess[0], chance, source)
        one = torch.zeros(game.NI, dtype=torch.float64).index_add_(0, t.place, t.adv)
        total, square, count = total + one, square + one ** 2, count + torch.bincount(t.place, minlength=game.NI)
    x, values, way, visits = play[0].tolist(), guess[0].tolist(), ways(g, slots), [0] * game.NI
    for leaf in leaves.tolist():
        for own in g["own"][leaf]:
            for s in own:
                visits[s // 3] += 1
    z, zn, shown, never = [], [], [], 0
    for s in slots:
        i, n = s // 3, visits[s // 3]
        if not n:
            never += count[i].item()
            continue
        want, mean = n * chance * exact(g, x, values, way[s]), total[i].item() / draws
        se = math.sqrt((square[i].item() / draws - mean ** 2) / draws)
        z.append((mean - want) / se)
        zn.append((count[i].item() / draws - n * chance) / math.sqrt(n * chance * (1 - chance) / draws))
        shown.append((n, i, mean, want, se, x[i][2]))
    size = lambda v: math.sqrt(sum(a * a for a in v) / len(v))              # noqa: E731
    say("the extra push", len(z) > 30 and never == 0 and all(max(map(abs, v)) < 4.5 and 0.7 < size(v) < 1.3 for v in (z, zn)),
        f"mean over {draws:,} draws for one pass's games at the {len(z)} visited places of the half, against visits x 0.2 x the raise's exact credit from the file: {size(z):.2f} standard errors off (root mean square), {max(map(abs, z)):.1f} at most; "
        f"number of tries against visits x 0.2: {size(zn):.2f} and {max(map(abs, zn)):.1f}; none at places without a visit")
    for n, i, mean, want, se, p in sorted(shown, reverse=True)[:3] + sorted(shown)[:3]:
        print(f"       place {i}: {n} visits, raise played {p:.3f}, push {mean:+.4f} +- {se:.4f}, exact {want:+.4f}")


def minibatches(g, game, marked_places):
    """Every minibatch of two passes against the same added up by hand from the file"""
    seen, spreads, touched, loss_of, usual_drawn = [], [], N.touched, N.loss_of, N.Drawn

    class Mark(usual_drawn):
        def __init__(self, game, leaves):
            super().__init__(game, leaves)
            self.leaves = leaves.tolist()

    def spy(game, played, orders, part, real):
        out = [[y.clone() for y in m] for m in touched(game, played, orders, part, real)]
        seen.append((played, [o.tolist() for o in orders], out))
        yield from out

    def loss(*a):
        spreads.append(a[4].tolist())
        return loss_of(*a)
    N.touched, N.loss_of, N.Drawn = spy, loss, Mark
    try:
        _, o, kept, _, _ = T.learn(job("Tries-20", 2, (0, 1, 2), ",double:1"))
    finally:
        N.touched, N.loss_of, N.Drawn = touched, loss_of, usual_drawn
    assert o["tries"] == 0.2 and len(seen) == 4 and len(spreads) == 64
    off, rest, apart, wrong, tries = 0.0, 0.0, 0.0, 0, []
    for k, (played, orders, out) in enumerate(seen):                        # pass k // 2 + 1, round k % 2
        guess = model_of(game, L.Network, kept["kept_weights"][k // 2])[1]
        for r in (0, 1):
            drawn, _, _, _, more = played[r]
            values, minibatch = guess[r].tolist(), {q: n * 16 // 2000 for n, q in enumerate(orders[r])}      # game -> minibatch, from the shuffled list
            sums, every = [{} for _ in range(16)], []
            for q, leaf in enumerate(drawn.leaves):
                for p in (0, 1):
                    own = g["own"][leaf][p]
                    for s, a in zip(own, credit(own, g["value"][leaf] * (1 - 2 * p), values)):
                        y = sums[minibatch[q]].setdefault(s // 3, [[0.0] * 3, [0.0] * 3, 0, 0.0])
                        y[a < 0][s % 3] += a
                        y[2] += 1
                        y[3] += a + values[s // 3]
                        every.append(a)
            mean = math.fsum(every) / len(every)
            by = math.sqrt(math.fsum((a - mean) ** 2 for a in every) / len(every)) + 1e-8
            apart = max([apart] + [abs(s[r] / by - 1) for s in spreads[32 * (k // 2):32 * (k // 2) + 32]])
            for q, i, move, a, leaf in zip(*(getattr(more, n).tolist() for n in ("game", "place", "action", "adv", "leaf"))):
                p, slot = g["player"][i], 3 * i + 2
                own, before = g["own"][leaf][p], [s // 3 for s in g["own"][drawn.leaves[q]][p]]
                c = credit(own, g["value"][leaf] * (1 - 2 * p), values)[own.index(slot)] if slot in own else math.nan
                wrong += not (move == 2 and i in before and i in marked_places and abs(c - a) < 1e-12)
                sums[minibatch[q]][i][c < 0][2] += c
            tries.append(len(more.game))
            for b in range(16):
                at, up, down, n, returns = (y[r].tolist() for y in out[b])
                found = {i: (up[3 * j:3 * j + 3] + down[3 * j:3 * j + 3], n[j], returns[j]) for j, i in enumerate(at) if n[j]}
                assert found.keys() == sums[b].keys() and not any(any(up[3 * j:3 * j + 3] + down[3 * j:3 * j + 3]) for j in range(len(at)) if not n[j])
                for i, (x, n_, w) in found.items():
                    y = sums[b][i]
                    off = max([off] + [abs(c - d) for c, d in zip(x, y[0] + y[1])])
                    rest = max(rest, abs(n_ - y[2]), abs(w - y[3]))
    say("each try in its game's minibatch", off < 1e-10 and rest < 1e-10 and apart < 1e-10 and wrong == 0 and sum(tries) > 200,
        f"2 passes, 2 rounds, 2 seeds, 16 minibatches; tries by pass, round and seed {tries}, each going on from a place its own game visits, with its credit by hand. Sums of credits with the tries off by {off:.0e}, "
        f"visits and returns without them by {rest:.0e}, spread without them by {apart:.0e}")
    say("the same tries in both rounds", tries[0:2] == tries[2:4] and tries[4:6] == tries[6:8] and all(seen[k][0][r][4] is seen[k + 1][0][r][4] for k in (0, 2) for r in (0, 1)), "drawn once a pass")


def tries():
    g, game = json.load(open(K.game("1-2", "scattered"))), L.Game(str(K.game("1-2", "scattered")))
    game.final = game.final.double()
    # the trainer holds payoffs in single precision, also where it computes in double; multiples of 1/4 are exact there, with fees they no longer are
    rough = [struct.unpack("f", struct.pack("f", v))[0] for v in g["value"]]
    print(f"       payoffs as the trainer holds them are off by {max(abs(a - b) for a, b in zip(rough, g['value'])):.0e} at most; the sums by hand below take them so")
    g["value"] = rough
    places = json.load(open(K.marks("1-2")))["tries"]
    push(g, game, [3 * i + 2 for i in places])
    minibatches(g, game, set(places))


# ---------------------------------------------------------------- a stored run again; two seeds side by side; settings and steps


class Stop(Exception):
    pass


class Until(dict):
    """Ends the training by force after pass `last`: the rate falls as in a run of full length"""

    def __init__(self, last):
        super().__init__()
        self.last = last

    def __setitem__(self, t, x):
        super().__setitem__(t, x)
        if t == self.last:
            raise Stop


def until(last, passes, text, keep_at):
    game, keep, seen = L.Game(str(K.plain("1-2"))), {}, Until(last)          # `seen` is filled after `keep`
    even = game.legal.double() / game.legal.sum(1, keepdim=True)
    try:
        N.learn(game, [1, 2], passes, N.options(text)[1], {t: even for t in range(1, passes + 1)}, torch.zeros(game.NI, dtype=torch.bool), keep=keep, keep_at=keep_at, kept_seen=seen)
    except Stop:
        return keep, dict(seen)


def again():
    stem = K.OLDER / "parts/thin-1_2-net-0p1"
    about = json.loads(stem.with_suffix(".json").read_text())
    stored, visits = V.policies(str(stem)), torch.frombuffer(bytearray(open(f"{stem}-seen.i64", "rb").read()), dtype=torch.int64).view(-1, 2, K.PLACES)
    keep, seen = until(100, 1000, about["variant"], [1, 2, 100])
    same = all(torch.equal(keep[100][r], stored["net", s, 100]) for r, s in enumerate((1, 2))), torch.equal(seen[100], visits[0])
    say("the stored run", all(same), f"topic 64's {stem.name} with its own settings on our plain file, left after pass 100 of 1,000: play {'bit for bit' if same[0] else 'NOT the same'}, visits {'the same' if same[1] else 'NOT the same'}, both seeds")
    ours, _ = until(2, K.PASSES, K.NET, [1, 2])
    gap = (ours[2] - keep[2]).abs().max().item()
    say("the constant rate", torch.equal(ours[1], keep[1]) and 0 < gap < 1e-3, f"our phase-1 settings on the same file: play after pass 1 bit for bit the stored settings'; after pass 2, where theirs has fallen by 0.09%, no longer (largest gap of a chance {gap:.1e})")
    o = N.options(K.NET)[1]
    other = {k: (about["settings"].get(k, "not there"), v) for k, v in o.items() if about["settings"].get(k, "not there") != v}
    say("settings against the stored ones", other == dict(end=(0.1, 1.0), avg=(0.99, 0.0), turned=("not there", 0.0), brake=("not there", 0.0), tries=("not there", 0.0)), f"(theirs, ours) where they differ: {other}; passes {about['passes']} and {K.PASSES}")


def beside():
    """In double precision the two ways have to agree to rounding. In single precision, as in the runs, they agree until rounding moves the border between two of the 120,800 ends across one of the 2,000 draws; from then on they are two samples"""
    keep, flat = tuple(range(7)), lambda w: torch.cat([x.flatten().double() for x in w])      # noqa: E731
    begun, usual_drawn, draw = K.HOME / "tests/short" / K.name("1-2", "One"), N.Drawn, N.Forced.draw
    whole = torch.load(f"{begun}.pt")["at"][SHORT]["weights"]
    for s in (1, 2):
        torch.save(dict(at={SHORT: dict(weights=[w[s - 1:s] for w in whole])}), f"{begun}-seed{s}.pt")

    def run(seeds, more):
        """-> what was kept, and by run and pass the ends drawn for the games and for the tries"""
        drawn, tried = [], []

        class Mark(usual_drawn):
            def __init__(self, game, leaves):
                super().__init__(game, leaves)
                drawn.append(leaves.tolist())

        def mark(*a):
            out = draw(*a)
            tried.append(list(zip(out.game.tolist(), out.place.tolist(), out.leaf.tolist())))
            return out
        N.Drawn, N.Forced.draw = Mark, mark
        try:
            j = job("Tries-20", 6, keep, more) | dict(seeds=seeds)
            kept = T.learn(j if len(seeds) == 2 else j | dict(start=f"{begun}-seed{seeds[0]}".replace("\\", "/")))[2]
        finally:
            N.Drawn, N.Forced.draw = usual_drawn, draw
        return kept, [list(zip(drawn[r::len(seeds)], tried[r::len(seeds)])) for r in range(len(seeds))]
    for more, title in ((",double:1", "double precision"), ("", "single precision as in the runs")):
        two, ends = run([1, 2], more)
        for r, s in enumerate((1, 2)):
            one, (alone,) = run([s], more)
            other = [sum(x != y for x, y in zip(a[0], b[0])) + len(set(a[1]) ^ set(b[1])) for a, b in zip(ends[r], alone)]      # by pass: draws that differ
            same = next((t for t, n in enumerate(other) if n), 6)           # so many first passes have the same games and tries
            off = []
            for t in range(1, 7):
                a, b, c = (flat(x) for x in ([w[r] for w in two["kept_weights"][t]], one["kept_weights"][t], [w[r] for w in two["kept_weights"][0]]))
                off.append(((a - b).norm() / (a - c).norm()).item())
            counts = all(torch.equal(two[k][t][r], one[k][t][0]) for k in ("kept_tries", "kept_seen") for t in range(1, same + 1))
            good = same == 6 and max(off) < 1e-9 if more else same >= 1 and max(off[:same]) < 1e-5
            say(f"side by side, {title}, seed {s}", good and counts, f"6 passes with 20% tries, together with the other seed and alone: draws that differ by pass {other}; after the {same} passes with the same draws the weights differ by {max(off[:same]):.0e} of their change at most, "
                f"visits and tries by place {'the same' if counts else 'NOT the same'}" + (f"; after pass 6 by {off[-1]:.0e}" if same < 6 else ""))


def settings():
    base = dict(kind="net", rate=0.001, end=1.0, noise=1, noisy="all", value="shared", layers="shared", games=2_000, scale="each", norm=1.0, clip=0.2, ref="own", decay=0.99, window=50, double=0, alpha=0.1, every=100, share=0.05, alpha_end=0.1, share_end=0.05,
                fall=0, avg=0.0, avg_from=200, last_copy=0, width=64, odd=0.0, touch=1, turned=0.0, brake=0.0, tries=0.0)
    table, none = dict(kind="table", rate=0.003333), dict(share=0.0, share_end=0.0)
    want = {"One": ({}, "fee", None), "One-0": (none, "fee", None), "One-T": (table, "fee", None), "All": ({}, "all", "One"), "Scattered": ({}, "scattered", "One"), "Tries": (dict(tries=0.02), "scattered", "One"), "Tries-20": (dict(tries=0.2), "scattered", "One"),
            "All-0": (none, "all", "One-0"), "Scattered-0": (none, "scattered", "One-0"), "All-T": (table, "all", "One-T"), "Scattered-T": (table, "scattered", "One-T")}
    good = list(want) == list(K.ARMS)
    for arm, (more, kind, start) in want.items():
        j = K.job("1-2", arm)
        good &= N.options(j["variant"])[1] == base | more and j["game"].endswith(f"/games/thin_1_2-f0p2-{kind}.json") and (j["start"] or "").endswith(f"/parts/thin-1_2-f0p2-{start}" if start else "") and bool(j["start"]) == bool(start)
        good &= j["seeds"] == [1, 2] and j["passes"] == 300 and j["keep"] == [0, 50, 100, 150, 200, 250, 300] and (T.slots(j) is not None) == ("Tries" in arm)
    say("settings", good and (L.LAMBDA, L.VALUE, L.MINIBATCHES, N.M) == (0.95, 0.5, 16, 16), f"{len(want)} arms, each setting, game, start, seeds and kept passes as in the plan; lambda 0.95, value weight 0.5, 16 minibatches, 2 rounds")
    for arm in ("One", "One-0", "All", "Scattered-0", "All-T", "Tries-20"):
        steps(arm)


def steps(arm):
    """Three passes in double precision, caught where the loss is worked out and where the gradient is taken; then the optimizer by hand, with one rate from first to last"""
    given, grads, places, touched, loss_of, grad = [], [], [], N.touched, N.loss_of, torch.autograd.grad

    def spy(*a):
        for m in touched(*a):
            places.append(m[0])
            yield m

    def loss(small, model, old, toward, spread, alpha, batch, turned, brake):
        given.append((L.CLIP, old, toward, alpha.tolist(), turned, brake, batch[2].sum(1).tolist()))
        return loss_of(small, model, old, toward, spread, alpha, batch, turned, brake)

    def caught(*a, **k):
        out = grad(*a, **k)
        grads.append([x.clone() for x in out])
        return out
    N.touched, N.loss_of, torch.autograd.grad = spy, loss, caught
    try:
        game, o, kept, _, _ = T.learn(job(arm, 3, (0, 1, 2, 3), ",double:1"))
    finally:
        N.touched, N.loss_of, torch.autograd.grad = touched, loss_of, grad
    share, rate = o["share"], 0.003333 if arm.endswith("-T") else 0.001
    turn, legal, worst, runs = kept["keep"][0], game.legal.double(), 0.0, torch.arange(2)[:, None]
    if not K.ARMS[arm][2]:                                                  # phase 1: the first reference is even play
        turn = (legal / legal.sum(1, keepdim=True)).expand(2, -1, -1)
    aim = (1 - share) * turn + share * legal / legal.sum(1, keepdim=True)
    for at, (clip, old, toward, alpha, turned, brake, _) in zip(places, given, strict=True):
        ok = game.legal[at]
        worst = max(worst, (toward.exp() - aim[runs, at])[ok].abs().max().item())
        assert clip == 0.2 and alpha == [0.1, 0.1] and turned is None and brake is None
    w = [x.clone().double() for x in kept["kept_weights"][0]]
    m, v = [torch.zeros_like(x) for x in w], [torch.zeros_like(x) for x in w]
    for n, g in enumerate(grads, 1):
        for r in (0, 1):
            norm = math.sqrt(sum((x[r] ** 2).sum().item() for x in g))
            cut = min(1.0, 1.0 / (norm + 1e-6))
            for i in range(len(w)):
                d = g[i][r] * cut
                m[i][r] = 0.9 * m[i][r] + 0.1 * d
                v[i][r] = 0.999 * v[i][r] + 0.001 * d * d
                w[i][r] -= rate * (m[i][r] / (1 - 0.9 ** n)) / ((v[i][r] / (1 - 0.999 ** n)).sqrt() + 1e-8)
    flat = lambda x: torch.cat([y.flatten() for y in x])                    # noqa: E731
    a, b, c = flat(w), flat(kept["kept_weights"][3]), flat(kept["kept_weights"][0])
    off = ((a - b).norm() / (b - c).norm()).item()
    visits = [sum(x[6][r] for x in given[:16]) for r in (0, 1)]
    first = kept["kept_seen"][1].sum(1).tolist()
    say(f"steps, {arm}", worst < (1e-12 if K.ARMS[arm][2] else 1e-8) and off < 1e-9 and len(grads) == 96 and visits == first and len(w) == (2 if arm.endswith("-T") else 6),
        f"{o['kind']}: the reference is {'the play at the turn' if K.ARMS[arm][2] else 'even play'} with {share:.0%} of even play (off by {worst:.0e}), pull 0.1, clip 0.2; 96 steps of Adam by hand from empty memories at {rate} throughout: weights off by {off:.0e} of their change; "
        f"the loss divides pass 1 by its {first} decisions" + (", tries not counted" if "Tries" in arm else ""))


if __name__ == "__main__":
    what = sys.argv[1]
    if what not in ("games", "marks"):
        pinned()
    dict(games=games, marks=marks, short=short, zero=zero, tries=tries, again=again, beside=beside, settings=settings)[what]()
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(bool(FAILED))
