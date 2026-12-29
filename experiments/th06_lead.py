"""Topic 6, part 2: games with several rotations in which prediction has lost its lead. Which cause must be taken away to bring it back? Lines: T6.md.

    python experiments/th06_lead.py look|test [SECONDS]    -> printed, results/th06-lead-HALF.csv (one row a tree), results/th06-cures-HALF.csv (one a version)

Through th_slot.py. `test` needs the opening. ARMS: CFR+ with 0, 1/2 or 1 of the last regrets as prediction, nothing else changed (floor, no discount, average
weighed with t^2, in turn). LEAD: by how many powers of ten the error of the arm with prediction lies below the arm without. Error: NashConv of the better one of
average and last strategy, geometric mean over the stored passes 800 to 1,000. LOST: a lead of at most 0.3. BACK: above 1.

VERSIONS of a tree that lost its lead. Each is a game of its own, solved exactly by strategies we know:
    S   nothing to sort: moves that no solution uses are taken out of the tree
    P   no weak rotation: payoffs moved so that the weakest rotation has at least a quarter of the strongest one's strength
    H   no tiny share: used moves get at least a tenth (then adjusted to add up to 1), payoffs moved so that these strategies are the solution
    SP, SH, PH, SPH          two of them, or all three
    kick                     the tree as it is. At pass 300 all regret sums are enlarged once, if the strongest rotation, measured with the run's own sums, is above
                             0.9 times its edge (2/3), by so much that it comes down to there. The arm without prediction gets the same factor
    shamP, shamH             payoffs moved as much as in P, and as in H or more, but the solution keeps weak rotations and tiny shares: P's sham keeps the solution, H's
                             hands the shares of a place round among its used moves. (S has no sham: whatever unused move is taken out, there is less to sort)
P, H and the shams keep every unused move's loss, and H and the shams the strengths of the rotations (draft B's closed form, candidates/B-games-to-order.md).
If a solution leaves a player free on the path of play, P asks for strength in the free directions, too. H and the shams only hold the rotations that are there.
"""
import sys
sys.dont_write_bytecode = True
import io
import time
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import minimize
import th_games as G
import th_pool as P
from th06_sort import RESULTS, band, verdict

OUT = Path("F:/claude-hdd-scratch/theory/T06")
ARMS = {"0": G.Rule(floor=True, gamma=2), "half": G.Rule(floor=True, gamma=2, theta=0.5), "1": G.Rule(floor=True, gamma=2, theta=1)}
CALLED = {"0": "dcfr:-:-:2+", "half": "pcfr+/guess:cur:1:0.5", "1": "pcfr+"}        # what the program prints for them
LOST, BACK, SEED = 0.3, 1.0, 936_010


def without(game, gone):
    """The same tree without the moves marked in `gone` (a pair, by sequence) and all that follows them. `.old`: per player the old number of each sequence"""
    keep = np.ones(len(game.child), bool)
    for p in (0, 1):
        mine = game.mover == 2 + p
        keep[mine] = ~gone[p][game.step[mine]]
    first = np.cumsum(game.nodes["edges"].astype(int)) - game.nodes["edges"]
    order, child, prob, edges, stack = [], [], [], [], [(0, None)]
    while stack:                                                 # preorder
        n, slot = stack.pop()
        if slot is not None:
            child[slot] = len(order)
        order.append(n)
        e = np.arange(first[n], first[n] + game.nodes["edges"][n])
        e = e[keep[e]]
        edges.append(len(e))
        stack += [(int(game.child[k]), len(child) + j) for j, k in reversed(list(enumerate(e)))]
        child += [0] * len(e)
        prob += game.prob[e].tolist()
    nodes = game.nodes[order].copy()
    nodes["edges"] = edges
    turn = nodes["kind"] >= 2
    left, nodes["info"][turn] = np.unique(nodes["info"][turn], return_inverse=True)
    new = G.Game(nodes, np.array(child), np.array(prob, float), game.owner[left], game.tags[left], game.name)
    new.old = []
    for a, b, g in zip(new.side, game.side, gone):
        at = {n: k for k, n in enumerate(b.number)}
        kept = [np.arange(b.start[k], b.start[k] + b.count[k]) for k in (at[left[n]] for n in a.number)]
        new.old.append(np.concatenate([[0]] + [v[~g[v]] for v in kept]).astype(int))
    return new


def paid(game, u):
    """The same tree with the payoffs u at its ends"""
    nodes = game.nodes.copy()
    nodes["value"][nodes["kind"] == 0] = u
    return G.Game(nodes, game.child, game.prob, game.owner, game.tags, game.name)


def per_visit(game, x, p):
    """By sequence: 1 / the chance that luck and the other player let play get to its place, 0 where they never do"""
    W, side = game.reach(p, x), game.side[p]
    return np.r_[0.0, np.repeat(np.divide(1.0, W, out=np.zeros(side.m), where=W > 0), side.count)]


class Order:
    """Payoffs made to order on the tree of `game`: the strategies sigma (their used moves: `used`) solve it, unused moves lose what we say, rotations are as strong
    as we say. Every move pays the other player what it earns more than the strategies do: that leaves both players indifferent (`L`, a projection)"""

    def __init__(self, game, sigma, used):
        self.game, z, x = game, len(game.end_value), game.plans(sigma)
        self.seq, self.c = game.end_seq, game.end_chance
        self.p = self.c * x[0][self.seq[0]] * x[1][self.seq[1]]
        self.L, self.E = np.eye(z) - self.p, []
        for q, sign in ((0, 1.0), (1, -1.0)):
            side, at, per = game.side[q], self.seq[q], per_visit(game, x, q)
            g = np.zeros((side.n, z))
            g[at, np.arange(z)] = sign * self.c * x[1 - q][self.seq[1 - q]]
            more = side.regrets(g, sigma[q]) * per[:, None]      # by payoffs: what each move earns more than the strategy, per visit
            for _, m in side.levels:                             # added up over the own moves on the way
                more[m] += more[side.above[m]]
            self.L -= sign * more[at]
            on = (x[q] > 0) & (per > 0) & used[q]
            on[0] = False
            self.E.append(side.regrets(np.eye(side.n), sigma[q])[on] * np.sqrt(x[q][side.above[on]] * per[on])[:, None])

    def planted(self, u, loss):
        """The payoffs next to u for which the strategies solve the game and each unused move loses `loss` a visit"""
        out = self.L @ u + self.p @ u
        for q, sign in ((0, 1.0), (1, -1.0)):
            side, f = self.game.side[q], loss[q].copy()
            for _, m in side.levels:
                f[m] += f[side.above[m]]
            out -= sign * f[self.seq[q]]
        return out

    def coupling(self, u):
        A = np.zeros((self.game.side[0].n, self.game.side[1].n))
        np.add.at(A, tuple(self.seq), self.c * u)
        return self.E[0] @ A @ self.E[1].T

    def strengths(self, u):
        return np.linalg.svd(self.coupling(u), compute_uv=False)

    def most(self):
        """How many rotations payoffs can give these strategies on this tree"""
        h = self.strengths(self.L @ np.random.default_rng(SEED).normal(size=len(self.c)))
        return int((h > 1e-9 * h[0]).sum())

    def match(self, u, want, steps=300):
        """(u moved so that the strongest rotations get the strengths `want`, the largest miss of a logarithm)"""
        d, goal = len(want), np.log(want)
        now = self.strengths(u)[:d]
        if now[-1] < 1e-6 * now[0]:                              # a direction without any pull has no slope: a small push at random first
            w = self.L @ np.random.default_rng(SEED + 1).normal(size=len(u))
            u = u + w * 0.02 * np.ptp(u) / np.sqrt(np.mean(w ** 2))

        def miss(w):
            U, s, V = np.linalg.svd(self.coupling(u + self.L @ w), full_matrices=False)
            off = np.log(np.maximum(s[:d], 1e-300)) - goal
            slope = self.E[0].T @ ((U[:, :d] * (off / s[:d])) @ V[:d]) @ self.E[1]
            return off @ off / 2, self.L.T @ (self.c * slope[self.seq[0], self.seq[1]])

        r = minimize(miss, np.zeros(len(u)), jac=True, method="L-BFGS-B", options=dict(maxiter=steps, maxcor=30, ftol=1e-12, gtol=1e-9))
        v = u + self.L @ r.x
        return v, float(np.abs(np.log(np.maximum(self.strengths(v)[:d], 1e-300)) - goal).max())


def as_it_is(game, s):
    """The solution's strategies, with a best move where the own plan never goes, and by sequence what each unused move loses a visit"""
    sigma, loss = [], []
    for q, side in enumerate(game.side):
        g = np.where(s.used[q], 0.0, game.losses(q, s.x) * per_visit(game, s.x, q))
        z = s.sigma[q].copy()
        g[0] = 0.0
        for k in np.flatnonzero(s.x[q][side.parent] == 0):
            m = slice(side.start[k], side.start[k] + side.count[k])
            best = m.start + int(np.argmin(g[m]))
            z[m], z[best], g[best] = 0.0, 1.0, 0.0
        sigma.append(z)
        loss.append(g)
    return sigma, loss


def versions(game, s, rotations):
    """{version: (payoffs, strategies that solve it, miss of the strengths)}, before anything is taken out"""
    sigma, loss = as_it_is(game, s)
    healed, handed = [], []
    for q, side in enumerate(game.side):
        z, w, W = sigma[q].copy(), sigma[q].copy(), game.reach(q, s.x)
        for k in np.flatnonzero((s.x[q][side.parent] > 0) & (W > 0)):
            m = np.arange(side.start[k], side.start[k] + side.count[k])
            m = m[s.used[q][m] & (z[m] > 0)]
            if len(m) > 1:
                v = np.maximum(z[m], 0.1)
                z[m], w[m] = v / v.sum(), np.roll(w[m], 1)
        healed.append(z)
        handed.append(w)
    u, here = game.end_value, Order(game, sigma, s.used)
    natural = here.strengths(u)[:rotations]
    strong = np.maximum(np.r_[natural, np.zeros(max(here.most() - len(natural), 0))], natural[0] / 4)
    size = lambda v: np.sqrt(np.mean((v - u) ** 2))
    out = {"as it is": (u, sigma, 0.0)}
    v, miss = here.match(u, strong)
    out["P"] = v, sigma, miss
    push = here.L @ np.random.default_rng(SEED + 2).normal(size=len(u))
    v, miss = here.match(u + push * (size(v) / size(u + push)), natural)
    out["shamP"] = v, sigma, miss
    for name, strategies, want in (("H", healed, natural), ("PH", healed, strong), ("shamH", handed, natural)):
        there = Order(game, strategies, s.used)
        v, miss = there.match(there.planted(u, loss), want)
        out[name] = v, strategies, miss
    return out


def errors(files, ranges, passes=1000):
    """{(file, arm): log10 of the error, geometric mean over the last fifth of the passes}"""
    names = ["file:" + str(f).replace("\\", "/") for f in files]
    text = G.lab("run", "--games", ",".join(names), "--algos", ",".join(r.lab for r in ARMS.values()), "--est", "full", "--steps", passes, "--points", 25, "--jobs", 1)
    got = pd.read_csv(io.StringIO(text), comment="#")
    got = got[(got.steps >= 0.8 * passes) & (got.steps <= passes)]
    out = {}
    for f, name, size in zip(files, names, ranges):
        for arm, called in CALLED.items():
            e = got[(got.game == name) & (got.rule == called)]
            assert len(e) >= 3, (name, arm)
            out[f, arm] = float(np.log10(np.maximum(np.minimum(e.nash_conv, e.nash_conv_last) / size, 1e-16)).mean())
    return out


def kicked(game, s, rotations):
    """(lead of full prediction with all sums enlarged once at pass 300, the factor)"""
    level, factor = {}, 1.0
    for theta in (1, 0):
        r, e = G.State(game, G.Rule(floor=True, gamma=2, theta=theta)), []
        while r.t < 1000:
            r.step()
            if r.t == 300:
                if theta:
                    h = np.linalg.svd(G.coupling(game, game.only(game.plans(r.current()), s.used), r.sums()), compute_uv=False)[0]
                    factor = max(h / (0.9 * 2 / 3), 1.0)
                r.R = [v * factor for v in r.R]
            if r.t >= 800 and r.t % 25 == 0:
                e.append(np.log10(max(min(r.errors()) / game.range, 1e-16)))
        level[theta] = np.mean(e)
    return level[0] - level[1], factor


def main(half, seconds):
    t = pd.read_csv(RESULTS / "th06-forecasts.csv", index_col="id")
    t = t[(t.half == half) & (t.rotations > 1)]
    P.check_open(t.index)
    OUT.mkdir(parents=True, exist_ok=True)
    begun, rows = time.time(), []
    for i in t.index:
        rows.append(dict(id=i, fresh=t.fresh[i], family=t.family[i], rotations=t.rotations[i], lead=np.nan, lead_half=np.nan, error_0=np.nan))
        try:
            game = P.load(i)[0]
            e = errors([game.save(OUT / "lead.tree")], [game.range])
            e = {arm: v for (_, arm), v in e.items()}
            rows[-1].update(lead=e["0"] - e["1"], lead_half=e["0"] - e["half"], error_0=e["0"])
        except Exception as error:                               # OPEN.md, rule 3: written down as failed, counts as a miss, the run goes on
            print("FAILED, no lead:", i, repr(error)[:300], flush=True)
    d = pd.DataFrame(rows).set_index("id")
    d.round(4).to_csv(RESULTS / f"th06-lead-{half}.csv", lineterminator="\n")
    print(f"{half}: {len(d)} trees with two rotations or more ({int(d.fresh.sum())} fresh). Lead of full prediction at pass 1,000: at most 0.3 in {int((d.lead <= LOST).sum())}"
          f" ({int((d.lead <= LOST)[d.fresh].sum())} fresh), above 1 in {int((d.lead > BACK).sum())}. {time.time() - begun:.0f} s")
    lost, rows = sorted(d.index[~(d.lead > LOST)], key=lambda i: (not t.fresh[i], t.nodes[i])), []        # a failed one counts as lost
    order = ["as it is", "S", "P", "H", "kick", "SP", "SH", "PH", "SPH", "shamP", "shamH"]
    for n, i in enumerate(lost):
        if time.time() - begun > seconds:
            print("OUT OF TIME, left out:", *lost[n:])
            break
        new = []
        try:
            game, s = P.load(i)
            files, meta = [], []
            for name, (u, strategies, miss) in versions(game, s, int(t.rotations[i])).items():
                whole = paid(game, u)
                wrong = whole.nash_conv(game.plans(strategies)) / game.range
                moved = np.sqrt(np.mean((u - game.end_value) ** 2)) / game.range
                for less in (False, True):
                    if less and name.startswith("sham"):
                        continue
                    files.append((without(whole, [~v for v in s.used]) if less else whole).save(OUT / f"version-{len(files)}.tree"))
                    meta.append((("S" if less else "") + ("" if name == "as it is" and less else name), miss, wrong, moved))
            e = errors(files, [game.range] * len(files))
            for f, (name, miss, wrong, moved) in zip(files, meta):
                new.append(dict(id=i, fresh=t.fresh[i], version=name, lead=e[f, "0"] - e[f, "1"], lead_half=e[f, "0"] - e[f, "half"], error_0=e[f, "0"], miss=miss, wrong=wrong, moved=moved))
            gain, factor = kicked(game, s, int(t.rotations[i]))
            new.append(dict(id=i, fresh=t.fresh[i], version="kick", lead=gain, moved=factor - 1))
        except Exception as error:                               # the same rule: against the line in every version
            print("FAILED, no versions:", i, repr(error)[:300], flush=True)
            new = [dict(id=i, fresh=t.fresh[i], version=v, lead=np.nan) for v in order]
        rows += new
    c = pd.DataFrame(rows)
    c.to_csv(RESULTS / f"th06-cures-{half}.csv", index=False, float_format="%.4g", lineterminator="\n")
    pd.set_option("display.width", 250)
    print(c.pivot(index="id", columns="version", values="lead")[order].reindex([i for i in lost if i in set(c.id)]).round(2).to_string())
    print(f"worst error of a planted solution {c.wrong.max():.0e} of the range; payoffs moved by {c[c.version == 'SPH'].moved.median():.3f} of the range (root mean square, median) in SPH,"
          f" {c[c.version == 'shamP'].moved.median():.3f} in shamP, {c[c.version == 'shamH'].moved.median():.3f} in shamH; kick above 1 in {int((c[c.version == 'kick'].moved > 0).sum())} trees")
    for name, q in ((f"fresh trees of the {half} half", c[c.fresh]), ("all of them", c)):
        n = q.id.nunique()
        back = {v: int((q[q.version == v].lead > BACK).sum()) for v in order}
        failed = q[q.lead.isna()].id.nunique()
        half_back = {v: int((q[q.version == v].lead_half > BACK).sum()) for v in order if v != "kick"}
        print(f"\nTHIRD LINE, {name}: {n} trees without a lead. The lead is back in")
        for v in order[1:]:
            print(f"  {v:6s} {back[v]:3d} = {100 * back[v] / n:3.0f}% (98% band {100 * band(back[v], n)[0]:.0f} to {100 * band(back[v], n)[1]:.0f}); for half prediction {half_back.get(v, '-')}")
        print(f"  {failed} trees failed. They count as not back for all three, as back for each cure alone and each sham")
        print("  -> all three at least 70%, each alone at most 40%, each sham at most 15%:",
              verdict([(back["SPH"], n, 0.70, True)] + [(back[v] + failed, n, 0.40, False) for v in ("S", "P", "H", "kick")]
                      + [(back[v] + failed, n, 0.15, False) for v in ("shamP", "shamH")]))
    print(f"{time.time() - begun:.0f} s")


if __name__ == "__main__":
    if sys.argv[1:2] not in (["look"], ["test"]) or len(sys.argv) > 3:
        sys.exit(__doc__)
    warnings.simplefilter("ignore", RuntimeWarning)
    main(sys.argv[1], float((sys.argv[2:] or [600])[0]))
