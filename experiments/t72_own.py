"""Topic 72, the coordinator's own recount, written before any of its results were seen. Reads only the game files and the kept policies. Shares no code with t71_score, t68_score, dropped_moves or t71_recount.
    python experiments/t72_own.py check          every averaged policy of topic 71 against results/t71-learned.csv
    python experiments/t72_own.py                the lines of topic 72
    python experiments/t72_own.py look           seen afterwards: where the hidden error sits, and how the whole error goes from pass 200 to 1,000 -> results/t72-own-look.md

Perfect answers: every ending's payoff times chance and the other's chances is added to the answering player's last own move, then places are closed from the last to the first, each taking its best allowed move."""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

D = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab"); R = Path(__file__).resolve().parent.parent / "results"
flat = lambda g: re.sub(r"[^a-z0-9.]+", "_", g.lower())


class Tree:
    def __init__(self, f):
        j = json.loads(f.read_text()); self.A, self.n = j["actions"], len(j["player"]); self.who, self.before = np.array(j["player"]), np.array(j["before"]); self.ok = np.zeros((self.n, self.A), bool)
        for i, l in enumerate(j["legal"]): self.ok[i, l] = True
        self.c, self.v = np.array(j["chance"]), np.array(j["value"]); one = self.n * self.A             # one more slot, whose chance is always 1
        self.path = [np.array([o[p] + [one] * (max(len(x[p]) for x in j["own"]) - len(o[p])) for o in j["own"]]) for p in (0, 1)]; self.last = [np.array([o[p][-1] if o[p] else one for o in j["own"]]) for p in (0, 1)]
        depth = np.zeros(self.n, int)
        for i in range(self.n):
            b = self.before[i]
            while b >= 0: depth[i] += 1; b = self.before[b // self.A]
        self.order = [[i for i in np.argsort(-depth, kind="stable") if self.who[i] == p] for p in (0, 1)]

    def answer(self, q, p, allowed):
        """What player p wins at most against q with allowed moves; and each move's worth, for the leads"""
        r = np.r_[np.where(self.ok, q, 0).ravel(), 1.0]; w = self.c * r[self.path[1 - p]].prod(axis=1) * (self.v if p == 0 else -self.v); s = np.bincount(self.last[p], w, self.n * self.A + 1)
        for i in self.order[p]:
            b = self.before[i]; s[b if b >= 0 else -1] += s[i * self.A:(i + 1) * self.A][allowed[i]].max()
        return s[-1]

    def errors(self, q):
        low = self.ok & (q >= 1e-3); whole = sum(self.answer(q, p, self.ok) for p in (0, 1)); return whole, sum(self.answer(q, p, low) for p in (0, 1))

    def visits(self, q):
        r = np.r_[np.where(self.ok, q, 0).ravel(), 1.0]; w = self.c * r[self.path[0]].prod(axis=1) * r[self.path[1]].prod(axis=1); n = np.zeros(self.n)
        for p in (0, 1):
            for k in range(self.path[p].shape[1]):
                m = self.path[p][:, k] < self.n * self.A; np.add.at(n, self.path[p][m, k] // self.A, w[m])
        return n * 49880

    def worth(self, q):
        """Each move's payoff at its place if play goes on by q: the other's and chance's reach times the payoff, over the reach of the place"""
        r = np.r_[np.where(self.ok, q, 0).ravel(), 1.0]; out = np.full((self.n, self.A), -np.inf)
        for p in (0, 1):
            other = self.c * r[self.path[1 - p]].prod(axis=1); P = self.path[p]; top, bot = np.zeros(self.n * self.A), np.zeros(self.n * self.A)
            for k in range(P.shape[1]):
                m = P[:, k] < self.n * self.A; after = r[P[m, k + 1:]].prod(axis=1); np.add.at(top, P[m, k], other[m] * after * (self.v if p == 0 else -self.v)[m]); np.add.at(bot, P[m, k], other[m] * after)
            t, b = top.reshape(self.n, -1), bot.reshape(self.n, -1); mine = (self.who == p)[:, None] & self.ok; out[mine] = (t / np.where(b > 0, b, np.nan))[mine]
        return out


def policies(stem, n, A):
    j = json.loads(Path(f"{stem}.json").read_text()); x = np.fromfile(f"{stem}.f64").reshape(-1, n, A); return {tuple(i): p for i, p in zip(j["index"], x)}


if __name__ == "__main__":                                                  # f8_own.py takes Tree and policies from here
    if sys.argv[1:] == ["check"]:
        s = pd.read_csv(R / "t71-learned.csv"); s = s[s.who == "avg"]; worst = dict(err=0, open=0, seldom=0)
        for (g, pl), x in s.groupby(["game", "player"]):
            T = Tree(D / "t71/games" / f"{flat(g)}.json"); q = policies(D / "t71/parts" / f"{flat(g)}-{pl}", T.n, T.A)
            for r in x.itertuples():
                p = q[("avg", int(r.seed), int(r.t))]; a, b = T.errors(p); worst["err"] = max(worst["err"], abs(a - r.err)); worst["open"] = max(worst["open"], abs(b - r.open)); w = np.sort(T.worth(p), axis=1)
                worst["seldom"] = max(worst["seldom"], abs(int(((T.ok.sum(1) > 1) & (T.visits(p) < 10) & (w[:, -1] - w[:, -2] >= 0.1)).sum()) - r.seldom))
        print(len(s), "policies, largest differences", worst); sys.exit()

    g = pd.read_csv(R / "t72-games.csv"); g = g[g.dropped.isna()]; rows, tables = [], {}
    if sys.argv[1:] == ["look"]:
        course = {}
        for x in g.itertuples():
            T = Tree(D / "t72/games" / f"{flat(x.game)}.json"); start = (T.before < 0)[:, None]
            for pl in ("net", "table"):
                q = policies(D / "t72/parts" / f"{flat(x.game)}-{pl}", T.n, T.A)
                for s in (1, 2):
                    course.setdefault((x.kind, pl), []).append([T.errors(q[("avg", s, t)])[0] for t in range(200, 1001, 100)]); r = np.zeros(5)
                    for t in (800, 900, 1000):
                        p = q[("avg", s, t)]; low = T.ok & (p < 1e-3); base = T.ok & ~low; often = (T.visits(p) >= 1000)[:, None]; won = lambda allowed: sum(T.answer(p, a, allowed) for a in (0, 1))
                        r += (np.array([won(T.ok), won(base | low & often), won(base | low & ~often), won(base | low & start), won(base | low & ~start)]) - won(base)) / 3
                    rows.append(dict(kind=x.kind, player=pl, game=x.game, seed=s, **dict(zip(("hidden", "common", "rare", "first", "later"), r))))
        d = pd.DataFrame(rows); out = ["Hidden error, and what of it is won if moves under 0.1% are given back only at places with 1,000 visits a pass or more (common) or fewer (rare); only at first own moves (first) or later ones", ""]
        out += [d.groupby(["kind", "player"])[["hidden", "common", "rare", "first", "later"]].mean().round(4).to_string(), "", d[(d.player == "net") & d.kind.isin(["D3", "D4", "G", "G1", "K3"])].drop(columns="player").round(3).to_string(index=False), ""]
        out += ["Whole error, passes 200 to 1,000, mean of the runs; and the runs whose mean of the last three is over 0.1 and over twice their lowest"]
        for (k, pl), c in course.items(): c = np.array(c); e = c[:, -3:].mean(1); out.append(f"{k:3} {pl:5} " + " ".join(f"{v:.3f}" for v in c.mean(0)) + f"   {int(((e > 2 * c.min(1)) & (e > .1)).sum())} of {len(c)}")
        (R / "t72-own-look.md").write_text("\n".join(out) + "\n", encoding="utf-8"); print("\n".join(out)); sys.exit()

    for x in g.itertuples():
        T = Tree(D / "t72/games" / f"{flat(x.game)}.json")
        for pl in ("net", "table"):
            q = policies(D / "t72/parts" / f"{flat(x.game)}-{pl}", T.n, T.A); e = np.array([[T.errors(q[("avg", s, t)]) for t in (800, 900, 1000)] for s in (1, 2)]); sel = []
            for s in (1, 2):
                p = q[("avg", s, 1000)]; w = np.sort(T.worth(p), axis=1); sel.append(int(((T.ok.sum(1) > 1) & (T.visits(p) < 10) & (w[:, -1] - w[:, -2] >= 0.1)).sum()))
            rows.append(dict(kind=x.kind, game=x.game, player=pl, whole=e[..., 0].mean(), open=e[..., 1].mean(), hidden=(e[..., 0] - e[..., 1]).mean(), seed1=(e[0, :, 0] - e[0, :, 1]).mean(), seed2=(e[1, :, 0] - e[1, :, 1]).mean(), seldom=min(sel)))
        m = np.mean([q[("avg", s, 1000)] for s in (1, 2)], axis=0); tables.setdefault(x.kind, []).append((np.where(T.ok, m, 0), T.visits(m), T.ok.sum(1) > 1))
    d = pd.DataFrame(rows).pivot(index=["kind", "game"], columns="player"); d["fails"] = (d.hidden.net >= .02) & (d.hidden.table < .005); d["unclear"] = (d.hidden.net >= .02) & (d.hidden.table >= .005); d["could"] = d.seldom.table > 0
    print(d.drop(columns=[("seldom", "net"), ("seed1", "table"), ("seed2", "table")]).round(4).to_string())
    for k, x in d.groupby(level=0):
        if k == "G1": continue
        f, u = int(x.fails.sum()), int(x.unclear.sum()); t = tables[k]; a = [np.average(np.abs(t[i][0] - t[j][0]).sum(1)[t[i][2]] / 2, weights=(t[i][1] + t[j][1])[t[i][2]]) for i in range(len(t)) for j in range(i)]
        print(f"{k:4} fails {f}, unclear {u} of {len(x)}: {'HAS the fault' if f >= 5 else 'clean' if f + u <= 1 else 'some'}; could have shown in {int(x.could.sum())}; open error over the table's {np.exp(np.log(x.open.net / x.open.table).mean()):.2f}; tables apart {np.median(a):.3f}")
