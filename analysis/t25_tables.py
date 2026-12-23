"""Topic 25: the tables. python analysis/t25_tables.py  ->  results/t25-tables.md"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RESULTS = Path(__file__).resolve().parent.parent / "results"
sys.path.insert(0, str(RESULTS.parent / "experiments"))
import t25_curve as T  # noqa: E402

OUT, USE, B = [], 1e-6, 10000


def say(x=""):
    OUT.append(x)


def table(head, rows):
    say("| " + " | ".join(head) + " |")
    say("|" + "---|" * len(head))
    for r in rows:
        say("| " + " | ".join(str(x) for x in r) + " |")
    say()


pct = lambda x: f"{100 * np.mean(x):.1f}%"
fam = lambda s: s.str.split("[:+]", regex=True).str[0]


def iv(d, f, d_=2, seed=0):
    """95% interval of f over games drawn again, both players of a game together"""
    rng, groups = np.random.default_rng(seed), [x for _, x in d.groupby("game").indices.items()]
    n, v = len(groups), []
    for _ in range(2000):
        v.append(f(d.iloc[np.concatenate([groups[i] for i in rng.integers(0, n, n)])]))
    lo, hi = np.nanquantile(v, [0.025, 0.975])
    return f"{lo:.{d_}f} to {hi:.{d_}f}"


c = pd.read_csv(RESULTS / "t25-curves.csv.gz", dtype={"when": str})
o = pd.read_csv(RESULTS / "t04-reveal.csv.gz", dtype={"when": str})
o = o[o.what == "all"].rename(columns={"G_min": "G04", "dv": "dv04"})
c = c.merge(o[["game", "player", "when", "G04", "dv04"]], on=["game", "player", "when"], how="left")
c["family"] = fam(c.game)
c["use"] = (c.G04 > USE) & (c.dv04 > USE)
c["straight"] = c.use & (c.G04 - c.dv04 <= USE)
bends = c.bends.map(json.loads)
c["p1"] = [b[0] if b else 1.0 for b in bends]
c["last"] = [b[-1] if b else 0.0 for b in bends]
c["star"] = c.dv / c.G
c["s"] = c.p1 / c.star


def height(r):
    a, q = r.v0, 0.0                                                                  # walk along the pieces up to p*
    b, sl = json.loads(r.bends) + [1.0], json.loads(r.slopes)
    for e, d in zip(b, sl):
        e = min(e, r.star)
        if e > q:
            a, q = a + (e - q) * d, e
    return (a - r.v0) / r.dv


c["h"] = [height(r) if r.use else np.nan for r in c.itertuples()]
c["h2"] = (c.h - c.star) / (1 - c.star)
c["n"] = c.pieces - 1

say("# Topic 25: the revelation curve")
say()
say("v(p): the value of the game in which a player sees the hidden state with probability p, by a private coin tossed before the game. Over the payoff range.")
say()
say("## P1: the curve against topic 04 and against the game with the coin")
say()
rows = []
for w in ("root", "late", "e1"):
    x = c[c["which"] == w]
    rows.append([w, len(x), int(x.use.sum()), f"{(x.G - x.G04).abs().max():.1e}", f"{(x.G_any - x.G04).abs().max():.1e}", int(((x.G - x.G04).abs() > 1e-7).sum()), f"{(x.dv - x.dv04).abs().max():.1e}", f"{(x.v0 - x.v04).abs().max():.1e}",
                 f"{x.grid_off.max():.1e}", f"{x.grid_convex.max():.1e}", f"{x.grid_fall.max():.1e}", f"{x.gap.max():.1e}"])
table(["Shown", "Cases", "Usable", "Slope at 0 against G_min, largest difference", "the same with the least slope of any line through v(0)", "Over 1e-7", "dv against topic 04", "v(0) against topic 04", "Curve against the game with the coin, 21 values of p", "Largest second difference there", "Largest fall there", "Line above its LP value"], rows)
x = c[(c.G - c.G04).abs() > 1e-7]
if len(x):
    say(f"{len(x)} cases are over 1e-7, all with a slope above topic 04's G_min: {bool((x.G > x.G04).all())}. The largest: " + "; ".join(f"{r.game} P{r.player} {r.which} {r.G:.6f} against {r.G04:.6f}" for r in x.assign(e=(x.G - x.G04).abs()).nlargest(3, "e").itertuples()) + ".")
    say()

f = RESULTS / "t25-slack.csv.gz"
if f.exists():
    x = pd.read_csv(f)
    say("Those cases again, with topic 04's own LP and less slack in the opponent's equilibrium set:")
    say()
    table(["Slack", "Cases", "Slope minus G_min, median", "largest", "over 1e-7"], [[k[2:], len(x), f"{(x.slope - x[k]).median():.1e}", f"{(x.slope - x[k]).abs().max():.1e}", int(((x.slope - x[k]).abs() > 1e-7).sum())] for k in x.columns if k[:2] == "G_"])

root = c[(c["which"] == "root") & c.use]
bent = root[~root.straight]
say("## P2: all at once or in steps?")
say()
say(f"{len(root)} usable root cases, {int(root.straight.sum())} of them straight lines. s = first bend / p*; h = height at p* over dv; h' = (h - p*) / (1 - p*).")
say()
rows = []
for name, x in (("**without straight lines**", bent), ("with them", root)):
    rows.append([name, len(x), f"**{x.s.median():.3f}** ({iv(x, lambda y: y.s.median())})", f"{x.s.quantile(.1):.2f} to {x.s.quantile(.9):.2f}", f"{x.h.median():.3f} ({iv(x, lambda y: y.h.median())})", f"{x.h2.median():.3f} ({iv(x, lambda y: y.h2.median())})" if name[0] == "*" else "",
                 f"{x.star.median():.2f}", f"{x.p1.median():.3f}", f"{x['last'].median():.2f}", f"{x.n.median():.0f}, {x.n.max()}"])
table(["Cases", "Number", "Median s", "10% to 90%", "Median h", "Median h'", "Median p*", "Median first bend", "Median last bend", "Bends, median and most"], rows)
rows = []
for f, x in bent.groupby("family"):
    rows.append([f, len(x), f"{x.s.median():.2f}", f"{x.h.median():.2f}", f"{x.h2.median():.2f}", f"{x.star.median():.2f}", f"{x.p1.median():.3f}", f"{x['last'].median():.2f}", f"{x.n.median():.0f}", pct(x.n == 1)])
table(["Family", "Cases", "Median s", "h", "h'", "p*", "First bend", "Last bend", "Bends", "One bend only"], rows)
rows = [[f"{k}", len(x), f"{x.s.median():.2f}", f"{x.h.median():.2f}", f"{x.h2.median():.2f}"] for k, x in bent.groupby(pd.cut(bent.n, [0, 1, 2, 4, 8, 1000], labels=["1", "2", "3 to 4", "5 to 8", "more"]), observed=True)]
table(["Bends", "Cases", "Median s", "h", "h'"], rows)
say(f"First bend below 0.01 on {pct(bent.p1 < .01)} of cases, below 0.1 on {pct(bent.p1 < .1)}. Rank correlations over the bent cases: s with the number of bends {spearmanr(bent.s, bent.n)[0]:.2f}, h' with it {spearmanr(bent.h2, bent.n)[0]:.2f}, s with p* {spearmanr(bent.s, bent.star)[0]:.2f}, "
    f"h' with p* {spearmanr(bent.h2, bent.star)[0]:.2f}, s with h' {spearmanr(bent.s, bent.h2)[0]:.2f}.")
say()

say("How small a bend counts: the root cases without straight lines again, leaving out bends that change the curve by at most this much.")
say()


def coarser(r, tol):
    """s and the number of bends when lines whose absence raises the curve by at most tol are left out"""
    b, sl, a, L = [0.0] + json.loads(r.bends), json.loads(r.slopes), r.v0, []
    for i, (q, k) in enumerate(zip(b, sl)):
        a += q * (sl[i - 1] - k) if i else 0
        L.append((a, k))
    T.SEEN, old = tol, T.SEEN
    P = T.envelope(L)
    T.SEEN = old
    return min(1.0, (P[1][0] if len(P) > 1 else 1.0) / r.star), len(P) - 1


rows = []
for name, tol in (("1e-9 of the range (as above)", lambda r: 1e-9), ("1e-6 of the range", lambda r: 1e-6), ("0.1% of dv", lambda r: 1e-3 * r.dv), ("1% of dv", lambda r: 1e-2 * r.dv), ("5% of dv", lambda r: 5e-2 * r.dv)):
    v = np.array([coarser(r, tol(r)) for r in bent.itertuples()])
    rows.append([name, f"{np.median(v[:, 0]):.2f}", f"{np.median(v[:, 1]):.0f}", pct(v[:, 1] == 1)])
table(["Left out", "Median s", "Median number of bends", "One bend only"], rows)
q = o[o.when == "0"].copy()
g = pd.read_csv(RESULTS / "t04-games.csv.gz").set_index("game")
size = np.array([g.loc[r.game, f"seqs_p{3 - r.player}"] for r in bent.itertuples()])
say(f"Rank correlation with the number of the opponent's sequences: s {spearmanr(bent.s, size)[0]:.2f}, h' {spearmanr(bent.h2, size)[0]:.2f}, number of bends {spearmanr(bent.n, size)[0]:.2f}.")
say()

say("## P3: late against early information")
say()
R = root.set_index(["game", "player"])
rows = []
rng = np.random.default_rng(0)
for name, x in (("**latest reveal in the last third**", c[c["which"] == "late"]), ("beyond two thirds only", c[(c["which"] == "late") & (pd.to_numeric(c.when, errors="coerce") / c.D > 2 / 3 + 1e-9)]), ("last decision (e1)", c[c["which"] == "e1"])):
    x = x[x.use & np.array([k in R.index for k in zip(x.game, x.player)])].copy()
    q = R.loc[list(zip(x.game, x.player))]
    for k in ("s", "h", "h2", "n", "star", "straight"):
        x[k + "_r"] = q[k].to_numpy()
    y = x[~x.straight & ~x.straight_r.astype(bool)].reset_index(drop=True)
    other = []
    for _ in range(400):
        i = rng.permutation(len(y))
        ok = y.game.to_numpy() != y.game.to_numpy()[i]
        other.append([np.median(np.abs(y[k].to_numpy() - y[k + "_r"].to_numpy()[i])[ok]) for k in ("s", "h", "h2")])
    other = np.mean(other, 0)
    f = lambda k: lambda z: (z[k] - z[k + "_r"]).abs().median()
    rows.append([name, len(x), len(y), y.game.nunique(), f"**{f('s')(y):.3f}** ({iv(y, f('s'))})", f"{other[0]:.3f}", f"{(y.s - y.s_r).median():+.3f}", f"{y.s.median():.2f}, {y.s_r.median():.2f}", f"{spearmanr(y.s, y.s_r)[0]:.2f}", f"{f('h')(y):.3f}, {other[1]:.3f}", f"{f('h2')(y):.3f}, {other[2]:.3f}", f"{y.h2.median():.2f}, {y.h2_r.median():.2f}", f"{y.n.median():.0f}, {y.n_r.median():.0f}", f"{y.star.median():.2f}, {y.star_r.median():.2f}"])
floor = []
for name, w in (("latest reveal in the last third", "late"), ("last decision (e1)", "e1")):
    x = c[(c["which"] == w) & c.use & ~c.straight & np.array([k in R.index for k in zip(c.game, c.player)])].copy()
    q = R.loc[list(zip(x.game, x.player))]
    x["s_r"], x["h2_r"], x["st"] = q.s.to_numpy(), q.h2.to_numpy(), q.straight.to_numpy()
    x = x[~x.st.astype(bool)].reset_index(drop=True)
    k, e = x[x.s_r >= .1], (x.s - x.s_r).abs()
    floor.append([name, len(x), pct((x.s < .1) & (x.s_r < .1)), f"{len(k)}, {(k.s - k.s_r).abs().median():.2f}", pct(e > .15), pct(e > .3), f"{(x.h2 - x.h2_r).median():+.2f} ({iv(x, lambda z: (z.h2 - z.h2_r).median())})", pct(x.h2 > x.h2_r)])
table(["Late case", "Usable pairs", "Without straight lines", "Games", "Median difference of s", "the same against another game's root", "Median s late minus root", "Median s: late, root", "Rank correlation of s", "Median difference of h; against another game", "of h'; against another game", "Median h': late, root", "Bends: late, root", "p*: late, root"], rows)

say("Is that the same shape, or is s near 0 both times?")
say()
table(["Late case", "Pairs", "Both s below 0.1", "Pairs with s at the root of 0.1 or more, and median difference there", "Difference over 0.15", "over 0.3", "h' late minus root, median", "h' higher when late"], floor)



def height(r, p):
    """(v(p) - v(0)) / dv"""
    b, sl = [0.0] + json.loads(r.bends) + [1.0], json.loads(r.slopes)
    return sum(max(0.0, min(hi, p) - lo) * k for lo, hi, k in zip(b, b[1:], sl)) / r.dv


say("What a chance p of a leak already gives, as a share of what seeing it always gives (medians, without straight lines; a straight line would give p). Matched pairs only in the second half.")
say()
P, rows = (.01, .05, .1, .25, .5), []
for name, w in (("root", "root"), ("latest reveal in the last third", "late"), ("last decision (e1)", "e1")):
    x = c[(c["which"] == w) & c.use & ~c.straight]
    rows.append([name, len(x), *[f"{np.median([height(r, p) for r in x.itertuples()]):.2f}" for p in P], pct([abs(json.loads(k)[-1]) < 1e-7 for k in x.slopes])])
    if w != "root":
        y = c[(c["which"] == "root") & c.use & ~c.straight].merge(x[["game", "player"]], on=["game", "player"])
        rows.append([f"root of the same {len(y)} games and players", len(y), *[f"{np.median([height(r, p) for r in y.itertuples()]):.2f}" for p in P], pct([abs(json.loads(k)[-1]) < 1e-7 for k in y.slopes])])
table(["Shown", "Curves", *[f"p = {p}" for p in P], "Flat at the end"], rows)

f = RESULTS / "t25-loss.csv.gz"
if f.exists():
    say("## P4: is the opponent's G a ceiling on the loss of determinized play?")
    say()
    d = pd.read_csv(f)
    for name, x in (("New games", d), ("Topic 04's games", pd.read_csv(RESULTS / "t25-old.csv.gz"))):
        w = x.loc[x.groupby(["game", "player"]).loss_fixed.idxmax()].copy()
        w["family"] = fam(w.game)
        w["over"] = w.loss_fixed - w.G_opp > 1e-7
        w["ratio"] = w.loss_fixed / w.G_opp.clip(lower=1e-300)
        w["counts"] = w.loss_fixed > USE
        say(f"**{name}:** {w.game.nunique()} games, {len(w)} pairs, {int(w.counts.sum())} with a loss above 1e-6; {int(w.over.sum())} break the ceiling" + (f", **{100 * w.over.sum() / w.counts.sum():.1f}%** ({iv(w, lambda y: 100 * y.over.sum() / max(1, y.counts.sum()), 1)}%) of those with a loss." if w.counts.any() else "."))
        say()
        table(["Family", "Games", "Pairs", "Loss above 1e-6", "Break the ceiling", "Largest loss over the opponent's G", "Median of it", "Loss, median", "Loss over the player's own G: over 1"],
              [[a, y.game.nunique(), len(y), int(y.counts.sum()), int(y.over.sum())] + ([*["no G" if v > 1e6 else f"{v:.2f}" for v in (y.ratio[y.counts].max(), y.ratio[y.counts].median())], f"{y.loss_fixed[y.counts].median():.1e}", pct(y.loss_fixed[y.counts] > y.G_own[y.counts] + 1e-7)] if y.counts.any() else ["", "", "", ""]) for a, y in list(w.groupby("family")) + [("all", w)]])
        if w.over.any():
            table(["Breaks", "Player", "Loss", "Opponent's G", "Own G", "Equilibrium, ties", "Variants that break"],
                  [[r.game, r.player, f"{r.loss_fixed:.4g}", f"{r.G_opp:.4g}", f"{r.G_own:.4g}", f"{r.profile}, {r.ties}", f"{int((x[(x.game == r.game) & (x.player == r.player)].loss_fixed - r.G_opp > 1e-7).sum())} of 8"] for r in w[w.over].sort_values("loss_fixed", ascending=False).itertuples()])

        if "fusion" in x:
            x, w = x.copy(), w.copy()
            off = (x.v_less_V + x.fusion - x.gift - x.loss_fixed).abs().max()
            y = w[w.counts]
            say(f"The parts, loss = (v - V) + F - D, V the value when both see everything, F fusion, D the opponent's gift ({len(x)} losses): off by at most {off:.1e}. v - V exceeds the opponent's G by at most {(x.v_less_V - x.G_opp).max():.1e}, "
                f"the loss exceeds G + F by at most {(x.loss_fixed - x.G_opp - x.fusion).max():.1e}. Among the {len(y)} pairs with a loss: F <= D, where the ceiling G is proved, on {pct(y.fusion <= y.gift + 1e-12)}; F = 0 on {pct(y.fusion < 1e-12)}; "
                f"loss over G + F, median {(y.loss_fixed / (y.G_opp + y.fusion)).median():.2f}, largest {(y.loss_fixed / (y.G_opp + y.fusion)).max():.2f}; loss over F, median {(y.loss_fixed / y.fusion.clip(lower=1e-300))[y.fusion > 1e-9].median():.2f}.")
            say()

c.drop(columns=["seconds"], errors="ignore").to_csv(RESULTS / "t25-shapes.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
(RESULTS / "t25-tables.md").write_text("\n".join(OUT).rstrip() + "\n", encoding="utf-8", newline="\n")
