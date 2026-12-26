"""Topic 74: the lines, and what an outcome says                                       (Python: C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t74_verdict.py test            every line from both sides and every row, on made-up numbers
    python experiments/t74_verdict.py run [FOLDER]    results/t74-*.csv (or those of used draws in HOME/FOLDER) -> t74-verdicts.json there, and the tables on the screen

A draw COUNTS if all five versions are unsettled. A draw's error: the mean over the seeds of log(NashConv of the averaged strategy over the payoff's mean size under even play), NashConv not under 1e-12 of the range. A ratio: the
geometric mean over draws. BAND: 5% to 95% of 10,000 redrawings of the draws.
UNSETTLES, a version against nothing, counted in draws: `leave` are settled in nothing and not in the version, `come` the other way round. yes: at least half of nothing's settled draws leave and at least twice as many leave as
come. no: a fifth or less leave. Otherwise sizes only.
DEARER, on the draws that count, at 10^7 nodes (the verdict) and at a work of 30 (a sentence about rough answers): dear at 1.25 or more with the band above 1, free at 1.1 or less, easier at 0.85 or less with the band below 1. Otherwise
sizes only, so also at 0.85 or less with a band that holds 1. `free` asks nothing of the band; where the band reaches 1.25 that is said beside it.
P1 is turn-hidden over stakes-hidden, P2 turn-hidden over turn-open: yes at 1.25 or more with the band above 1, no at 1.1 or less.
THE ROW is read from the hidden versions; `stakes-open` is the control and has no word. If no version reaches 1.1, `free` in both counts only if the card changes play: PLAY (t74_runs.py play).
UC's passes have no line. A run that didn't get there enters at the limit.
"""

import json
import math
import sys

sys.dont_write_bytecode = True
import t74_runs as T
import t71_core as C

import numpy as np
import pandas as pd

DEAR, FREE, EASIER = 1.25, 1.1, 0.85
YES, NO = 1.25, 1.1                                                         # P1 and P2
LEAVE, STAY, TWICE = 0.5, 0.2, 2
PLAY = 0.1                                                                  # half the summed difference of exact play after the card, turn against nothing
LIMIT, FLOOR, REPS = 10_000, 1e-12, 10_000

VERSIONS = ("turn-open", "turn-hidden", "stakes-open", "stakes-hidden")
CONTROL = "stakes-open"
SIZES = "sizes only"
P = {"P1": ("turn-hidden", "stakes-hidden"), "P2": ("turn-hidden", "turn-open")}
STANDS, SECRET, STAKES, NEITHER = ("The claim stands in a second family", "What counts is how much hangs on the secret, not the turning. The claim is reworded", "Leduc's cost was its stakes",
                                   "An unsettled chain isn't dearer for it. The claim stays \"seen in poker\"")
EASY, UNSEEN = "Easier: look first at the worth of the decisions before the card", "No verdict: nothing reaches 1.1, and the card changes play too little to have shown anything"


def band(x):
    x = np.asarray(x)
    m = x[np.random.default_rng(74).integers(len(x), size=(REPS, len(x)))].mean(1)
    return [math.exp(q) for q in np.quantile(m, (0.05, 0.95))]


def number(x):
    x = np.asarray(x)
    return dict(value=math.exp(x.mean()), band=band(x), draws=len(x), scatter=float(x.std(ddof=1)))


def word(r):
    v, (lo, hi) = r["value"], r["band"]
    if v >= DEAR:
        return "dear" if lo > 1 else SIZES
    if v <= EASIER:
        return "easier" if hi < 1 else SIZES
    return "free" if v <= FREE else SIZES


def answer(r):
    return ("yes" if r["band"][0] > 1 else SIZES) if r["value"] >= YES else "no" if r["value"] <= NO else SIZES


def unsettles(leave, come, of):
    if of and leave >= LEAVE * of and leave >= TWICE * come:
        return "yes"
    return "no" if leave <= STAY * of else SIZES


def row(turn, stakes, p1, reached=True, play=None):
    """The answer's table. `reached`: whether any version is at 1.1 or more; `play`: the difference of exact play, None if not known"""
    if "easier" in (turn, stakes):
        return EASY + f" (turn: {turn}, stakes: {stakes})"
    if turn == "dear":
        return STANDS if stakes == "free" or p1 == "yes" else SECRET if stakes == "dear" and p1 == "no" else SIZES
    if turn == "free" and stakes == "dear":
        return STAKES
    if turn == stakes == "free":
        return NEITHER if reached else "`free` hangs on t74_runs.py play" if play is None else NEITHER if play > PLAY else UNSEEN
    return SIZES


def beside(turn, stakes, ratio):
    if turn == "yes" and stakes == "no":
        return f"A card that turns the winner makes a game one in which play must mix (or at least one that doesn't settle), and that is what costs: {ratio:.2f} times the error over all draws"
    if turn == stakes == "yes":
        return "Both unsettle: the trait is the secret, not the turning"
    return f"Turning unsettles: {turn}; stakes: {stakes}. Sizes only"


def judge(games, readings, uc, play=None):
    g = games.pivot(index="draw", columns="version")
    assert not g.isna().any().any() and (g.settled.shape[1], len(readings), len(uc)) == (5, len(g) * 5 * 4, len(g) * 5)
    settled = g.settled.astype(bool)
    counted = ~settled.any(axis=1)
    out = dict(draws=len(g), counted=int(counted.sum()), settled={v: int(settled[v].sum()) for v in ("nothing", *VERSIONS)}, unsettles={}, budgets={})
    for v in VERSIONS:
        leave, come, of = int((settled.nothing & ~settled[v]).sum()), int((~settled.nothing & settled[v]).sum()), int(settled.nothing.sum())
        out["unsettles"][v] = dict(word="control" if v == CONTROL else unsettles(leave, come, of), leave=leave, of=of, come=come, of_unsettled=len(g) - of)
    r = readings.merge(games[["draw", "version", "mean_size", "rms", "range"]], on=["draw", "version"])
    low = r.nash_conv <= FLOOR * r.range
    out["readings at the floor"] = int(low.sum())
    r["y"] = np.log(np.maximum(r.nash_conv, FLOOR * r.range))
    for b in ("n1e7", "work30"):
        x = r[r.budget == b]
        e = x.assign(z=x.y - np.log(x.mean_size)).groupby(["draw", "version"]).z.agg(["mean", "std", "size"])
        assert (e["size"] == 2).all()
        t = e["mean"].unstack("version")
        q = x.assign(z=x.y - np.log(x.rms)).groupby(["draw", "version"]).z.mean().unstack("version")
        o = dict(versions={}, seeds_differ_by=float(np.sqrt((e["std"] ** 2).mean())))
        for v in VERSIONS:
            d, s = t[v] - t.nothing, q[v] - q.nothing
            n = number(d[counted])
            o["versions"][v] = dict(word="control" if v == CONTROL else word(n), **n, band_reaches_dear=n["band"][1] >= DEAR, all_draws=number(d), over_rms=number(s[counted]), over_rms_all_draws=number(s))
        for k, (a, c) in P.items():
            n = number((t[a] - t[c])[counted])
            o[k] = dict(word=answer(n), **n, all_draws=number(t[a] - t[c]))
        w = {v: o["versions"][v]["word"] for v in VERSIONS}
        reached = any(o["versions"][v]["value"] >= FREE for v in VERSIONS)
        o["row"] = row(w["turn-hidden"], w["stakes-hidden"], o["P1"]["word"], reached, play)
        out["budgets"][b] = o
    u = {v: out["unsettles"][v]["word"] for v in VERSIONS}
    out["beside"] = beside(u["turn-hidden"], u["stakes-hidden"], out["budgets"]["n1e7"]["versions"]["turn-hidden"]["all_draws"]["value"])
    out["differs_after_the_card"] = play
    p = uc.assign(z=np.log(uc.passes.fillna(LIMIT).astype(float))).pivot(index="draw", columns="version", values="z")
    out["uc"] = dict(passes={v: math.exp(p[v][counted].mean()) for v in ("nothing", *VERSIONS)}, not_reached=uc[uc.passes.isna()].groupby("version").size().to_dict(),
                     over_nothing={v: number((p[v] - p.nothing)[counted]) | dict(all_draws=number(p[v] - p.nothing)) for v in VERSIONS})
    return out


def show(j):
    s = lambda n: f"{n['value']:.3f} ({n['band'][0]:.3f} to {n['band'][1]:.3f})"      # noqa: E731
    print(f"{j['draws']} draws, {j['counted']} count (all five unsettled). Settled: " + ", ".join(f"{v} {n}" for v, n in j["settled"].items()) + f". Readings at the floor: {j['readings at the floor']}")
    print("UNSETTLES")
    for v, u in j["unsettles"].items():
        print(f"  {v:14} {u['word']:10} {u['leave']} of {u['of']} settled draws leave, {u['come']} of {u['of_unsettled']} unsettled ones come in")
    print("  " + j["beside"])
    for b, name in (("n1e7", "10^7 NODES (the verdict)"), ("work30", "WORK 30 (rough answers)")):
        o = j["budgets"][b]
        print(f"{name}: error over nothing's, mean size; two seeds differ by {o['seeds_differ_by']:.2f} (log)")
        for v, n in o["versions"].items():
            print(f"  {v:14} {n['word']:10} {s(n)} on {n['draws']}{', the band reaches dear' if n['word'] == 'free' and n['band_reaches_dear'] else ''}; all draws {s(n['all_draws'])}; over the rms {s(n['over_rms'])}; scatter {n['scatter']:.2f}")
        for k in P:
            print(f"  {k} {' over '.join(P[k])}: {o[k]['word']}, {s(o[k])}; all draws {s(o[k]['all_draws'])}")
        print(f"  ROW: {o['row']}")
    print("UC's passes to 1e-9 (no line): " + ", ".join(f"{v} {n:.0f}" for v, n in j["uc"]["passes"].items()) + f"; not there after {LIMIT}: {j['uc']['not_reached'] or 'none'}")
    for v, n in j["uc"]["over_nothing"].items():
        print(f"  {v:14} {s(n)}; all draws {s(n['all_draws'])}")


def run(folder=None):
    at = C.DATA / "t74" / folder if folder else C.RESULTS
    games, readings, uc = (pd.read_csv(at / f"t74-{x}.csv") for x in ("games", "readings", "uc"))
    play = None
    if (at / "t74-play.csv").exists():
        d = pd.read_csv(at / "t74-play.csv")
        ok = games.groupby("draw").settled.sum() == 0
        d = d[d.draw.map(ok)]
        play = float(d[d.version == "turn-hidden"].differs_after.mean())
        print("beside, on the draws that count:")
        print(d.groupby("version")[["differs_after", "mixed_before", "mixed_after", "worth_before", "worth_after"]].mean().round(3).to_string())
    j = judge(games, readings, uc, play)
    C.write(at / "t74-verdicts.json", json.dumps(j, indent=1) + "\n")
    show(j)


# ---------------------------------------------------------------- made-up numbers


def made(ratios, n=40, noise=0.0, settled=None, passes=None):
    """n draws whose errors over the mean size stand in these ratios to nothing's at both budgets; `noise`: what the draws scatter by, with mean 0. `settled`: {version: draws}, further draws beside the n"""
    rng, g, r, u = np.random.default_rng(1), [], [], []
    more = sorted({d for x in (settled or {}).values() for d in x})
    z = rng.normal(size=(n, 5))
    z = noise * (z - z.mean(0)) / z.std(0)
    for d in [*range(n), *more]:
        for k, v in enumerate(("nothing", *VERSIONS)):
            size = 0.3 * (5 / 3 if v.startswith("stakes") else 1)
            g.append(dict(draw=d, version=v, nodes=6077, places=980, mean_size=size, rms=1.2 * size, range=2.0, settled=int(d in (settled or {}).get(v, ())), cfr_last=0.1))
            u.append(dict(draw=d, version=v, passes=(passes or {}).get(v, 100.0), nash_conv_end=1e-10))
            for b, e in (("work30", 1e-2), ("n1e7", 1e-4)):
                for s in (1, 2):
                    r.append(dict(draw=d, version=v, seed=s, budget=b, touches=1, work=1, nash_conv=e * size * (1 + d % 7) * ratios.get(v, 1.0) * math.exp((z[d, k] if d < n else 0) + 0.1 * (2 * s - 3))))
    return pd.DataFrame(g), pd.DataFrame(r), pd.DataFrame(u)


def test():
    ok = []

    def expect(text, got, want):
        ok.append(got == want)
        print(f"{'ok  ' if ok[-1] else 'FAIL'} {text}: {got}{'' if ok[-1] else f', expected {want}'}")
    j = lambda play=None, **k: judge(*made(**k), play)      # noqa: E731
    one = lambda x, **k: j(ratios={"turn-hidden": x}, **k)["budgets"]["n1e7"]["versions"]["turn-hidden"]["word"]      # noqa: E731
    expect("1.251, 1.249, 1.101, 1.099, 0.851, 0.849", [one(x) for x in (1.251, 1.249, 1.101, 1.099, 0.851, 0.849)], ["dear", SIZES, SIZES, "free", "free", "easier"])
    expect("1.3 and 0.8 with bands that hold 1", [one(x, noise=1.5) for x in (1.3, 0.8)], [SIZES, SIZES])
    expect("both budgets have the same word here", [j(ratios={"turn-hidden": 1.3})["budgets"][b]["versions"]["turn-hidden"]["word"] for b in ("work30", "n1e7")], ["dear", "dear"])
    expect("the value itself", round(j(ratios={"turn-hidden": 1.3}, noise=0.3)["budgets"]["n1e7"]["versions"]["turn-hidden"]["value"], 9), 1.3)
    p = lambda a, b, k: j(ratios={"turn-hidden": a, "stakes-hidden": b, "turn-open": b})["budgets"]["n1e7"][k]["word"]      # noqa: E731
    expect("P1 and P2 at 1.251, 1.249, 1.101, 1.099", [[p(x * 1.3, 1.3, k) for x in (1.251, 1.249, 1.101, 1.099)] for k in P], [["yes", SIZES, SIZES, "no"]] * 2)
    r = lambda t, s, play=None: j(play, ratios={"turn-hidden": t, "stakes-hidden": s})["budgets"]["n1e7"]["row"]      # noqa: E731
    expect("turn dear, stakes free", r(1.3, 1.0), STANDS)
    expect("turn dear, stakes dear, P1 yes", r(1.7, 1.3), STANDS)
    expect("turn dear, stakes between, P1 yes", r(1.6, 1.2), STANDS)
    expect("turn dear, stakes dear, P1 no", r(1.3, 1.3), SECRET)
    expect("turn dear, stakes dear, P1 between", r(1.6, 1.35), SIZES)
    expect("turn dear, stakes between, P1 no", r(1.3, 1.2), SIZES)
    expect("turn free, stakes dear", r(1.0, 1.3), STAKES)
    expect("free, free: without the play, with 0.11, with 0.1", [r(1.0, 1.0), r(1.0, 1.0, 0.11), r(1.0, 1.0, 0.1)], ["`free` hangs on t74_runs.py play", NEITHER, UNSEEN])
    expect("free, free, but turn-open reaches 1.1", judge(*made({"turn-open": 1.2}))["budgets"]["n1e7"]["row"], NEITHER)
    expect("turn between", r(1.2, 1.0), SIZES)
    expect("easier in one", r(0.8, 1.0), EASY + " (turn: easier, stakes: free)")
    expect("unsettles: 5 of 10 leave, 0, 2 and 3 come", [unsettles(5, c, 10) for c in (0, 2, 3)], ["yes", "yes", SIZES])
    expect("unsettles: 4, 3 and 2 of 10 leave", [unsettles(k, 0, 10) for k in (4, 3, 2)], [SIZES, SIZES, "no"])
    x = j(ratios={}, settled={"nothing": range(100, 110), "turn-hidden": [100, 200], "stakes-hidden": range(100, 109), "stakes-open": range(100, 110), "turn-open": range(100, 104)})
    expect("draws, counted, leave, come", (x["draws"], x["counted"], [(x["unsettles"][v]["leave"], x["unsettles"][v]["come"], x["unsettles"][v]["word"]) for v in VERSIONS]), (51, 40, [(6, 0, "yes"), (9, 1, "yes"), (0, 0, "control"), (1, 0, "no")]))
    expect("the sentence beside", x["beside"].split(",")[0], "A card that turns the winner makes a game one in which play must mix (or at least one that doesn't settle)")
    expect("both unsettle", beside("yes", "yes", 1), "Both unsettle: the trait is the secret, not the turning")
    expect("turning unsettles, stakes between", beside("yes", SIZES, 1), f"Turning unsettles: yes; stakes: {SIZES}. Sizes only")
    x = j(ratios={}, passes={"turn-hidden": 200.0, "stakes-hidden": float("nan")})["uc"]
    expect("UC twice, and never", (round(x["over_nothing"]["turn-hidden"]["value"], 6), round(x["over_nothing"]["stakes-hidden"]["value"], 6), x["not_reached"]), (2.0, 100.0, {"stakes-hidden": 40}))
    lo, hi = band([(-1) ** k * 0.5 for k in range(160)])
    expect("the band of 160 values +-0.5 is exp(+-1.645 * 0.5 / sqrt(160))", (abs(math.log(hi) - 0.065) < 0.004, abs(math.log(lo) + 0.065) < 0.004), (True, True))
    print(f"{sum(ok)} of {len(ok)} hold")
    return all(ok)


if __name__ == "__main__":
    if sys.argv[1:] != ["test"] and (sys.argv[1:2] != ["run"] or len(sys.argv) > 3):
        sys.exit(__doc__)
    T.begin("verdict " + " ".join(sys.argv[1:]))
    with C.lock(20):                                                        # one process of topic 74 at a time
        good = test() if sys.argv[1] == "test" else run(*sys.argv[2:])
    sys.exit(good is False)
