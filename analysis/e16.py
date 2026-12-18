"""E16: the three open questions after E15

    python analysis/e16.py      (writes results/e16-tables.md)

margin      Why `/gain` needed C = 0.3: the cycling infosets on E12's cycle game
            (`lab cycle`, analysis/e16_cycle.py) with the plain fit's k and the projected
            one; the screen of `/gainp:10:C` on the 192 mixed games; `/gainp:10:0.6` on the
            hard and stalled games.
losses      Where `/gain:10:0.3` lost on the big games: the iterate against the average at
            the restart checks, and `leduc:ranks=10:table=7`'s late iterates (`lab cycle`).
drift       pokesim's e10 under the quarter without restarts (the driver's POKESIM_DRIFT and
            POKESIM_SHRINK checks, analysis/e16_drift.py): who drifts, and what shrinking
            regret sums does from 1,400 iterations.
oracle      The support oracle on the 34 stalled games (analysis/e16_oracle.py).
Ratios are geometric means of NashConv (log10 of the better of the average or restart point
and the last iterate, floored at -15), below 1 in the rule's favour.
"""

import contextlib
import gzip
import importlib.util
import io
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e15_analysis", HERE / "e15.py")
e15a = importlib.util.module_from_spec(spec)
sys.modules["e15_analysis"] = e15a
spec.loader.exec_module(e15a)
sys.path.insert(0, str(HERE))
import e16_cycle  # noqa: E402

RESULTS = e15a.RESULTS
T = e15a.T
GAINP = {f"pdcfr+/gainp:10:0.6{T}": "gainp, 0.6", f"pdcfr+/gainp:10{T}": "gainp, 0.8", f"pdcfr+/gainp:10:0.9{T}": "gainp, 0.9"}
e15a.NAMES.update(GAINP)
GP = f"pdcfr+/gainp:10:0.6{T}"
PACKED = ["e16-mixed.csv", "e16-hard.csv", "e16-long.csv", "e16-fresh.csv", "e16-fresh-events.csv", "e16-oracle.csv", "e16-oracle-compare.csv"]


def csv(name):
    """A results CSV, or its gzipped copy"""
    raw = RESULTS / name
    return pd.read_csv(raw if raw.exists() else Path(f"{raw}.gz"))


def margin(out):
    out += ["## Why the gain's margin is so tight", ""]
    d = e16_cycle.per_infoset(*e16_cycle.load(RESULTS / "e16" / "cycle-skew.csv"))
    d2 = e16_cycle.per_infoset(*e16_cycle.load(RESULTS / "e16" / "cycle-skew-p.csv"))
    out += ["**The infosets that swing with period two** on `leduc+skew:2:883+drop:0.25:838` from 30,000 iterations (40 more): "
            "the model's ratio g (1 + 2 theta) / 2, above 1 where it says the infoset cycles, with the gain's running k (plain fit), "
            "k fitted over the window by the plain fit, and k projected through the normalisation.", "",
            "| Rule | Infoset | Player | Actions | Swing (L1) | S | theta | Ratio, running k | Ratio, plain fit | Ratio, projected |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for rule in ["pdcfr+", "pdcfr+/gain:10"]:
        x = d[(d.rule == rule) & d.cycling].sort_values("regret_size", ascending=False)
        for _, r in x.iterrows():
            out.append(f"| `{rule if rule == 'pdcfr+' else rule + ':0.8'}` | {r.infoset} | {r.player} | {r.actions} | {r.swing:.4f} | {r.S:.3g} | {r.theta:.2f} | "
                       f"{'' if np.isnan(r.ratio_run) else f'{r.ratio_run:.2f}'} | {r.ratio_cycle:.2f} | {r.ratio_proj:.2f} |")
    out.append("")
    out += ["**The last iterate there at 30,000 iterations, by margin and fit** (NashConv over the range; infosets swinging with period two):", "",
            "| Rule | NashConv | Swinging infosets |", "|---|---|---|"]
    nash = {}
    for path in [RESULTS / "e16" / "cycle-skew-log.txt"]:
        if path.exists():
            for line in path.read_text().splitlines():
                parts = line.split(": last iterate's NashConv ")
                if len(parts) == 2:
                    nash[parts[0].split(" ", 1)[1]] = parts[1].split(" ")[0]
    for x in (d, d2):
        for rule, y in x.groupby("rule", sort=False):
            out.append(f"| `{rule}` | {nash.get(rule, '')} | {int(y.cycling.sum())} |")
    out.append("")
    rules = [e15a.CHOSEN, e15a.QUARTER, e15a.GAIN, f"pdcfr+/gain:10:0.5{T}", f"pdcfr+/gain:10:0.7{T}"] + list(GAINP)
    (a, b), q = e15a.mixed_halves(["e13-mixed.csv", "e15-mixed.csv", "e16-mixed.csv"], rules)
    e15a.table(out, q.loc[list(a)], "**The 192 mixed games at 5,000 iterations, half A** (the screen of C)", (e15a.CHOSEN, e15a.QUARTER, e15a.GAIN))
    e15a.table(out, q.loc[list(b)], "**Half B**", (e15a.CHOSEN, e15a.QUARTER, e15a.GAIN))
    small = [e15a.CHOSEN, e15a.QUARTER, e15a.SWITCH, e15a.GAIN, GP]
    hard = e15a.scored(["e12-long.csv", "e12-quarter-hard.csv", "e13-hard.csv", "e15-hard.csv", "e16-hard.csv"])
    e15a.table(out, e15a.at_budget(hard, {g: 100_000 for g in dict.fromkeys(e15a.e12a.e12.HARD)}, small),
               "**The 14 hard games at 100,000 iterations**", (e15a.CHOSEN, e15a.QUARTER, e15a.GAIN))
    long = e15a.scored(["e11-long.csv", "e12-quarterlong.csv", "e13-long.csv", "e15-long.csv", "e16-long.csv"])
    e15a.table(out, e15a.at_budget(long, {g: 50_000 for g in sorted(set(e15a.read("e13-long.csv").game))}, small),
               "**E11's 69 stalled games at 50,000 iterations**", (e15a.CHOSEN, e15a.QUARTER, e15a.GAIN))


def fresh(out):
    out += ["## The projected gain on the 18 fresh big games", ""]
    rules, against = [e15a.CHOSEN, e15a.QUARTER, e15a.SWITCH, e15a.GAIN, GP], (e15a.CHOSEN, e15a.QUARTER, e15a.SWITCH, e15a.GAIN)
    d = e15a.scored(["e14-fresh.csv", "e15-fresh2.csv", "e15-gainfresh.csv", "e16-fresh.csv"])
    six = e15a.at_budget(d, e15a.e14a.FRESH, rules)
    twelve = e15a.at_budget(d, e15a.FRESH2, rules)
    e15a.table(out, pd.concat([six, twelve]), "**The 18 fresh big games at their budgets** (E11's six big games not run)", against)
    e15a.per_game(out, pd.concat([six, twelve]), {**e15a.e14a.FRESH, **e15a.FRESH2})


def losses(out):
    out += ["## Where the gain lost on the big games", "",
            "At the restart checks (more than 100 iterations since the last restart): the median of the last iterate's NashConv over the "
            "average's since the restart, and the average's, by stretch of the run.", "",
            "| Game | Rule | Restarts | Last | Steps | Iterate / average | Average |", "|---|---|---|---|---|---|---|"]
    e = pd.concat([pd.read_csv(RESULTS / f) for f in ["e15-fresh2-events.csv.gz", "e15-gainfresh-events.csv.gz", "e15-big-events.csv.gz",
                                                      "e12-big-events.csv.gz", "e13-big-events.csv.gz"]])
    names = {e15a.CHOSEN: "R/sparse", e15a.QUARTER: "quarter", e15a.SWITCH: "switch", e15a.GAIN: "gain, 0.3"}
    for game in ["leduc:ranks=10:table=7", "liars-dice:sides=7", "leduc:ranks=9+mistake:10:0.5", "liars-dice:dice=2-1:sides=4"]:
        for rule, name in names.items():
            x = e[(e.game == game) & (e.rule == rule)].drop_duplicates(["step", "kind", "count"])
            if not len(x):
                continue
            rs = x[x.kind != "check"]
            c = x[(x.kind == "check") & x.average.notna() & (x["count"] > 100)]
            for lo, hi in [(0, 5000), (5000, 15000), (15000, 30000), (30000, 60000)]:
                y = c[(c.step >= lo) & (c.step < hi)]
                if len(y):
                    out.append(f"| `{game}` | {name} | {len(rs)} | {rs.step.max()} | {lo:,} to {hi:,} | {np.median(y.iterate / y.average):.2f} | {np.median(y.average):.1e} |")
    out.append("")
    # only the infosets whose strategy moves more than 1e-6 in a step of the window are kept
    d = e16_cycle.per_infoset(*e16_cycle.load(RESULTS / "e16" / "cycle-table7-moving.csv.gz"))
    out += ["**`leduc:ranks=10:table=7` from 40,000 iterations** (40 more; `lab cycle`). The infosets whose strategy moves most in one step "
            "(L1), with its return over two steps (back; a cycle of period two returns), their gain's scale theta and the model's ratio.", "",
            "| Rule | Last iterate | Infoset | Player | Actions | Swing | Back / swing | S | theta | cf reach | Ratio, running k | Ratio, plain fit | Ratio, projected |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    nash = {}
    for line in (RESULTS / "e16" / "cycle-table7-log.txt").read_text().splitlines():
        parts = line.split(": last iterate's NashConv ")
        if len(parts) == 2:
            nash[parts[0].split(" ", 1)[1]] = parts[1].split(" ")[0]
    for rule, x in d.groupby("rule", sort=False):
        for _, r in x.sort_values("swing", ascending=False).head(6).iterrows():
            out.append(f"| `{rule.split('/restart')[0]}` | {nash.get(rule, '')} | {r.infoset} | {r.player} | {r.actions} | {r.swing:.1e} | {r.back / r.swing:.2f} | "
                       f"{r.S:.3g} | {r.theta:.2f} | {r.cf_reach:.1e} | {r.ratio_run:.2f} | {r.ratio_cycle:.2f} | {r.ratio_proj:.2f} |")
    out.append("")


SHRINK = {"left alone": "drift-P25.txt", "crawling, times 0.1": "shrink-P25-0.1.txt", "crawling, times 0.3": "shrink-P25-0.3.txt",
          "settled, times 0.1": "shrink-P25-0.1-settled.txt", "all, times 0.1": "shrink-P25-0.1-all.txt"}


def drift(out):
    import re
    out += ["## pokesim's e10: what the drift follows", "", "The quarter without restarts (`--algorithm pdcfr+ --predict-scale 0.25`) from 1,000 "
            "iterations (T). The drift check (`POKESIM_DRIFT=2000`) records from T+100 the infosets whose plans moved most; `analysis/e16_drift.py`:", "", "```"]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        import e16_drift
        e16_drift.main(RESULTS / "e16-e10" / "drift-P25.csv")
    out += buf.getvalue().rstrip().splitlines() + ["```", ""]
    out += ["**Shrinking regret sums** (`POKESIM_SHRINK=F`): at T+400 an infoset set's regrets and last instant regrets are multiplied by F, "
            "which keeps their strategies and makes their next steps 1/F times as long. Crawling: moved straight (cosine above 0.9) and without "
            "slowing over T to T+400, own reach above 1e-3. Settled: as many, as well reached, that moved less than 1e-4. NashConv of the iterate:", ""]
    head = {}
    vals = {}
    for name, f in SHRINK.items():
        text = (RESULTS / "e16-e10" / f).read_text()
        v = {}
        for line in text.splitlines():
            m = re.match(r"\s+iterate T\+(\d+)(?:\+(\d+))?: NashConv ([0-9.e+-]+)", line)
            if m:
                v[int(m.group(1)) + (int(m.group(2)) if m.group(2) else 0)] = float(m.group(3))
            if line.startswith("shrink check"):
                head[name] = line.split(": ", 1)[1]
        vals[name] = v
    marks = [400, 500, 700, 1000, 1300, 1500, 1700, 1900, 2100]
    out += ["| Infosets | " + " | ".join(f"T+{k:,}" for k in marks) + " |", "|---|" + "---|" * len(marks)]
    for name, v in vals.items():
        out.append(f"| {name} | " + " | ".join(f"{v[k]:.2e}" if k in v else "" for k in marks) + " |")
    out += [""] + [f"- {name}: {h}" for name, h in head.items()] + [""]


def oracle(out):
    out += ["## The support oracle on the 34 stalled games", "",
            "PDCFR+ for 20,000 iterations on each game, and on the game cut down to the actions the LP's equilibrium plays or ties where its "
            "own player reaches (E12's oracle): the least NashConv over the range (last iterate or average, every 50 iterations) of the run on "
            "the game, and of the cut-down run in the full game and in the cut-down game (best responses with the kept actions only). "
            "`Unique`: every sequence's range over the equilibria is a point (E12's notion; E9's, the infosets both players reach, holds on the "
            "same one game). `Ranges kept`: each kept sequence's range over the cut-down game's equilibria equals its range over the full game's "
            "(a bounding box: a wider one shows the cut adds equilibria, an equal one doesn't show it adds none).", ""]
    d = csv("e16-oracle-compare.csv").merge(csv("e16-oracle.csv")[["game", "cut_same", "sequences", "cut", "plan_unique"]], on="game")
    for col in ("uncut", "cut_full", "cut_cut"):
        d[col] = d[col].clip(lower=1e-15)
    # spurious: the cut-down run converges in the cut-down game to a point the full game's
    # best responses beat by 10 times or more
    d["spurious"] = (d.cut_full > 10 * d.cut_cut) & (d.cut_full > 1e-11)
    d["helps"] = ~d.spurious & (d.cut_full < d.uncut / 10)
    d["kind"] = np.where(d.spurious, "finds an equilibrium the game lacks", np.where(d.helps, "helps", "no faster"))
    out += ["| Cut-down run | Games | Unique | Ranges kept | Uncut run at 1e-13 or below |", "|---|---|---|---|---|"]
    for kind, x in d.groupby("kind"):
        out.append(f"| {kind} | {len(x)} | {int(x.plan_unique.sum())} | {int(x.cut_same.sum())} | {int((x.uncut <= 1e-13).sum())} |")
    out += ["", "| Game | Sequences (larger player) | Sequences cut (both) | Unique | Ranges kept | Uncut | Cut, full game | Cut, cut-down game |", "|---|---|---|---|---|---|---|---|"]
    for _, r in d.sort_values(["spurious", "sequences"]).iterrows():
        out.append(f"| `{r.game}` | {r.sequences} | {r.cut} | {'yes' if r.plan_unique else 'no'} | {'yes' if r.cut_same else 'no'} | "
                   f"{r.uncut:.1e} | {r.cut_full:.1e} | {r.cut_cut:.1e} |")
    out.append("")


def main():
    out = ["# E16 tables", ""]
    for part in (margin, fresh, losses, drift, oracle):
        try:
            part(out)
        except FileNotFoundError as e:
            out += [f"({part.__name__}: missing {e.filename})", ""]
    (RESULTS / "e16-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    for name in PACKED:
        raw = RESULTS / name
        packed = Path(f"{raw}.gz")
        if raw.exists():
            if packed.exists():
                with gzip.open(packed, "rb") as g:
                    if g.read() == raw.read_bytes():
                        continue
            with open(raw, "rb") as f, gzip.open(packed, "wb") as g:
                shutil.copyfileobj(f, g)
    print("\n".join(out))


if __name__ == "__main__":
    main()
