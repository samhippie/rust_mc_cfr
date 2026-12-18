"""E14: four rules on pokesim's endgames e8 to e10 at equal work

    python analysis/e14_endgames.py      (reads results/e14-endgames/ and e15-endgames/, writes
                                         results/e15-endgames.md; E14's table is results/e14-endgames.md)

Work is iterations plus restart checks (pokesim-mccfr's counter). The score is nash_conv_best
(the best of the average, the last iterate and the restart point) at the last check at or
before each work mark.
"""

from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parent.parent / "results"
RULES = {"P": "PDCFR+", "R": "R/sparse", "R25": "R, scale 0.25", "DCFR": "DCFR",
         # E15's, in results/e15-endgames/ (experiments/e15_endgames.py)
         "S": "R, switch 0.25:3", "W": "R, warm-up 100", "RT": "R + trend", "R25T": "R, scale 0.25, + trend",
         "G": "R + gain 10:0.3", "PG": "PDCFR+ + gain 10:0.3"}
POINTS = [60, 120, 240, 480, 1000, 2000, 3000]


def load(path):
    lines = path.read_text().splitlines()
    head = next(i for i, l in enumerate(lines) if l.startswith("work,"))
    rows = [l for l in lines[head + 1:] if l[:1].isdigit()]
    cols = [c.strip() for c in lines[head].split(",")]
    d = pd.DataFrame([[float(x) for x in r.split(",")] for r in rows], columns=cols)
    info = next(l for l in lines if l.startswith("tree of"))
    return d, info


def main():
    out = ["# E14 and E15: pokesim endgames at equal work", "", "nash_conv_best at the last check at or before each work (iterations plus checks; up to 5 over for runs that stop at 3,001); the lowest per column in bold.", ""]
    for game in ["e8", "e9", "e10"]:
        logs = {r: next((path for d in ("e14-endgames", "e15-endgames") if (path := R / d / f"{game}-{r}.txt").exists()), None) for r in RULES}
        runs = {r: load(path) for r, path in logs.items() if path is not None and "peak memory" in path.read_text()}
        out += [f"**{game}**: {runs['P'][1]}", "", "| Rule | " + " | ".join(f"{w:,}" for w in POINTS) + " | iterations | restarts | train s |",
                "|---|" + "---|" * (len(POINTS) + 3)]
        vals = {r: [d[d.work <= w + 5].nash_conv_best.iloc[-1] if (d.work <= w + 5).any() else float("nan") for w in POINTS] for r, (d, _) in runs.items()}
        best = [min(v[i] for v in vals.values()) for i in range(len(POINTS))]
        for r, (d, _) in runs.items():
            cells = [(f"**{v:.2e}**" if v == best[i] else f"{v:.2e}") for i, v in enumerate(vals[r])]
            last = d.iloc[-1]
            out.append(f"| {RULES[r]} | " + " | ".join(cells) + f" | {last.iterations:.0f} | {last.restarts:.0f} | {last.train_seconds:.0f} |")
        out.append("")
    (R / "e15-endgames.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
