"""Topic 89, part 2, gates 2 and 3 as the coordinator reads them, written before gates.jsonl was opened.   python experiments/t89_part2_gates.py
Gate 2: A's credit for moves played in 10 to 50% off by 0.02 to 0.05 in payoffs (range 2), mean over the eight bets of the seeds' mean. Gate 3: B's guesses at the places that a choice's credit comes from (`guesses.all`) at 0.9 of A's or less, geometric mean over bets. Pass 1,000 for the late lines, 300 for the early ones."""
import json
import numpy as np, pandas as pd
import b12_lib as L
r = []
for l in open("F:/claude-hdd-scratch/rust_mc_cfr-lab/t89/part2/gates.jsonl"):
    j = json.loads(l); n = j["part"].split("-", 2); r.append(dict(bets=n[1], arm=n[2], seed=j["seed"], t=j["t"], played=j["played"]["off"], rare=j["rare"]["off"], under=j["under_0.5%"]["off"], alls=j["all"]["off"], guess=j["guesses"]["all"], g1=j["guesses"]["round_1"], g2=j["guesses"]["round_2"], g3=j["guesses"]["round_3"], first=j["guesses"]["first"]))
d = pd.DataFrame(r); assert len(d) == 160 and d.groupby(["bets", "arm", "t"]).seed.nunique().eq(2).all() and d.bets.nunique() == 8
for t in (1000, 300):
    z = d[d.t == t].groupby(["arm", "bets"]).mean(numeric_only=True).drop(columns=["seed", "t"]); a = z.loc["A"].played; g = L.band(np.log(z.loc["B"].guess / z.loc["A"].guess)); print(f"\n==== pass {t}"); print(z.groupby("arm").mean().round(4).to_string())
    print(f"GATE 2: {a.mean():.4f}", "LIKE THE BOT" if .02 <= a.mean() <= .05 else "OUTSIDE: no word for the bot", "| by bet", a.round(3).to_dict()); print(f"GATE 3: B's guesses over A's {L.text(g)} = {g[0]:.4f}", "B ACTED" if g[0] <= .9 else "NO WORD ON B", "| by bet", (z.loc['B'].guess / z.loc['A'].guess).round(2).to_dict())
    print("beside: B's credit over A's, played moves", L.text(L.band(np.log(z.loc["B"].played / a))), "| under 0.5%", L.text(L.band(np.log(z.loc["B"].under / z.loc["A"].under))))
