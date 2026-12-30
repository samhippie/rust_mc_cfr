"""Follow-up F5, seen afterwards: the settled variant by family of games, and the plain call against today's. From the stored runs of th5f_run.py, nothing new is run.

    python experiments/th5f_after.py > results/th5f-after.out
"""
import pandas as pd

import th5f_run as F

q = {}
for half in ("trial", "test"):
    d = F.table(half)
    for call in F.CALLS:
        own = d[(d.call == call) & (d.arm == "none")].set_index(["look", "name"]).error
        e = d[(d.call == call) & (d.arm == F.CHOSEN)].set_index(["look", "name"])
        q[half, call] = pd.DataFrame({k: e.loc[k].error / own.loc[k] for k in range(3)}).assign(family=e.loc[2].family)
    t = d[(d.arm == "none") & (d.look == 2)].pivot_table(index="name", columns="call", values="error")
    print(f"{half}: the plain call's error over today's at the longest length", F.mean(t.plain / t.today))
for call in F.CALLS:
    for label, parts in (("test alone", ("test",)), ("trial and test", ("trial", "test"))):
        z = pd.concat([q[h, call] for h in parts])
        for name in ("duel, goofspiel", "signal, leduc, liars-dice", "signal", "duel", "leduc", "liars-dice", "goofspiel"):
            y = z[z.family.isin(name.split(", "))]
            print(f"{call}, {label}, {name}, {len(y)} games:", ", ".join(F.mean(y[k]) for k in range(3)))
