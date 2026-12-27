"""Follow-up F16 of batch 11, the coordinator's reading, written before the first new solve. Scorer and reader of the kept plays from t81_recount.py.
    python experiments/b11_f16_recount.py FOLDER [ONE TWO]     FOLDER/*.f64 with .json, topic 81's format; ONE and TWO: the names of the two values, `onehand` and `taught-off` if not given
    python experiments/b11_f16_recount.py try                  topic 81's stored `seats` and `taught` in their place (known, taught: 0.49 dice, 0.31 signal, 0.44 Goofspiel; seats 0.83, 0.62, 1.14)
Only player S on PPO's networks. A run: what a perfect answer wins from S over what it wins from the network. A family passes if the geometric mean of its 8 runs is at most 0.8 and at most one is over 1.25; a value passes with two of three families."""
import sys
ASKED, sys.argv = sys.argv[1:], [sys.argv[0], "none", "none"]
import numpy as np, pandas as pd
import t81_recount as R
TRY = ASKED[0] == "try"; FOLDER = str(R.H / "t81/plays") if TRY else ASKED[0]; VALUES = ["seats", "taught"] if TRY else ASKED[1:] or ["onehand", "taught-off"]
rows, g, last = [], None, None
for m, path, P in R.kept(FOLDER):
    if m["worths"] not in VALUES or not m["arm"].endswith("P"): continue
    if path != last: g, last = R.G.Game(path), path
    N, S = (np.where(g.ok, P[m["index"].index(k)], 0) for k in ("N", "S")); assert np.abs(S.sum(1) - 1).max() < 1e-6
    stored = [Q for n, _, Q in R.kept(str(R.H / "t81/plays"), f"{R.Path(path).stem}-P-{m['seed']}-taught")]; assert len(stored) == 1 and (stored[0][0] == P[m["index"].index("N")]).all(), "not topic 81's network"
    rows.append(dict(family=m["family"], game=m["game"], seed=m["seed"], value=m["worths"], net=R.O.best(g, N), solved=R.O.best(g, S)))
d = pd.DataFrame(rows); d["ratio"] = d.solved / d.net; d["log"] = np.log(d.ratio); assert not d.duplicated(["game", "seed", "value"]).any(); d.to_csv(R.OUT.with_name("f16-own" + ("-try" if TRY else "") + ".csv"), index=False)
t = d.groupby(["value", "family"]).agg(runs=("log", "size"), ratio=("log", lambda x: np.exp(x.mean())), over125=("ratio", lambda x: int((x > 1.25).sum())), worst=("ratio", "max")); t["passes"] = (t.ratio <= .8) & (t.over125 <= 1); print(t.round(3).to_string())
ok = t.passes.groupby("value").sum() >= 2; one, two = (bool(ok[v]) for v in VALUES); print("runs a cell must be 8:", sorted(set(t.runs)), "|", {v: "PASSES" if ok[v] else "fails" for v in VALUES})
print("SAYS:", '"told both hands" goes from our pages' if one else "the hand is what counts" if two else "accuracy counts at least as much; the 2v2 test is dropped for now")
print(d.pivot_table(index=["family", "game"], columns=["value", "seed"], values="ratio").round(2).to_string())
