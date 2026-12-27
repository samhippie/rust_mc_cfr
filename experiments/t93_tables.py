"""Topic 93, beside it: the sampled table rule against the networks, as in F20 (averaged weights at pass 1,000, average strategy of the tables, both over the payoff range; seeds by geometric means, bands 90% t over six games). No line."""
import glob
import numpy as np, pandas as pd
import b12_lib as L
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t93/"; R = pd.read_csv(H + "games.csv").set_index("game").range; S = "C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/t93-own.csv"
t = pd.concat([pd.read_csv(f).assign(arm=k) for k in ("one-plain", "every-even") for f in glob.glob(H + f"raw/*-{k}.csv")]); t["e"] = np.log(t.nash_conv / t.game.map(R)); t["stop"] = np.where(t.arm == "one-plain", "one path, " + (t.steps // 1_000_000).astype(str) + "M", "our rule, same nodes"); assert t.groupby(["game", "stop"]).seed.nunique().eq(4).all()
m = t.groupby(["game", "stop"]).e.mean().unstack("stop"); m.index = [g.split(":")[-1] for g in m.index]; n = pd.read_csv(S); n = n[(n.who == "avg") & (n.t == 1000)]; n["g"] = n.game.str.extract(r"skew_0\.5_(\d+)")[0]; w = np.log(n.set_index(["g", "arm", "seed"]).error).groupby(["g", "arm"]).mean().unstack("arm"); a = m.join(w); assert len(a) == 6 and a.notna().all().all()
print(np.exp(a).round(5).to_string()); print("nodes and traversals:", t.groupby("stop")[["touches", "steps"]].mean().round(-3).to_dict("index"))
for x in m: print(x, "|", " | ".join(f"over {k} {L.text(L.band(a[x] - a[k]))}" for k in ("KS", "RS", "S")))
