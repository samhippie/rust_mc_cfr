"""Before F22 of batch 13's follow-ups: how low can play get with few renewals, if credit is exact and there is no luck and no network? Topic 90's exact update (pull 0.1, 5% even share) in game T, a new reference every 100 or 350 passes.
    (C:/Users/Sam/.venvs/t29-torch) python b13_floor.py      reads t89/part2/games, trains no network, writes one line a bet to stdout and t89/floor.json"""
import json, math, sys, time
sys.dont_write_bytecode = True
sys.path.insert(0, "F:/claude-hdd-scratch/rust_mc_cfr-lab/t90/bin")
import t90_exact as X
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t89/"; out = {}; clock = time.process_time()
for b in ("1_1_1", "1_1_2", "1_2_2", "1_2_4", "1_3_3", "2_1_2", "2_2_2", "2_3_4"):
    g = X.L.Game(f"{H}part2/games/T_{b}.json"); r = {}
    for every in (100, 350):
        for t, p in X.run(g, passes=1000, every=every, keep={100, 200, 280, 290, 300, 350, 700, 960, 980, 1000}).items(): r[f"{every}@{t}"] = g.nash_conv(p) / (2 if abs((g.value.max() - g.value.min()).item() - 2) < 1e-9 else math.nan)
    out[b] = r; print(b, {k: round(v, 5) for k, v in r.items()}, f"{time.process_time() - clock:.0f} s", flush=True)
json.dump(out, open(H + "floor.json", "w"))
for k in out["1_1_1"]: v = [math.log(x[k]) for x in out.values()]; print(k, "geometric mean %.4f" % math.exp(sum(v) / 8))
