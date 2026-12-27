"""Topic 79: the trainer's first steps of F, W and W* against the analysis session's push.py            (C:/Users/Sam/.venvs/cfr-lab)

    python t79_push.py            after t79_run.py test. Exit code 1 if anything differs

Reads HOME/tests/push-*.json: each move's push (minus the loss's gradient at the logits, per visit of the place, times the spread or 1 + pull) from stored last weights, seed 1. The other side is push.py's own code: its library f_lib.py
(worths, play, guessed worths, all from the stored weights by numpy) and its lines for `cen`, `free` and RULES, executed as they stand; only the reference is given to both alike, as the first copy (push.py takes the stored run's last one).
"""

import json
import os
import re
import sys

sys.dont_write_bytecode = True
import t79_core as K

import numpy as np

F = "C:/Users/Sam/repos/claude-scratch/research_topics_11/candidates/f-scripts"
os.chdir("C:/Users/Sam/repos/claude-scratch")                               # their paths begin there; nothing is written
sys.path.insert(0, F)
from f_lib import *                                                         # noqa: F403

source = open(f"{F}/push.py", encoding="utf-8").read()
ok = []
for path in sorted(K.TESTS.glob("push-*.json")):
    d = json.loads(path.read_text())
    W = weights(d["start"] + ".pt")["weights"]                              # noqa: F405
    g = T.G(str(K.file(d["game"])))                                         # noqa: F405
    P = policies(d["start"], g)                                             # noqa: F405
    r = Run(g, d["start"], 1, P, W)                                         # noqa: F405
    r.ref = np.where(g.ok, np.array(d["reference"]), 0)
    q, ch = r.q, np.flatnonzero(r.two)
    ok_, qq, L, Q, ref, A = g.ok[ch], q[ch], r.legal[ch], r.Q[ch], r.ref[ch], r.A[ch]
    names = dict(g=g, q=q, r=r, ch=ch, ok=ok_, qq=qq, L=L, Q=Q, ref=ref, A=A, np=np, guess=guess, AL=AL, soft=soft)      # noqa: F405
    for name, line in (("Qg", r"Qg = (.*?); Ag"), ("Ag", r"Ag = (.*?); lr"), ("lr", r"; lr = (.*?)\n"), ("cen", r"cen = (.*?); free"), ("free", r"free = (.*?); sm")):
        names[name] = eval(re.search(line, source)[1], names)               # push.py's own lines
    rule = lambda key: eval(re.search(rf'"{re.escape(key)}": (.*?)(?:, "|,\n|\}})', source)[1], names)      # noqa: E731
    names |= dict(sm=lambda x: soft(np.where(ok_, x, -1e9), ok_), lf=np.where(ok_, np.log(np.where(ok_, ref, 1)), 0), FL=1e-12)      # noqa: F405, E731, the plan's floor in place of push.py's 1e-4
    for name, line in (("lq", r"; lq = (.*?); lf"), ("lift", r"; lift = (.*?); ln"), ("ln", r"; ln = (.*?)\n"), ("aim76", r"aim76 = (.*?); h =")):
        names[name] = eval(re.search(line, source)[1], names)
    tried = np.array(d["tried"])[ch]
    worst = lambda x, y, m: float(np.abs((x - y)[m]).max())                 # noqa: E731
    mine = {k: np.array(d[k])[ch] for k in ("P", "F", "X", "W")}
    n = np.array(d["visits"])[ch] * 49880
    seen = (n >= 1)[:, None] & ok_
    for key, a, b in (("P against 'PPO, usual pull'", mine["P"], rule("PPO, usual pull")), ("F against 'usual pull + turned'", mine["F"], rule("usual pull + turned")), ("W* against 'exact worths, logit gap, floor' at 1e-12", mine["X"], (1 + AL) * rule("exact worths, logit gap, floor (M)"))):
        off, big = worst(a, b, seen), float(np.abs(b[seen]).max())
        ok.append(off < 2e-3 * max(big, 1) and np.corrcoef(a[seen], b[seen])[0, 1] > 0.99999)
        print(f"{'ok  ' if ok[-1] else 'FAIL'} {d['game'][:40]}, {key}: {int(seen.sum())} moves at places with a visit a pass or more; largest difference {off:.1e}, largest push {big:.2f}")
    low = ok_ & (qq < 1e-12) & (n >= 1)[:, None]
    away = ~(ok_ & (qq < 1e-12)).any(1)
    a, b = mine["X"], rule("exact worths, NeuRD gap")
    print(f"     {int(low.sum())} of {int(seen.sum())} moves lie under the floor of 1e-12; at the {int((seen.any(1) & away).sum())} places without one W* is 'exact worths, NeuRD gap', off by {np.abs(a - b)[seen & away[:, None]].max():.1e}")
    # W: tried worths with the network's own values, a few hundred passes' tries pooled, against the expected ones
    b = (1 + AL) * rule("guessed worths, logit gap, floor (M)")
    many = (tried >= 10_000)[:, None] & ok_
    a = mine["W"]
    c, off = np.corrcoef(a[many], b[many])[0, 1], a[many] - b[many]
    slope = float((a[many] * b[many]).sum() / (b[many] ** 2).sum())
    ok.append(c > 0.999 and abs(slope - 1) < 0.01)
    print(f"{'ok  ' if ok[-1] else 'FAIL'} {d['game'][:40]}, W against 'guessed worths, logit gap, floor' at 1e-12: {int(many.sum())} moves at places with 10,000 tried decisions or more: correlation {c:.5f}, slope {slope:.3f}, typical difference {off.std():.4f} of a push of {b[many].std():.3f}")
print(f"{sum(ok)} of {len(ok)} hold")
sys.exit(not all(ok))
