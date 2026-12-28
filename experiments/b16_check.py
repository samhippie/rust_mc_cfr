"""b16_lib.py against the draft's own code (a1_attackers.py, a3_learned.py in claude-scratch), on F18's 1-4 and 2-2 (guessed credit, used by the draft already): the same wins to 1e-12 for own, foreign, softened and sharpened targets, own values and exact worths, bars 0, 0.02 and 0.08.
And by hand: the exact worths are b12_lib's; a look-ahead with exact worths and bar 0 never loses; no leap wins more than the exact error; leaps only at real places."""
import os, sys
import numpy as np
import b12_lib as L, b13_lib as M, b16_lib as B
D = "C:/Users/Sam/repos/claude-scratch/"; H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; os.chdir(D); sys.path.insert(0, D + "research_topics_16/candidates/a-scripts"); argv, sys.argv = sys.argv, ["x", "none", "0/1"]
import a1_attackers as A
src = open(D + "research_topics_16/candidates/a-scripts/a3_learned.py", encoding="utf-8").read(); ns = dict(vars(A)); exec(src[src.index("def learned"):src.index("def values")], ns); sys.argv = argv; off, n, leaps = 0., 0, 0
for bet in ("1_4", "2_2"):
    f = H + f"b12-f18/games/thin_{bet}.json"; g, t, x = L.Game(f), A.T(f), B.inputs(f); P = dict(P=B.mind(g, x, H + f"t88/parts/thin-{bet}-P-l0", 1000), S=B.mind(g, x, H + f"b12-f18/parts/thin-{bet}-S-l0", 1000)); _, kept = L.plays(H + f"b12-f18/parts/thin-{bet}-S-l0", g)
    assert all(abs(P["S"][r][0] - kept["avg", r + 1, 1000]).max() < 2e-5 for r in (0, 1))
    for (a, r), (c, s), e in ((("S", 0), ("S", 0), 1), (("S", 0), ("S", 0), 1.65), (("P", 1), ("P", 1), .6), (("P", 1), ("S", 0), 1.65), (("S", 1), ("P", 0), 1)):
        q = B.raised(P[c][s][0], g.ok, e); X, V = P[a][r]; X = q if (a, r) == (c, s) else X; bars = (0., .02, .08); theirs, exact = ns["learned"](t, X, V, q, bars), t.attack(X, q, bars); err = g.loss(q)[0]
        for u in bars:
            b, go = B.leaps(g, X, V, q, u); mine, m2 = B.wins(g, b, q), B.attack(g, X, None, q, u); off = max(off, abs(mine - theirs[u]), abs(m2 - exact[1, u])); n += 2; leaps += len(go); assert g.free[go].all() and mine <= err + 1e-12 and m2 <= err + 1e-12
        assert B.attack(g, q, None, q, 0.) >= -1e-12; w, met = B.judged(g, q, None, q); assert abs(np.where(g.ok, w - g.worths(q)[0], 0))[met].max() < 1e-12
print(f"{n} wins, {leaps} leaps by own values: the furthest apart {off:.1e}"); assert off < 1e-12
