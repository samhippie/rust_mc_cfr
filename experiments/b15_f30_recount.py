"""Follow-up F30 of batch 15, "Does 'only when surprised' make the solve safe with the network's own value?": counted again for the analysis session, with topic 102's code (t102_where.py: visits, best answer, trigger) on topic 81's stored solves. No training.
    python b15_f30_recount.py try     the taught worths, whose numbers are known: surprised 0.66, 0.73, 0.60 at the bot's pull, 0.99, 0.98, 0.81 at the strong one (nine games of topic 102)
    python b15_f30_recount.py         the own value from both seats, all twelve games
Error left, exact, averaged weights, pass 1,000, over the network's; surprised 0.3 as in topic 102.   REPAIRS (bot's pull): 0.8 or less in two of three families, and in those at most one of the eight runs over 1.25.   HARMLESS (strong pull): 1.05 or less in each family.   SAFE ENOUGH: both."""
import json, sys
import numpy as np
import b12_lib as L
argv, sys.argv = sys.argv, ["x", "try"]; exec(open("t102_where.py", encoding="utf-8").read().split("\nrows, R = ")[0].split('"""', 2)[2]); sys.argv = argv; TRY = argv[1:] == ["try"]; WORTHS = "taught" if TRY else "seats"; R = {}                 # after the exec, which sets a TRY of its own
for name in [n for n in names if not TRY or n not in FIRST]:
    fam = family(name); g = L.Game(H + ("t81" if fam == "goofspiel" else "t79") + f"/games/{name}.json"); even = g.ok / g.ok.sum(1, keepdims=True)
    for arm in ("P", STRONG[fam]):
        for s in (1, 2):
            stem = H + f"t81/plays/{name}-{arm}-{s}-{WORTHS}"; j = json.load(open(stem + ".json")); x = np.fromfile(stem + ".f64").reshape(len(j["index"]), g.n, g.A); N, S = (np.where(g.ok, x[j["index"].index(k)], 0) for k in ("N", "S")); assert j["worths"] == WORTHS
            m = g.free & (visits(g, N, N) < .3 * visits(g, N, even)); mix = np.where(m[:, None], S, N); base = g.loss(N)[0]; v = visits(g, mix, answer(g, mix)); u = visits(g, N, answer(g, N))
            R.setdefault((fam, "bot's" if arm == "P" else "strong"), []).append((name.split("_")[-1] if fam != "signal" else name.split("_")[2], s, g.loss(mix)[0] / base, g.loss(np.where(g.free[:, None], S, N))[0] / base, (u * m).sum() / (u * g.free).sum(), (v * m).sum() / (v * g.free).sum(), base))
print("worths:", WORTHS, "| games:", len(R["dice", "strong"]) // 2 * 3)
ok = {}
for (fam, pull), v in R.items():
    r = np.array([z[2] for z in v]); by = {}; [by.setdefault(z[0], []).append(np.log(z[2])) for z in v]; most = max(by, key=lambda k: abs(np.mean(by[k]))); rest = gm([z[2] for z in v if z[0] != most]); ok[fam, pull] = gm(r), int((r > 1.25).sum())
    print(f"{fam:9s} {pull:6s} pull, {len(v)} runs | surprised {gm(r):.3f} ({r.min():.2f} to {r.max():.2f}), over 1.25 in {(r > 1.25).sum()}, without {most} {rest:.2f} | everywhere {gm([z[3] for z in v]):.3f} ({min(z[3] for z in v):.2f} to {max(z[3] for z in v):.2f}) | fires against a best answer to the network {np.mean([z[4] for z in v]):.3f}, to the mixed player {np.mean([z[5] for z in v]):.3f}")
    print("     by run:", " ".join(f"{z[0]}/{z[1]} {z[2]:.2f}" for z in v))
good = [f for f in ("dice", "signal", "goofspiel") if ok[f, "bot's"][0] <= .8]; rep = len(good) >= 2 and all(ok[f, "bot's"][1] <= 1 for f in good); harm = all(ok[f, "strong"][0] <= 1.05 for f in ("dice", "signal", "goofspiel"))
print(f"\nREPAIRS: {'yes' if rep else 'no'} (0.8 or less in {good}, runs over 1.25: {[ok[f, chr(98) + 'ot' + chr(39) + 's'][1] for f in good]}) | HARMLESS: {'yes' if harm else 'no'} | SAFE ENOUGH FOR 2v2: {'yes' if rep and harm else 'no'}")
