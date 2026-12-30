"""Tests of topic T55's code on things with a known answer.

    th55_tests.py plain       th55_run.rs without a ladder against the lab's program: errors at every common look, passes to 1e-6
    th55_tests.py critic      ladders on F6's test trees against the critic's own program (HOME of critic-M, climb-*.jsonl): rungs and passes
    th55_tests.py reader      the reader on made-up rows whose answer is known"""
import json
import sys

sys.dont_write_bytecode = True

import numpy as np
import th55_games as X
import th55_run as R
import f6_trees
import f6_test

what = sys.argv[1]
if what == "plain":
    for name in ("kuhn", "leduc:cap=1", "liars-dice:sides=3:dice=1-1:wild=0", "goofspiel:3"):
        g = X.G.Game.lab(name)
        none = [np.zeros(s.n, bool) for s in g.side]
        got = R.ours([g], [1e-4], none, {k: f"{k} 0 0 1 0.3 1 {R.Q}" for k in ("half", "pull")}, 2000)
        for k in ("half", "pull"):
            at, err, _, us = R.lab([X.G.Game.lab(name)], k, 2000, R.Q * 1e-4 / 3)[0]
            own, theirs = dict(zip(got[k]["at"].astype(int).tolist(), got[k]["best"])), dict(zip(at, err))
            gaps = [(t, abs(own[t] / theirs[t] - 1)) for t in sorted(set(own) & set(theirs)) if theirs[t] > 1e-7]          # by pass, not by place in the list: the lab once had looks of its own
            part = next((t for t, x in gaps if x > 1e-5), None)
            print(f"{name} {k}: {len(gaps)} common looks, gap at most {max(x for t, x in gaps if part is None or t < part):.0e} {f'up to pass {part}, then at most {max(x for _, x in gaps):.0e}' if part else 'throughout'}; there at 1e-6: ours {R.settles(got[k]['at'], got[k]['best'], 1e-6):.0f}, lab {R.settles(at, err, 1e-6):.0f}; microseconds a pass: ours {got[k]['us']:.2f}, lab {us:.2f}")
elif what == "critic":
    stored = [json.loads(l) for i in (0, 1) for l in open(f"F:/claude-hdd-scratch/theory/critic-M/climb-{i}.jsonl", encoding="utf-8")]
    names, same, off = f6_test.names(), 0, []
    pick = [r for r in stored if r["size"] == 1e-4 and r["nodes"] <= 700][::4]
    for r in pick:
        name, kind = r["case"]
        make = lambda z: f6_trees.changed(name, kind, z, 1_058_100 + names.index(name))
        games = {z: make(z) for z in (1e-2, 1e-3, 1e-4, 1e-5)}
        new = X.new_places(games[1e-4], len(X.G.Game.lab(name).owner))
        assert new[0].any() == (kind == "rare") and not new[1].any()
        o = R.climb(games, new)[1e-4]
        print(f"{name} {kind}: critic {r['ladder']:.0f}, rungs {r['steps']}, quiet UC {r['quiet']:.0f} | ours {o['ladder']['there']:.0f}, rungs {[t for t, _ in o['ladder']['rungs']]}; half {o['ladder-half']['there']:.0f}, jump {o['jump']['there']:.0f}, blind {o.get('ladder-blind', {}).get('there', '')}; a look costs {o['ladder']['look']:.2f} passes")
        off.append(o["ladder"]["there"] / r["ladder"])
    print("ours over the critic's:", np.round(sorted(off), 2).tolist())
elif what == "reader":
    import th55_read
    th55_read.test()
