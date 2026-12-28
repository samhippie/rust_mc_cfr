"""Topic 101's game files (C:/Users/Sam/.venvs/cfr-lab). Functions for t101_runs.py, t101_draw.py and t101_tests.py; nothing runs by itself

The plain file and its checks are topic 64's, as topic 96 used them (t64_games.py with HOME moved here): t29_views' file, two more inputs, every end against the rules written out a second time; unsettled if plain CFR's last strategy after 5,000 full passes is over 1e-12 of the payoff range.
The others are that file with `value` changed by t96_games.changed, and nothing else: -f0p3-fee (phase 1), and with the draw -FewHeavy-1 and so on, one for each of the four arms and each seed.
NEW: the tree's hash against every hash in the lab's result tables and in the topics' lists of used trees; the content against every stored file of a thin poker; the name against every name in the result tables.
"""

import os
import re
import sys

sys.dont_write_bytecode = True
import t101_core as Q
import numpy as np
import t96_games as G96

M, HOME = Q.M, Q.HOME


def topic64():
    """t64_games.py with its folders moved here. It moves the process to logical processor 22 when it is first read, so put it back"""
    import t64_games as G
    G.C.HOME, G.C.BIN = HOME, HOME / "bin"
    os.environ["T51_CORE"] = str(M.CORE)
    M.settle()
    return G


def note(*files):
    """Their hashes go into the list; one that is there has to be the same"""
    lines = Q.listed()
    for f in files:
        h = M.sha(f)
        assert lines.get(Q.key(f), h) == h, f"{Q.key(f)} isn't the file it was"
        lines[Q.key(f)] = h
    M.write(HOME / "games" / "sha256.txt", "".join(f"{h}  {n}\n" for n, h in sorted(lines.items())))


def whole(*files):
    lines = Q.listed()
    other = [Q.key(f) for f in files if not f.exists() or lines.get(Q.key(f)) != M.sha(f)]
    assert not other, f"not the files that were made: {', '.join(other)}"


def build(bet):
    """-> what the checks say about the bet. Its plain file and phase 1's"""
    assert bet in (Q.OLD, *Q.BETS)
    G = topic64()
    G.write("thin", bet)
    said = G.check("thin", bet)
    said["cfr_last"] = G.last_error("thin", bet)
    said["unsettled"] = said["cfr_last"] > 1e-12
    g = Q.read(Q.plain(bet))
    G96.save(Q.fee(bet), G96.changed(g, lambda i: -Q.FEE))
    note(Q.plain(bet), Q.fee(bet))
    return said | {"raise": sum(2 in x for x in g["legal"])}


def raises(g):
    return [i for i, x in enumerate(g["legal"]) if Q.K96.RAISE in x]


def drawn_files(bet, sets):
    """Phase 2's files of the bet; sets: {seed: the draw}"""
    g, out = Q.read(Q.plain(bet)), []
    for s in Q.SEEDS:
        for four in Q.FOUR:
            G96.save(Q.game(bet, four, s), G96.changed(g, Q.pay(Q.winning(sets[str(s)], four, raises(g)))))
            out.append(Q.game(bet, four, s))
    return out


def seen_before(bets):
    """Is one of these games used? -> {bet: what it was found as}, and what was looked through"""
    import pandas as pd
    import t25_curve
    from t69_games import content
    M.settle()
    name = lambda b: f"leduc:ranks=20:suits=1:rounds=2:cap=1:independent=1:ante=1:bets={b}"      # noqa: E731
    trees, names, tables = {}, {}, 0
    for p in [*M.RESULTS.glob("*.csv"), *M.RESULTS.glob("*.csv.gz"), *sorted(M.DATA.glob("*/used-trees.csv"))]:
        try:
            there = set(pd.read_csv(p, nrows=0, comment="#").columns)
        except (pd.errors.EmptyDataError, UnicodeDecodeError):
            continue
        use = [c for c in ("game", "tree") if c in there]
        if not use or "game" not in use:
            continue
        d, tables = pd.read_csv(p, usecols=use, comment="#", dtype=str), tables + 1
        for n in d.game.dropna().unique():
            names.setdefault(n, p.name)
        if "tree" in use:
            trees |= {h[:16]: g for g, h in zip(d.game, d.tree.fillna("")) if re.fullmatch(r"[0-9a-f]{16,}", h)}
    mine = {b: t25_curve.tree_id(name(b))[0][:16] for b in bets}
    old = [p for t in ("t64", "b11-f14", "t86", "b12-f17", "t96") for p in sorted((M.DATA / t / "games").glob("thin_*_*.json")) if re.fullmatch(r"thin_\d_\d", p.stem)]
    contents = {content(p): f"{p.parent.parent.name}/{p.stem}" for p in old}
    found = {b: [x for x in (trees.get(mine[b]), names.get(name(b)), contents.get(content(Q.plain(b)))) if x] for b in bets}
    assert len(set(mine.values())) == len(bets)
    return found, dict(tables=tables, trees=len(trees), names=len(names), files=[*contents.values()])


def visits_and_chance(g, stem, seed, at_pass):
    """(places with a raise, how often a pass of 2,000 games comes by, the raise's chance) in the play of this seed after this pass"""
    m = Q.read(stem.with_name(stem.name + ".json"))
    x = np.memmap(f"{stem}.f64", "<f8", "r").reshape(len(m["index"]), Q.K96.PLACES, Q.K96.MOVES)
    q = np.array(x[m["index"].index(["net", seed, at_pass])])
    at, _, n = G96.lead(g, q)                                               # its second answer, the lead, isn't used
    return at, n, q[at, Q.K96.RAISE]
