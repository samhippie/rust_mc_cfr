"""Topic 63, step 2: the games of the eight that still fail (results/t63-step1-table.csv, ratio at 10^8 over 4), one change taken away at a time and all together

    python experiments/t63_variants.py          -> results/t63-variants.csv: game, of, without

"Take away" means the same name without that part (amendment 6); the other parts keep their seeds.
"""

import csv

import t63_lib as T


def without(game):
    """[(name, what is gone)] for a game's name; nothing for a game with no addition"""
    base, *parts = game.split("+")
    out = [("+".join([base, *parts[:i], *parts[i + 1:]]), parts[i]) for i in range(len(parts))]
    return out + ([(base, "all")] if len(parts) > 1 else [])


if __name__ == "__main__":
    assert without("a:1") == [] and without("a:1+b:2") == [("a:1", "b:2")] and without("a+b:1+c:2") == [("a+c:2", "b:1"), ("a+b:1", "c:2"), ("a", "all")]
    fails = [r["game"] for r in csv.DictReader(open(T.RESULTS / "t63-step1-table.csv", newline="")) if r["kind"] == "fails" and float(r["ratio_1e8"]) > 4]
    rows = [dict(game=v, of=g, without=w) for g in fails for v, w in without(g)]
    assert not {r["game"] for r in rows} & T.HELD_BACK
    with open(T.RESULTS / "t63-variants.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["game", "of", "without"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(fails), "games fail;", len({r["game"] for r in rows}), "different games to run")
    for r in rows:
        print("  ", r)
