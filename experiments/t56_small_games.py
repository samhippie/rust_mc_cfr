"""Topic 56, step 2: the eight small games

    python experiments/t56_small_games.py          -> results/t56-small-walk.csv (every game drawn, and why it was passed over), results/t56-small-games.csv (the eight)

Plan and amendments (6, 7 and 17): research_topics_6/56-how-many-games-for-a-verdict.md in claude-scratch. The same two lists as for the large games, random.Random("t56 FAMILY"), from their start, now
200 to 800 nodes. All rules and their code are those of t56_games.py, which isn't changed. One more, looked at after the tree's hash:
  shape           as many nodes and places as a small game that already counts, so the eight have eight shapes
Then results/t56-small-kinds.csv, for the sixteen games (amendments 18 and 20):
  passed          nodes a game passes under uniform play, the root and the leaf included: the sum of all nodes' probabilities of being reached
  many, few       games a round. A game's visits per node and round are games x passed / nodes. The large games have 4,000 games; GOAL is the geometric mean of their eight values.
                  Few: GOAL x nodes / passed, rounded to a multiple of 16, at least 16
  early           the round after which a small game at 4,000 games a round has been visited as often per node as the large ones after round 800: 800 x GOAL x nodes / (4,000 x passed), rounded
Names that only topic 56's own first walk down these lists has put into a result table don't make a game a used one: it was passed over there by its size.
"""

import math
import os
import random
import sys
import time

sys.dont_write_bytecode = True
import t56_games as S                                                       # first
import pandas as pd

KINDS = S.RESULTS / "t56-small-kinds.csv"
WALK, TABLE, NODES = S.RESULTS / "t56-small-walk.csv", S.RESULTS / "t56-small-games.csv", (200, 800)


def used():
    """As t35_games.used, every game named in a result file, without the files of this topic; the eight large games are used ones"""
    out = set(S.games())
    for p in [*S.RESULTS.rglob("*.csv"), *S.RESULTS.rglob("*.csv.gz")]:
        if not p.name.startswith(("t35", "t56")) and "game" in pd.read_csv(p, nrows=0, comment="#").columns:
            out |= set(pd.read_csv(p, usecols=["game"], comment="#", dtype=str).game.dropna())
    return out


def games():
    """The eight in their order, `duel` first"""
    d = pd.read_csv(TABLE)
    assert len(d) == 8
    return d.game.tolist()


def choose(meter):
    import t25_curve
    import t35_games
    t35_games.used, S.NODES = used, NODES
    stored, rows, shapes, look = S.Stored(), [], {}, S.look
    print(f"  {meter.seconds():.0f} core-seconds", flush=True)
    looks = {}
    S.look = lambda n: looks[n] if n in looks else look(n)                  # `judge` looks once more; the export isn't made twice
    for family in S.FAMILIES:
        rng, mine = random.Random(f"t56 {family}"), []
        while sum(not r["dropped"] for r in mine) < S.QUOTA:
            r = dict(family=family, place=len(mine) + 1, game=t25_curve.draw(family, rng))
            n = r["game"]
            if not S.held(n) and n not in stored.names:
                x = looks[n] = look(n)
                if "error" not in x and NODES[0] <= x["nodes"] <= NODES[1] and x["tree"] not in stored.hash and (x["nodes"], x["infosets"]) in shapes:
                    stored.names.add(n)
                    stored.hash[x["tree"]] = n
                    mine.append(r | x | dict(dropped=f"shape of {shapes[x['nodes'], x['infosets']]}"))
                    continue
            mine.append(S.judge(r, stored))
            if not mine[-1]["dropped"]:
                shapes[mine[-1]["nodes"], mine[-1]["infosets"]] = n
        rows += mine
        print(f"{family}: {len(mine)} drawn, {meter.seconds():.0f} core-seconds", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(WALK, index=False)
    t = d[d.dropped == ""].drop(columns=["dropped", "choice", "error"], errors="ignore")
    t.insert(0, "number", range(1, len(t) + 1))
    t.to_csv(TABLE, index=False)


def kinds():
    import t27_noise
    rows = []
    for size, file in (("large", S.TABLE), ("small", TABLE)):
        for r in pd.read_csv(file).to_dict("records"):
            t = t27_noise.tree_of(r["game"])
            assert t.n == r["nodes"]
            reach = [0.0] * t.n
            reach[0] = 1.0
            for u in range(t.n):                                            # children come after their parents
                for e in range(t.first[u], t.first[u] + t.nedges[u]):
                    assert t.echild[e] > u
                    reach[t.echild[e]] = reach[u] * (float(t.cprob[e]) if t.kind[u] == 1 else 1 / t.nedges[u])
            assert abs(sum(x for x, k in zip(reach, t.kind) if k == 0) - 1) < 1e-9
            rows.append(dict(size=size, game=r["game"], family=r["family"], nodes=t.n, places=int(r["infosets"]), passed=sum(reach)))
    d = pd.DataFrame(rows)
    each = 4000 * d.passed / d.nodes
    goal = math.exp(sum(map(math.log, each[d["size"] == "large"])) / 8)
    d["visits_many"] = each
    small = d["size"] == "small"
    exact = goal * d.nodes / d.passed
    d.loc[small, "few"] = [max(16, 16 * int(x / 16 + 0.5)) for x in exact[small]]
    d.loc[small, "visits_few"] = d.few * d.passed / d.nodes
    d.loc[small, "early"] = [max(1, int(800 * x / 4000 + 0.5)) for x in exact[small]]
    d["goal"] = goal
    d.to_csv(KINDS, index=False)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    from t56_runs import quiet
    if rest := quiet(400):
        sys.exit(f"nothing is started: {rest}")
    S.G.idle()
    S.pin(int(os.environ.get("T56_CORES", "22").split(",")[0]))
    m = S.Meter("small games")
    if not TABLE.exists():
        choose(m)
    if not KINDS.exists():
        kinds()
    d = pd.read_csv(WALK, keep_default_na=False)
    print(d.assign(why=d.dropped.str.replace(r"^(not new: \w+|not built|can't be read|shape).*", r"\1", regex=True).replace("", "counts")).groupby(["family", "why"], sort=False).size().to_string())
    print(pd.read_csv(TABLE).drop(columns=["tree"]).to_string(index=False))
    print(pd.read_csv(KINDS).round(3).to_string(index=False))
    m.write()
    print(f"{m.seconds():.0f} core-seconds now, {S.spent() / 60:.1f} core-minutes in all, {time.time() - S.G.BEGUN:.0f} s")
