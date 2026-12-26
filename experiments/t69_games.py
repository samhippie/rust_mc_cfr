"""Topic 69's games: signal 68386 of topic 61 and five fresh draws of the same shape, and their files for the learner

    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe experiments/t69_games.py          -> results/t69-games.csv (every seed looked at, and why it was passed over), HOME/games

The choice is topic 61's own (t61_games.choose, its rules at the top of that file), from place 514 of results/t51-seeds.csv on: the first five that are new by tree against every table of the lab and every topic's list of used
trees, topics 61 to 68 included; unsettled; and new by the last error of plain CFR. The last errors that topics 56, 61 and the follow-ups worked out are taken over, not worked out again. Beside that a check of its own:
no file that any topic has given to a learner holds the same game. Exact play isn't worked out: no count of this topic needs it. Can be ended and repeated; nothing here looks at a network.
"""

import contextlib
import hashlib
import io
import json
import shutil
import sys
import time

sys.dont_write_bytecode = True
import t69_core as K
from t69_core import C

import t61_games as G

import pandas as pd

G.BEFORE, G.WANTED = 513, K.FRESH


def taken_over():
    """HOME/used-last.json, which t61_games.known reads, begins with what earlier topics worked out"""
    file = K.HOME / "used-last.json"
    if not file.exists():
        K.HOME.mkdir(parents=True, exist_ok=True)
        old = {}
        for p in ("f5", "t61"):
            old |= json.loads((C.DATA / p / "used-last.json").read_text())
        for r in pd.read_csv(C.RESULTS / "t61-games.csv").dropna(subset=["cfr_last"]).itertuples():
            old[r.game] = r.cfr_last
        file.write_text(json.dumps(old, indent=0))


def content(path):
    """A game's content without its name and inputs"""
    g = json.loads(path.read_text())
    return hashlib.sha256(json.dumps([g[k] for k in ("actions", "player", "before", "legal", "chance", "value", "own")]).encode()).hexdigest()


def prepare():
    import t29_views
    t29_views.HOME = K.HOME                                                 # where it writes; its program keeps its place
    (K.HOME / "games").mkdir(parents=True, exist_ok=True)
    old = C.json_of(K.OLD, home=K.T61)
    if not K.json_of(K.OLD).exists():
        shutil.copyfile(old, K.json_of(K.OLD))
    assert K.json_of(K.OLD).read_bytes() == old.read_bytes()
    turns = C.Turns()
    for s in K.fresh():
        if not K.json_of(s).exists():
            with turns.piece(8), contextlib.redirect_stdout(io.StringIO()):
                t29_views.prepare(C.name_of(s))
        g = json.loads(K.json_of(s).read_text())
        assert len(g["player"]) == C.INFOSETS and g["actions"] == 3 and len(g["inputs"][0]) == 33 and g["game"] == C.name_of(s) and max(g["value"]) - min(g["value"]) == 2, s
    with turns.piece(30):
        mine, size = {content(K.json_of(s)): s for s in K.games()}, K.json_of(K.OLD).stat().st_size
        assert len(mine) == K.FRESH + 1
        others = [p for p in C.DATA.glob("t*/games*/*.json") if K.HOME not in p.parents and 0.5 * size < p.stat().st_size < 2 * size]
        same = [(mine[h], str(p)) for p in others if (h := content(p)) in mine]
    turns.end()
    assert all(s == K.OLD for s, _ in same) and same, same
    print(f"{len(others)} files of about this size in other topics' folders: none holds one of the five fresh games, {len(same)} hold {K.OLD}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    C.settle()
    meter = C.Meter("games")
    taken_over()
    if not K.TABLE.exists():
        G.choose()
    prepare()
    print(pd.read_csv(K.TABLE, keep_default_na=False).drop(columns=["game"]).to_string(index=False), flush=True)
    meter.write()
    print(f"{meter.seconds():.0f} core-seconds now, {C.spent() / 60:.1f} core-minutes in all, {time.time() - C.BEGUN:.0f} s")
