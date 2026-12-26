"""Topic 72, "Networks on dice and bidding games": its kinds of games. The rest is t71_core.py's; `t71_core.use("t72")` changes its folder, budget and count of core-seconds to this topic's

Plan and amendments: research_topics_9/72-networks-beyond-cards.md in claude-scratch.
"""

import t71_core as C

HOME, FRESH, SEEDS, TABLE = C.DATA / "t72", 8, (1, 2), C.RESULTS / "t72-games.csv"
CARDS = "leduc:ranks=5:suits={}:rounds=1:bets=2:cap={}"
# kind: the game, its noise (1% of the payoff range; Goofspiel 0.2, amendment 1), the label its seeds are drawn from, places, places with a choice
KINDS = {"K3": (CARDS.format(1, 3), 0.14, "t72 K1 K3", 40, 40), "K1": (CARDS.format(1, 1), 0.06, "t72 K1 K3", 20, 20), "K3s": (CARDS.format(3, 3), 0.14, "t72 K3s", 40, 40),
         "D3": ("liars-dice:3", 0.02, "t72 D3", 192, 96), "D4": ("liars-dice:4", 0.02, "t72 D4", 1024, 512), "G": ("goofspiel:4:info=winners", 0.2, "t72 G", 738, 162)}
BESIDE = "G1"                                                               # one Goofspiel with a noise of 0.02 and the first seed of G; never counted
FIRST = "signal:seed=92502"


def name_of(kind, seed):
    if kind == BESIDE:
        return f"{KINDS['G'][0]}+noise:0.02:{seed}"
    game, noise, _, _, _ = KINDS[kind]
    return f"{game}{'' if kind == 'G' else f'+skew:0.5:{seed}'}+noise:{noise}:{seed}"


def chosen(kind=None):
    """[(kind, seed, name)] of the games that count, kind by kind; without a kind all of them"""
    return [(r["kind"], int(r["seed"]), r["game"]) for r in C.rows_of(TABLE) if r["dropped"] == "" and kind in (None, r["kind"])]
