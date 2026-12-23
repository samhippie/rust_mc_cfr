"""Topic 29, stage 2: the games as the learner reads them -> F:/claude-hdd-scratch/rust_mc_cfr-lab/t29/games/*.json

    python experiments/t29_views.py

One file per game of SIX and STEP: every leaf with chance's probability, player 1's payoff (times 2 / range) and the slots of both players'
own decisions on the way; every infoset with its player, its own last slot before it, its legal actions and its inputs (all 0 or 1; the topic's
amendments name them). A slot is infoset * ACTIONS + kind of action. Checks that an infoset's histories agree on its inputs and that no two
infosets have the same ones.
"""

import json
import re
import subprocess

import numpy as np

import t27_noise
import t34_runs

HOME = t34_runs.HOME.parent / "t29"
VIEWS = str(HOME / "bin" / "t29_views-d76e79e+t29b.exe")
SIX = ["leduc:ranks=3", "signal:seed=63", "signal:seed=533+noise:0.3:898", "signal:seed=10", "duel:seed=57", "duel:seed=38"]     # stage 2's
STEP = ["kuhn:3", "leduc:ranks=4:cap=1"]                                   # choose rate, epochs and batch


def path(game):
    return HOME / "games" / (re.sub(r"[^a-z0-9.]+", "_", game) + ".json")


def one_hot(k, n):
    return [int(j == k) for j in range(n)]


def poker(rules, state, player, longest):
    """The player, the round, the own rank, the public card's rank, and each round's moves as call or raise"""
    ranks, suits, rounds = (int(re.search(rf"\b{k}: (\d+)", rules)[1]) for k in ("ranks", "suits", "rounds"))
    cards = [int(c) // suits for c in re.search(r"cards: Some\(\((\d+), (\d+)\)\)", state).groups()]
    public = [int(c) // suits for c in re.findall(r"\d+", re.search(r"public: \[(.*?)\]", state)[1])]
    moves = [re.findall(r"Call|Raise|Fold", r) for r in re.search(r"histories: \[(.*?)\], contributions", state)[1].split("], [")]
    x = [player] + one_hot(int(re.search(r"round: (\d+)", state)[1]), rounds) + one_hot(cards[player], ranks)
    for r in range(rounds - 1):
        x += one_hot(public[r] if r < len(public) else -1, ranks)
    for r in range(rounds):
        for m in range(longest):
            x += [int(m < len(moves[r]) and moves[r][m] == k) for k in ("Call", "Raise")]
    return x


def duel(rules, state, player, _):
    """The player, the stage, the own type, and each past stage's level, own choice and (if shown) the other's"""
    stages, actions, types, levels = (int(re.search(rf"\b{k}: (\d+)", rules)[1]) for k in ("stages", "actions", "types", "levels"))
    kinds = re.search(r"types: Some\(\((\d+), (\d+)\)\)", state).groups()
    past = [int(v) for v in re.findall(r"\d+", re.search(r"levels: \[(.*?)\]", state)[1])]
    chosen = [[int(v) for v in re.findall(r"\d+", c)] for c in re.search(r"choices: \(\[(.*?)\], \[(.*?)\]\)", state).groups()]
    x = [player] + one_hot(len(past), stages) + one_hot(int(kinds[player]), types)
    for s in range(stages - 1):
        done = s < len(past)
        x += one_hot(past[s] if done else -1, levels) + one_hot(chosen[player][s] if done else -1, actions)
        if "see: true" in rules:
            x += one_hot(chosen[1 - player][s] if done else -1, actions)
    return x


def prepare(game):
    t = t27_noise.tree_of(game)
    lines = subprocess.run([VIEWS, game], check=True, capture_output=True, text=True).stdout.splitlines()
    rules, rows = lines[0], [x.split("\t") for x in lines[1:]]
    assert len(rows) == int(t.dec.sum())
    is_duel = game.startswith("duel")
    kinds = sorted({a for r in rows for a in r[3].split(",")}, key=lambda a: "fcr".find(a) if not is_duel else int(a))
    longest = 0 if is_duel else max(len(re.findall(r"Call|Raise|Fold", m)) for r in rows for m in re.search(r"histories: \[(.*?)\], contributions", r[4])[1].split("], ["))
    A, inputs, legal = len(kinds), {}, {}
    for node, infoset, player, actions, state in rows:
        i = int(infoset)
        assert t.infoset[int(node)] == i and t.player[i] == int(player)
        x = (duel if is_duel else poker)(rules, state, int(player), longest)
        assert inputs.setdefault(i, x) == x, "two histories of an infoset look different"
        legal[i] = [kinds.index(a) for a in actions.split(",")]
    assert len(inputs) == t.NI and len({tuple(x) for x in inputs.values()}) == t.NI, "two infosets look alike"
    slot = np.array([i * A + legal[i][a] for i, a in zip(t.slot_inf, np.arange(t.NS) - t.off[t.slot_inf])])
    # walk down: chance's probability and both players' own slots
    chance, own = np.ones(t.n), [((), ())] * t.n
    before = [-1] * t.NI
    leaves = []
    for u in range(t.n):
        if t.kind[u] == 0:
            leaves.append((float(chance[u]), float(t.value[u] * 2 / t.range), [list(o) for o in own[u]]))
            continue
        p = t.kind[u] - 2
        if p >= 0:
            before[t.infoset[u]] = own[u][p][-1] if own[u][p] else -1
        for e in range(t.first[u], t.first[u] + t.nedges[u]):
            v = t.echild[e]
            chance[v], own[v] = chance[u] * (t.cprob[e] if p < 0 else 1.0), own[u]
            if p >= 0:
                own[v] = tuple(o + (int(slot[t.slot[e]]),) if q == p else o for q, o in enumerate(own[u]))
    out = dict(game=game, actions=A, player=t.player.tolist(), before=before, legal=[legal[i] for i in range(t.NI)], inputs=[inputs[i] for i in range(t.NI)],
               chance=[x[0] for x in leaves], value=[x[1] for x in leaves], own=[x[2] for x in leaves])
    path(game).parent.mkdir(parents=True, exist_ok=True)
    path(game).write_text(json.dumps(out))
    print(f"{game}: {t.n:,} nodes, {len(leaves):,} leaves, {t.NI} infosets, {A} kinds of action, {len(inputs[0])} inputs")


if __name__ == "__main__":
    for g in STEP + SIX:
        prepare(g)
