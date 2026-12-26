"""Topics 71 and 72: the games as the learner reads them, in t29_views.py's format. Poker is t29_views.py's own; dice and Goofspiel are new (topic 72, amendment 7)            (C:/Users/Sam/.venvs/cfr-lab)

What a player sees, all 0 or 1:
  dice        player; own die (one of SIDES); for each bid whether it was made. Bids only rise, so the set of bids is the history
  Goofspiel   player; round (one of CARDS); own cards left (one bit each); for each past round the own card (one of CARDS) and whether the player won it, tied or lost. The prize follows from the round
Nothing shows the other's die, or player 1's bid to player 2 before the round ends. `prepare` stops if two histories of one place differ in their inputs, or if two places agree in them; `leaks` changes what is hidden in
every state and asks whether the inputs change.

PAYOFFS are scaled to a range of 2, as in t29_views.py, but Goofspiel's: they stay the game's own, a win about 1 (topic 72, amendment 10). Its noise of 0.2 stretches the range to 2.9 to 3.5; scaled to 2, a win would be worth 0.6 and the
pull of 0.045 be 1.6 times as strong as on cards.
"""

import json
import re
import subprocess

import t71_core as C

import numpy as np

import t27_noise
from t29_views import one_hot, poker

t27_noise.t08.LAB = str(C.LAB)                                              # the lab with `turn`


def numbers(text, key, brackets=r"\[(.*?)\]"):
    return [int(v) for v in re.findall(r"\d+", re.search(rf"\b{key}: {brackets}", text)[1])]


def dice(rules, state, player):
    sides = int(re.search(r"\bsides: (\d+)", rules)[1])
    a, b = re.search(r"hands: Some\(\(\[(\d+)\], \[(\d+)\]\)\)", state).groups()
    bids = numbers(state, "bids")
    assert bids == sorted(set(bids)) and len(bids) % 2 == player
    return [player] + one_hot(int((a, b)[player]) - 1, sides) + [int(k in bids) for k in range(2 * sides)]


def goofspiel(rules, state, player):
    cards = int(re.search(r"\bcards: (\d+)", rules)[1])
    mine, theirs = ([int(v) for v in re.findall(r"\d+", x)] for x in re.search(r"bids: \(\[(.*?)\], \[(.*?)\]\)", state).groups()[::1 - 2 * player])
    assert "winners_only: true" in rules and "random_order: false" in rules and numbers(state, "prizes") == list(range(cards, cards - len(mine) - 1, -1))
    x = [player] + one_hot(len(mine), cards) + [int(c not in mine) for c in range(1, cards + 1)]
    for r in range(cards - 1):
        done = r < len(mine)
        x += one_hot(mine[r] - 1 if done else -1, cards) + one_hot(1 - int(np.sign(mine[r] - theirs[r])) if done else -1, 3)
    return x


def order(family):
    """Sorts the kinds of moves: bids by quantity and face, then liar; Goofspiel's cards; fold, call, raise"""
    return {"liars-dice": lambda a: (9, 9) if a == "liar" else tuple(map(int, a.split("x"))), "goofspiel": int}.get(family, "fcr".find)


def states(game, exe=None):
    lines = subprocess.run([str(exe or C.VIEWS), game], check=True, capture_output=True, text=True, creationflags=C.IDLE).stdout.splitlines()
    return lines[0], [x.split("\t") for x in lines[1:]]


def look(family, rules, longest):
    return dict(dice=dice, goofspiel=goofspiel).get({"liars-dice": "dice"}.get(family, family), lambda r, s, p: poker(r, s, p, longest))


def prepare(game, path, exe=None):
    """Writes the file -> the tree"""
    assert game not in C.HELD
    family, t, (rules, rows) = game.split(":")[0], t27_noise.tree_of(game), states(game, exe)
    assert family in ("leduc", "kuhn", "signal", "liars-dice", "goofspiel") and len(rows) == int(t.dec.sum())
    kinds = sorted({a for r in rows for a in r[3].split(",")}, key=order(family))
    longest = 0 if family in ("liars-dice", "goofspiel") else max(len(re.findall(r"Call|Raise|Fold", m)) for r in rows for m in re.search(r"histories: \[(.*?)\], contributions", r[4])[1].split("], ["))
    see, A, inputs, legal = look(family, rules, longest), len(kinds), {}, {}
    for node, infoset, player, actions, state in rows:
        i = int(infoset)
        assert t.infoset[int(node)] == i and t.player[i] == int(player)
        x = see(rules, state, int(player))
        assert inputs.setdefault(i, x) == x, "two histories of an infoset look different"
        legal[i] = [kinds.index(a) for a in actions.split(",")]
    assert len(inputs) == t.NI and len({tuple(x) for x in inputs.values()}) == t.NI, "two infosets look alike"
    # from here on t29_views.prepare's lines
    slot = np.array([i * A + legal[i][a] for i, a in zip(t.slot_inf, np.arange(t.NS) - t.off[t.slot_inf])])
    chance, own, before, leaves = np.ones(t.n), [((), ())] * t.n, [-1] * t.NI, []
    for u in range(t.n):
        if t.kind[u] == 0:
            leaves.append((float(chance[u]), float(t.value[u] if game.startswith("goofspiel") else t.value[u] * 2 / t.range), [list(o) for o in own[u]]))
            continue
        p = t.kind[u] - 2
        if p >= 0:
            before[t.infoset[u]] = own[u][p][-1] if own[u][p] else -1
        for e in range(t.first[u], t.first[u] + t.nedges[u]):
            v = t.echild[e]
            chance[v], own[v] = chance[u] * (t.cprob[e] if p < 0 else 1.0), own[u]
            if p >= 0:
                own[v] = tuple(o + (int(slot[t.slot[e]]),) if q == p else o for q, o in enumerate(own[u]))
    C.write(path, json.dumps(dict(game=game, actions=A, player=t.player.tolist(), before=before, legal=[legal[i] for i in range(t.NI)], inputs=[inputs[i] for i in range(t.NI)],
                                  chance=[x[0] for x in leaves], value=[x[1] for x in leaves], own=[x[2] for x in leaves])))
    return t


def leaks(game):
    """Every state with what its player mustn't see changed: the other's die, player 1's bid of this round, the other's cards of past rounds as long as the winners stay -> states changed. Stops if an input changes"""
    rules, rows = states(game)
    see, n = look(game.split(":")[0], rules, 0), 0
    for _, _, player, _, state in rows:
        p, x = int(player), see(rules, state, int(player))
        others = []
        if game.startswith("liars-dice"):
            sides, hands = int(re.search(r"\bsides: (\d+)", rules)[1]), re.search(r"\(\[(\d+)\], \[(\d+)\]\)", state)
            for d in range(1, sides + 1):
                new = (hands[1], d) if p == 0 else (d, hands[2])
                others.append(state.replace(hands[0], f"([{new[0]}], [{new[1]}])"))
        else:
            others += [re.sub(r"pending: \w+(\(\d\))?", f"pending: {q}", state) for q in ("None", "Some(1)", "Some(2)", "Some(3)", "Some(4)")]
            b = re.search(r"bids: \(\[(.*?)\], \[(.*?)\]\)", state)
            mine, theirs = ([int(v) for v in re.findall(r"\d", b[k])] for k in ((1, 2) if p == 0 else (2, 1)))
            for r in range(len(mine)):
                for c in range(1, 5):
                    if np.sign(mine[r] - c) == np.sign(mine[r] - theirs[r]):
                        t = theirs[:r] + [c] + theirs[r + 1:]
                        others.append(state.replace(b[0], f"bids: ({mine if p == 0 else t}, {t if p == 0 else mine})"))
        assert state in others and all(see(rules, s, p) == x for s in others), state
        n += len(set(others)) - 1
    return n
