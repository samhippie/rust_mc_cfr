"""Dropped moves: clearly better moves that a player has stopped trying at places it often visits (follow-ups of batch 7, definition at the top of research_topics_7/follow-ups.md in claude-scratch)

    python experiments/dropped_moves.py          topic 61's seven arms again: a 14.7 of 109, b 0.6, s 10.4, x 16.3, x20 2.7, tables 0 places a run at pass 1,000

A place counts if it has 10 visits a pass or more in self-play, one move is worth at least 0.1 in payoffs (range 2) more than every other one while both players go on as they play now, and that move has a chance
under 0.1%. What a move is worth counts on arriving at the place: every end through it weighs chance x the opponent's plan x the player's own plan AFTER that move. Moves that the opponent never lets happen have no worth.
Written from the game file alone (numpy), so it also serves as a second scorer: Game.error is NashConv over the payoff range. Checked against research_topics_7/checks/synthesis_check.py.
"""
import ctypes, glob, json, os, sys
import numpy as np


class Game:
    def __init__(s, path):
        g = json.load(open(path)); s.A, s.n, s.player, s.before, s.legal = g["actions"], len(g["player"]), np.array(g["player"]), g["before"], g["legal"]
        s.chance, s.value, own, s.none = np.array(g["chance"]), np.array(g["value"]), g["own"], len(g["player"]) * g["actions"]
        s.range = s.value.max() - s.value.min(); s.mask = np.zeros((s.n, s.A), bool); depth = [0] * s.n
        for i, l in enumerate(s.legal): s.mask[i, l] = True
        for i in range(s.n):
            b = s.before[i]
            while b >= 0: depth[i] += 1; b = s.before[b // s.A]
        s.order = sorted(range(s.n), key=lambda i: -depth[i]); k = max(len(o) for l in own for o in l)
        s.way = [np.array([l[p] + [s.none] * (k - len(l[p])) for l in own]) for p in (0, 1)]          # each player's own moves on the way to every end
        s.last = [np.array([l[p][-1] if l[p] else -1 for l in own]) for p in (0, 1)]

    def plans(s, q):
        f = np.append(np.asarray(q, float).ravel(), 1.0); return f, [f[x].prod(1) for x in s.way]

    def error(s, q):
        _, r = s.plans(q); total = 0.0
        for p in (0, 1):
            v, root = [0.0] * s.none, 0.0
            for e, x in zip(s.last[p], (1 - 2 * p) * s.value * s.chance * r[1 - p]):
                if e < 0: root += x
                else: v[e] += x
            for i in s.order:
                if s.player[i] == p:
                    b = max(v[i * s.A + a] for a in s.legal[i])
                    if s.before[i] < 0: root += b
                    else: v[s.before[i]] += b
            total += root
        return total / s.range

    def visits(s, q, games):
        _, r = s.plans(q); full, out = games * s.chance * r[0] * r[1], np.zeros(s.n)
        for w in s.way:
            for x in w.T: ok = x < s.none; np.add.at(out, x[ok] // s.A, full[ok])
        return out

    def worth(s, q):
        f, r = s.plans(q); num, den = np.zeros(s.none), np.zeros(s.none)
        for p in (0, 1):
            v, w, after = (1 - 2 * p) * s.value * 2 / s.range, s.chance * r[1 - p], np.ones(len(s.value))
            for x in s.way[p].T[::-1]:
                ok = x < s.none; m = (w * after)[ok]; np.add.at(num, x[ok], m * v[ok]); np.add.at(den, x[ok], m); after = after * f[x]
        with np.errstate(all="ignore"): V = np.where(den > 1e-12, num / den, np.nan).reshape(s.n, s.A)
        return np.where(s.mask, V, np.nan)


def dropped(g, q, games, visits=10, lead=0.1, chance=1e-3):
    """(dropped, with such a lead at all, the best move, its lead, visits a pass), one entry a place. `games`: games a pass in training"""
    V = np.nan_to_num(g.worth(q), nan=-9.0); o = np.sort(V, 1); ahead = np.where((g.mask.sum(1) < 2) | (o[:, -2] < -8), 0.0, o[:, -1] - o[:, -2]); best, n = V.argmax(1), g.visits(q, games)
    there = (n >= visits) & (ahead >= lead); return there & (np.asarray(q)[np.arange(g.n), best] < chance), there, best, ahead, n


if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40); H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t61/"; out = {}
    for x in sorted(glob.glob(H + "exact/*.json")):
        s = os.path.basename(x)[:-5]; g = Game(glob.glob(H + f"games/signal_seed_{s}_ranks_*.json")[0])
        for a in ("a", "b", "s", "x", "x20", "ta", "tb"):
            j = json.load(open(H + f"parts/{s}-{a}.json")); P = np.fromfile(H + f"parts/{s}-{a}.f64").reshape(-1, g.n, g.A)
            for i, q in zip(j["index"], P):
                if i[0] == "net" and i[2] == 1000: d = dropped(g, q, 49880); out.setdefault(a, []).append((d[0].sum(), d[1].sum()))
    for a, x in out.items(): print(a, "%.1f of %.0f" % tuple(np.mean(x, 0)))
