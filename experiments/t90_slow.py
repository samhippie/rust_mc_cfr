"""Topic 90: the second calculation, without PyTorch and without t90_exact.py (C:/Users/Sam/.venvs/cfr-lab), from the game files' ends one by one. Prints no error of play

    python t90_slow.py walk              tests 2 and 4: t90/tests/cases against sums over the ends in plain Python
    python t90_slow.py worths BET ...    test 5: worths and visits of the stored play against b12_lib.worths, guesses against the network worked out by NumPy (draft c's pt.py), units and sign; e; the shuffled errors' groups
    python t90_slow.py check             after the runs: every part's size, settings, index, finite, places add up to 1, empty and illegal moves; what the misjudgment's fields hold
"""

import collections
import json
import sys

sys.dont_write_bytecode = True
import numpy as np
import t90_core as K
import b12_lib
import pt


def say(ok, text):
    print(f"{'ok  ' if ok else 'FAIL'} {text}", flush=True)
    return bool(ok)


def walk():
    about = json.loads((K.HOME / "tests/cases.json").read_text())
    x = np.fromfile(K.HOME / "tests/cases.f64").reshape(len(about["cases"]), K.PLACES, 7)
    g = json.loads(K.game(about["bet"]).read_text())
    A, out = g["actions"], []
    plays = {}
    for k, (name, lam) in enumerate(about["cases"]):
        plays.setdefault(name, []).append((lam, x[k]))
    for name, todo in plays.items():
        q, e = todo[0][1][:, :3].ravel().tolist(), todo[0][1][:, 3].tolist()
        assert all((y[:, :4] == todo[0][1][:, :4]).all() for _, y in todo)
        weight, follows, found = collections.Counter(), collections.Counter(), [collections.Counter() for _ in todo]
        for own, chance in zip(g["own"], g["chance"]):
            for p in (0, 1):
                mine, w = own[p], chance
                for s in own[1 - p]:
                    w *= q[s]
                for j, s in enumerate(mine):
                    ahead = mine[j + 1:]
                    u = w
                    for a in ahead:
                        u *= q[a]
                    weight[s] += u
                    follows[s] += u * bool(ahead)
                    for (lam, _), f in zip(todo, found):
                        f[s] += u * sum((1 - lam) * lam ** i * e[a // A] for i, a in enumerate(ahead))
        assert len(weight) == sum(map(len, g["legal"]))
        for (lam, y), f in zip(todo, found):
            m = y[:, 4:]
            off = max(abs(f[s] / weight[s] - m[s // A, s % A]) for s in weight)
            out.append(say(off < 1e-12, f"2 {about['bet']}, {name}, lambda {lam}: largest difference {off:.1e} over {len(weight)} moves (largest misjudgment {np.abs(m).max():.3f})"))
            if "everywhere" not in name:
                continue
            seat = int(name[-1]) - 1                                        # test 4: a constant error
            player, legal = np.array(g["player"]), g["legal"]
            for s in weight:                                                # what it should be, at lambda 0: the constant x the chance that the seat has another place before the end
                if player[s // A] == seat and lam == 0:
                    assert abs(m[s // A, s % A] - 0.1 * follows[s] / weight[s]) < 1e-12
            real = [i for i in range(K.REAL) if player[i] == seat]
            assert not np.abs(m[player != seat]).any()
            for facing in (True, False):
                at = [i for i in real if (0 in legal[i]) == facing]
                by = {a: m[[i for i in at if a in legal[i]], a] / 0.1 for a in range(A) if any(a in legal[i] for i in at)}
                gap = max(max(m[i, a] for a in legal[i] if a) - min(m[i, a] for a in legal[i] if a) for i in at) / 0.1
                print(f"     4 player {seat + 1}, lambda {lam}, {'facing a bet' if facing else 'no bet to face'}, {len(at)} places: misjudgment over the constant, by move: " + ", ".join(f"{'fold' if a == 0 else 'check or call' if a == 1 else 'bet or raise'} {v.min():.3f} to {v.max():.3f}" for a, v in by.items())
                      + f"; largest gap between two moves other than the fold {gap:.3f}")
    return all(out)


def worths(*bets):
    out = []
    for bet in bets:
        g = b12_lib.Game(K.game(bet))
        raw = json.loads(K.game(bet).read_text())
        about = json.loads(K.errors(bet).with_name(K.errors(bet).name + ".json").read_text())
        x = np.fromfile(f"{K.errors(bet)}.f64").reshape(2, len(K.ROWS), K.PLACES)
        _, plays = b12_lib.plays(K.stored(bet), g)
        W = pt.load(f"{K.stored(bet)}.pt")["at"][1000]["weights"]
        inputs, before, step = np.array(raw["inputs"], float), np.array(raw["before"]), np.zeros(g.n, int)
        for i in range(g.n):                                                # own moves made so far, from the file's `before`
            b = before[i]
            while b >= 0:
                step[i] += 1
                b = before[b // g.A]
        kind = np.where(g.ok.sum(1) == 1, 2, g.ok[:, 0])
        off, like = collections.defaultdict(float), []
        for r, s in enumerate(K.SEEDS):
            guess, worth, e, visits, shuffled, source = x[r]
            q = plays["net", s, 1000]
            q = q / q.sum(1, keepdims=True)
            w, v = g.worths(q)
            off["worth"] = max(off["worth"], np.abs((w * q).sum(1) - worth).max())
            off["visits"] = max(off["visits"], np.abs(v - visits).max())
            logits, V = pt.forward(W, inputs, r)
            z = np.exp(np.where(g.ok, logits, -np.inf) - np.where(g.ok, logits, -np.inf).max(1, keepdims=True))
            off["guess"] = max(off["guess"], np.abs(V - guess).max())
            off["play of the weights"] = max(off["play of the weights"], np.abs(z / z.sum(1, keepdims=True) - q).max())
            off["e"] = max(off["e"], np.abs(e - ((V - (w * q).sum(1)))).max())
            source = source.astype(int)
            assert (np.sort(source) == np.arange(g.n)).all() and (shuffled == e[source]).all()
            assert (g.seat[source] == g.seat).all() and (step[source] == step).all() and (kind[source] == kind).all()
            for key in {*zip(g.seat, step, kind)}:                          # the fifths, sorted here again
                at = np.flatnonzero((g.seat == key[0]) & (step == key[1]) & (kind == key[2]))
                fifth = np.empty(g.n, int)
                fifth[at[np.argsort(visits[at], kind="stable")]] = np.arange(len(at)) * 5 // len(at)
                assert (fifth[source[at]] == fifth[at]).all()
            for p in (0, 1):                                                # units and sign: the guess against the worth, seat by seat
                m = g.seat == p
                c = np.cov(guess[m], worth[m], aweights=visits[m])
                like.append((c[0, 1] / (c[0, 0] * c[1, 1]) ** .5, c[0, 1] / c[1, 1]))
        ok = off["worth"] < 1e-12 and off["visits"] < 1e-12 and off["guess"] < 1e-5 and off["e"] < 1e-5 and off["play of the weights"] < 1e-5 and min(a for a, _ in like) > 0.8
        out.append(say(ok, f"5 {bet}, both seeds, largest differences: " + ", ".join(f"{k} {v:.1e}" for k, v in off.items()) + "; guess on worth, by seat and seed: correlation " + " ".join(f"{a:.3f}" for a, _ in like) + ", slope " + " ".join(f"{b:.2f}" for _, b in like)))
        print("     rms of e: " + "; ".join(", ".join(f"{k} {v:.4f}" for k, v in m.items()) for m in about["rms_by_visits"]) + f"; smallest group {min(c[-1] for m in about['cells'] for c in m)} places, {len(about['cells'][0])} groups")
    return all(out)


def check():
    out, seen = [], 0
    for bet in K.BETS:
        g = json.loads(K.game(bet).read_text())
        ok = np.zeros((K.PLACES, K.MOVES), bool)
        for i, l in enumerate(g["legal"]):
            ok[i, l] = True
        for name, arm, s in K.runs(bet):
            stem = K.HOME / "parts" / name
            j, x = json.loads(stem.with_name(name + ".json").read_text()), np.fromfile(f"{stem}.f64").reshape(len(K.KEPT), K.PLACES, K.MOVES)
            which, lam = K.ARMS[arm]
            want = dict(arm=arm, errors=which, seed=s, lam=lam, alpha=0.1, every=100, share=0.05, passes=2000, shuffle_seed=K.shuffle_seed(bet, s) if arm == "arm4" else None)
            fine = j["settings"] == want and j["index"] == [["exact", s, t] for t in K.KEPT] and j["game"] == K.file(bet)
            fine &= bool(np.isfinite(x).all() and np.abs(x.sum(2) - 1).max() < 1e-12 and not x[:, ~ok].any() and (x[:, K.REAL:, 1] == 1).all() and (x[:, ok] > 0).all())
            fine &= (j["misjudgment"] is None) == (arm == "arm0")
            if arm != "arm0":
                fine &= all(np.isfinite(list(v.values())).all() and 0 < v["by_play"] < 1 and 0 < v["moves_alike"] < 1 for v in j["misjudgment"].values()) and set(j["misjudgment"]) == {"stored", "final"}
            seen += fine
            if not fine:
                out.append(say(False, f"{name}"))
    return say(seen == 42 and not out, f"{seen} of 42 parts whole: settings, index, finite, every place adds up to 1, legal moves above 0, illegal ones 0, empty moves 1")


if __name__ == "__main__":
    good = dict(walk=walk, worths=worths, check=check)[sys.argv[1]](*sys.argv[2:])
    sys.exit(not good)
