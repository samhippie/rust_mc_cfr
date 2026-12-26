"""F12: checks, trainings and the aim as a table            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python f12_run.py tests                 the three aims against a walk over the endings in plain Python, on one Goofspiel and one card game
    python f12_run.py check                 V through this code on the first Goofspiel, bit for bit topic 76's stored run
    python f12_run.py aim                   the aim played as a table, 1,000 passes, on all twelve games and with each setting -> results/f12-aim.csv
    python f12_run.py main FAMILY ARM       the parts that are missing. Prints no result

The trainer is topic 76's pinned one (t76/bin, hashes checked), only called: `learn` looks up `lift` and `aims` in its module, and these two are given other settings there. Nothing else can differ.
"""

import json
import math
import sys
import time

sys.dont_write_bytecode = True
import f12_core as K                                                        # first: it sets the processor
from f12_core import C, R

TURN = C.Turn()
R.TURN = TURN                                                               # topic 76's `pause` lets go of this lock every minute


def trainer(arm):
    T = R.learner()
    lift, aims = getattr(T, "own", (T.lift, T.aims))
    T.own, (floor, in_turn) = (lift, aims), K.SETTINGS[arm]
    T.lift = lambda game, play: lift(game, play, floor)
    T.aims = lambda game, play, toward, alpha, step=1.0: aims(game, play, toward, alpha, step, in_turn)
    return T


def train(game, arm, folder="parts"):
    s = K.part(game, arm, folder)
    if R.there(s):
        return s
    assert game not in C.HELD and (arm != "V" or folder == "check")
    s.parent.mkdir(parents=True, exist_ok=True)
    TURN.piece(80 if K.family_of(game) == "cards" else 60)
    begun = time.process_time()
    trainer(arm).train(str(s), str(K.file(game)), list(K.SEEDS), 1000, f"arm:V,rate:{K.RATE}", R.pause)
    j = json.loads(open(f"{s}.json").read())
    C.write(s.with_name(s.name + ".json"), json.dumps(j | dict(arm=arm, floor=K.SETTINGS[arm][0], in_turn=K.SETTINGS[arm][1])))
    C.note(f"{folder}/{s.name}")
    print(f"  {time.strftime('%H:%M:%S')} {folder}/{s.name}: {time.process_time() - begun:.0f} core-seconds", flush=True)
    return s


def check():
    game = K.games("goofspiel")[0]
    new, old = R.kept(train(game, "V", "check")), R.kept(K.part(game, "V"))
    same = [new.get(k) == b for k, b in old.items()]
    good = all(same) and len(new) == len(old) == 38
    print(f"{'ok  ' if good else 'FAIL'} V on {game}: {sum(same)} of {len(old)} kept policies bit for bit topic 76's", flush=True)
    return good


def tests():
    import torch
    ok = []
    for game in (K.games("goofspiel")[0], K.games("cards")[0]):
        TURN.piece(20)
        data, draw, alpha = json.loads(K.file(game).read_text()), torch.Generator().manual_seed(12), 0.045
        for arm, (floor, in_turn) in K.SETTINGS.items():
            T = trainer(arm)
            g = T.L.Game(str(K.file(game)))
            soft = lambda size: torch.softmax(torch.where(g.legal, size * torch.randn(g.NI, g.A, dtype=torch.float64, generator=draw), -math.inf), 1)      # noqa: B023, E731
            play, toward = soft(9), T.N.with_share(g, torch.where(g.legal, soft(2).log(), -1e9), 0.05)
            aim = T.aims(g, T.lift(g, play), toward, alpha)
            # by hand
            low = 0
            P = []
            for i, legal in enumerate(data["legal"]):
                x = {a: max(float(play[i, a]), floor) for a in legal}
                low += sum(float(play[i, a]) < floor for a in legal)
                P.append({a: v / sum(x.values()) for a, v in x.items()})
            A, hand = g.A, [None] * g.NI
            for p in (0, 1):
                other = [hand[i] if p == 1 and in_turn and data["player"][i] == 0 else P[i] for i in range(g.NI)]
                up, down = {}, {}
                for c, v, own in zip(data["chance"], data["value"], data["own"]):
                    r = c * math.prod(other[s // A][s % A] for s in own[1 - p])
                    for s in reversed(own[p]):
                        up[s], down[s] = up.get(s, 0.0) + r * (v if p == 0 else -v), down.get(s, 0.0) + r
                        r *= P[s // A][s % A]
                for i, legal in enumerate(data["legal"]):
                    if data["player"][i] == p:
                        x = {a: (math.log(P[i][a]) + alpha * float(toward[i, a]) + (up[i * A + a] / down[i * A + a] if down.get(i * A + a, 0) > 0 else 0.0)) / (1 + alpha) for a in legal}
                        most = max(x.values())
                        total = sum(math.exp(v - most) for v in x.values())
                        hand[i] = {a: math.exp(v - most) / total for a, v in x.items()}
            off = max(abs(float(aim[i, a]) - math.log(hand[i][a])) for i, legal in enumerate(data["legal"]) for a in legal)
            ok.append(off < 1e-9 and (low > 0) == (arm != "V-nofloor" or low > 0) and (low > 20 or arm == "V-nofloor"))
            print(f"{'ok  ' if ok[-1] else 'FAIL'} {arm} on {game}: its aim, worked out ending by ending; {low} moves lay under {floor:g}; the logs are off by {off:.0e}", flush=True)
    TURN.end()
    print(f"{sum(ok)} of {len(ok)} hold")
    C.write(C.HOME / "tested.json", json.dumps(dict(go=all(ok))))
    return all(ok)


def aim():
    """As t76_aim.table: the aim itself is the next play, no network"""
    rows = []
    for family in ("goofspiel", "cards"):
        for name in K.games(family):
            for arm, (floor, in_turn) in K.SETTINGS.items():
                TURN.piece(8)
                T = trainer(arm)
                torch, g = T.torch, T.L.Game(str(K.file(name)))
                play = g.legal.double() / g.legal.sum(1, keepdim=True)
                copy, average, out = play.clone(), None, []
                for t in range(1, 1001):
                    toward = T.N.with_share(g, copy.clamp_min(1e-300).log(), 0.05)
                    play = T.lift(g, torch.where(g.legal, T.aims(g, play, toward, 0.045).exp(), 0.0))
                    if t >= 200:
                        average = play.clone() if average is None else 0.99 * average + 0.01 * play
                    if t % 100 == 0:
                        copy = play.clone()
                    if t in K.READ:
                        out.append((2 * g.nash_conv(play), 2 * g.nash_conv(average)))
                rows.append(dict(family=family, game=name, arm=arm, floor=floor, way="in turn" if in_turn else "at once", play=sum(a for a, _ in out) / 3, averaged=sum(b for _, b in out) / 3))
        for arm in K.SETTINGS:
            x = [r for r in rows if (r["family"], r["arm"]) == (family, arm)]
            print(f"{family:>9} {arm:>9}: play {sum(r['play'] for r in x) / 6:.4f} (most {max(r['play'] for r in x):.4f}), averaged {sum(r['averaged'] for r in x) / 6:.4f}", flush=True)
    TURN.end()
    C.table(C.RESULTS / "f12-aim.csv", rows)


def main(family, arm):
    for name in ("tested.json", "read-tested.json"):
        assert json.loads((C.HOME / name).read_text())["go"], name
    for game in K.games(family):
        train(game, arm)
    print(f"{family} {arm}: all parts are there; {C.spent():.0f} core-seconds")


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    stages = dict(tests=tests, check=check, aim=aim, main=main)
    if what not in stages:
        sys.exit(__doc__)
    C.begin(" ".join([what, *rest]))
    good = stages[what](*rest)
    TURN.end()
    sys.exit(good is False)
