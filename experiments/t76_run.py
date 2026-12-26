"""Topic 76: games, arms, checks and trainings            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t76_run.py pin                 this folder's t76_learn.py -> t76/bin, with the hashes of all pinned files. Refused once anything has been trained
    python t76_run.py check               P on signal 68386 bit for bit as topic 61's own loop left it in t69/parts/68386-exact
    python t76_run.py tests               the losses, written out move by move: V's gradient as KL-PPO's, M's and E's first step as NeuRD's push, PT's loss over one seat's decisions; a hundred passes of PT on games of other shapes
    python t76_run.py onepass             one pass of V, M and E on a used dice game, not kept: the 32 steps bring the network nearer to the aim it was given
    python t76_run.py rates ARM           the rates for one arm, seed 1, on the two used games of `TUNE` -> HOME/rates; says which is best, with one step more at an edge. FAMILY after it: that one alone
    python t76_run.py beside              P at 0.003 and 0.01 on the Goofspiel on which the other arms' rates were tried, seed 1. Asked for after V's result; it stands beside the text, no line reads it
    python t76_run.py main FAMILY ARM=RATE ...      the parts that are missing: goofspiel (the six games of t76/games.json), cards (topic 69's six), k1 (topic 72's first four)

A PART is one arm at one rate on one game, both seeds side by side, 1,000 passes (PT and PL 2,000): HOME/parts/GAME-ARM-RATE.*, in t76_learn.py's form. `main` prints no result.
PT also gets STEM.moved.csv: for every pass how far each seat's play moved, the mean over its places with a choice, by their visits in the play before the pass, of half the summed difference (proposal 14). It is read from the training
loop's own variables at the beginning of the next pass, so the pinned trainer is the one that P was trained with.

P's rates were tried on the Goofspiel with a noise of 0.02 (`FIRST_TUNE`), whose exact play is pure; all other arms' on the same seed with 0.2 (proposal 11).
"""

import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import t71_core as C
import t72_core as K

C.BUDGET["t76"] = 1.5 * 3600                                                # core-seconds; t71_core stops before a piece that would cross them
C.use("t76")
BIN, GAMES = C.HOME / "bin", C.HOME / "games.json"
SIGNAL = "signal:seed={}:ranks=5:cap=3:suits=1:rounds=2:independent=0"
CARDS = (68386, 25566, 38385, 63022, 83384, 93803)                          # topic 69's; P without luck is stored there
TUNE = {"goofspiel": "goofspiel:4:info=winners+noise:0.2:58803", "cards": SIGNAL.format(68386)}
FIRST_TUNE = TUNE | {"goofspiel": "goofspiel:4:info=winners+noise:0.02:58803"}
ARMS = {"P": "arm:P", "P25": "arm:P,alpha:0.25", "PT": "arm:PT,every:200,avg_from:400", "PL": "arm:P,every:200,avg_from:400", "V": "arm:V", "M": "arm:M", "E": "arm:E"}
PASSES = {"PT": 2000, "PL": 2000}                                           # PL, "P long": PT without the turns (control 17)
RATES, WIDER = (0.0003, 0.001, 0.003), (0.0001, 0.01)                       # WIDER: one step more at an edge
PRICE = {"cards": 80, "goofspiel": 60, "k1": 30}                            # core-seconds of a part with both seeds: guesses, replaced by the ones measured


def games(family):
    if family == "cards":
        return [SIGNAL.format(s) for s in CARDS]
    if family == "k1":
        return [g for _, _, g in K.chosen("K1")[:4]]
    return json.loads(GAMES.read_text())["games"]


def file(game):
    """The learner's file: topic 69's, topic 72's or this topic's; the first two are only read"""
    name = f"{C.file_of(game)}.json"
    return next(p for p in (C.DATA / "t69/games" / name, C.DATA / "t72/games" / name, C.HOME / "games" / name) if p.exists())


def family_of(game):
    return "cards" if game.startswith("signal") else "goofspiel" if game.startswith("goofspiel") else "k1"


def stem(game, arm, rate, folder="parts"):
    return C.HOME / folder / f"{C.file_of(game)}-{arm}-{rate:g}"


def stored(seed):
    """P at 0.001 on a signal game, as topic 69 left it"""
    return C.DATA / "t69/parts" / f"{seed}-exact"


def there(s):
    return s.with_name(s.name + ".csv").exists()


def price(family, arm, seeds):
    f = C.HOME / "took.jsonl"
    same = [r["cpu"] for r in map(json.loads, f.read_text().splitlines()) if (r["family"], r["arm"], r["seeds"]) == (family, arm, seeds)] if f.exists() else []
    return same[-1] if same else PRICE[family] * PASSES.get(arm, 1000) / 1000 * (1 if seeds == 2 else 0.7)


def learner():
    """The pinned trainer"""
    os.environ["T51_CORE"] = str(C.CORE)
    for line in (BIN / "sha256.txt").read_text().splitlines():
        h, name = line.split(" *")
        assert C.sha(BIN / name) == h, name
    sys.path.insert(0, str(BIN))
    import t76_learn as T
    assert Path(T.__file__).resolve().parent == BIN.resolve()
    return T


TURN = C.Turn()


def pause(t):
    """At the beginning of every pass: the lock is let go for a moment about every minute"""
    if TURN.held and time.time() - TURN.begun > 55:
        TURN.end()
        TURN.piece(50)


class Moves:
    """In place of `pause`: how far each seat's play moved in the pass before. PT: seat 1 learns in odd passes, seat 2 in even ones"""

    def __init__(self, T, path, seeds):
        self.T, self.g, self.seeds, self.rows, self.before = T, T.L.Game(str(path)), seeds, [], None
        self.choice = self.g.legal.sum(1) > 1

    def add(self, t, old, new):
        """Pass t brought the play from `old` to `new`, both runs x places x moves"""
        for s, a, b in zip(self.seeds, old, new):
            n = self.T.visits(self.g, self.g.reach(self.g.plan(a))) * self.choice
            far = ((b - a).abs() * self.g.legal).sum(1) / 2
            x = [float((n * far)[self.g.player == p].sum() / n[self.g.player == p].sum()) for p in (0, 1)]
            self.rows.append(dict(seed=s, t=t, learning=x[(t - 1) % 2], resting=x[t % 2]))

    def __call__(self, t):
        pause(t)
        now = sys._getframe(1).f_locals["old"].double().exp()               # the play at the beginning of pass t
        if self.before is not None:
            self.add(t - 1, self.before, now)
        self.before = now


def train(T, game, arm, rate, folder="parts", seeds=(1, 2)):
    s = stem(game, arm, rate, folder)
    if there(s):
        return s
    assert game not in C.HELD
    s.parent.mkdir(parents=True, exist_ok=True)
    seconds = price(family_of(game), arm, len(seeds))
    TURN.piece(seconds)
    begun, wall = time.process_time(), time.time()
    watch = Moves(T, file(game), seeds) if arm == "PT" else None
    T.train(str(s), str(file(game)), list(seeds), PASSES.get(arm, 1000), f"{ARMS[arm]},rate:{rate}", watch or pause)
    if watch:
        C.table(f"{s}.moved.csv", watch.rows)
    took = time.process_time() - begun
    C.note(f"{folder}/{s.name}")
    with open(C.HOME / "took.jsonl", "a") as f:
        f.write(json.dumps(dict(family=family_of(game), arm=arm, seeds=len(seeds), cpu=round(took, 1), part=f"{folder}/{s.name}")) + "\n")
    print(f"  {time.strftime('%H:%M:%S')} {folder}/{s.name}: {took:.0f} core-seconds, {time.time() - wall:.0f} s", flush=True)
    return s


def level(s, seeds=(1, 2), who="average", ts=(800, 900, 1000)):
    x = [float(r[who]) for r in C.rows_of(f"{s}.csv") if int(r["t"]) in ts and int(r["seed"]) in seeds]
    assert len(x) == len(ts) * len(seeds)
    return sum(x) / len(x)


def kept(s):
    """{(who, seed, pass): the policy's bytes}"""
    j, b = json.loads(Path(f"{s}.json").read_text()), Path(f"{s}.f64").read_bytes()
    n = 8 * j["infosets"] * j["actions"]
    assert len(b) == n * len(j["index"])
    return {tuple(k): b[i * n:(i + 1) * n] for i, k in enumerate(j["index"])}


# ---------------------------------------------------------------- stages


def pin():
    if any((C.HOME / f).exists() for f in ("check", "rates", "parts")):
        sys.exit("something has been trained with the pinned files; they stay")
    for name in ("t29_learn.py", "t45_learn.py"):
        assert C.sha(BIN / name) == C.sha(C.BIN / name), name
    shutil.copyfile(Path(__file__).resolve().parent / "t76_learn.py", BIN / "t76_learn.py")
    C.write(BIN / "sha256.txt", "".join(f"{C.sha(BIN / n)} *{n}\n" for n in ("t29_learn.py", "t45_learn.py", "t76_learn.py")))
    print((BIN / "sha256.txt").read_text(), end="")


def check():
    old, new = kept(stored(68386)), kept(train(learner(), TUNE["cards"], "P", 0.001, "check"))
    same = [new.get(k) == b for k, b in old.items()]
    good = all(same) and len(same) == len(new) == 38
    print(f"{'ok  ' if good else 'FAIL'} P on signal 68386: {sum(same)} of {len(same)} kept policies bit for bit as stored in t69/parts/68386-exact ({len(new)} here)", flush=True)
    return good


def tests():
    import torch
    TUNE = FIRST_TUNE                                                       # as it was run
    T, ok = learner(), []
    N, L = T.N, T.L

    def say(name, good, text):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}: {text}", flush=True)

    def soft(g, size, draw):
        return torch.softmax(torch.where(g.legal, size * torch.randn(g.NI, g.A, dtype=torch.float64, generator=draw), -math.inf), 1)
    for name in TUNE.values():
        TURN.piece(20)
        g, draw, data, alpha = L.Game(str(file(name))), torch.Generator().manual_seed(76), json.loads(file(name).read_text()), 0.045
        play, toward = T.lift(g, soft(g, 3, draw)), N.with_share(g, torch.where(g.legal, soft(g, 2, draw).log(), -1e9), 0.05)
        z = torch.where(g.legal, torch.randn(g.NI, g.A, dtype=torch.float64, generator=draw), 0.0)
        aim = T.aims(g, play, toward, alpha)
        w = T.visits(g, g.reach(g.plan(play)))
        w = w / w.sum()
        # by hand, from here on: each move's worth by a walk over the endings, seat 1's against the play, seat 2's against seat 1's aim
        first = torch.where((g.player == 0)[:, None], torch.where(g.legal, aim.exp(), 0.0), play)
        up, down, came = {}, {}, [0.0] * g.NI
        P, F = play.tolist(), first.tolist()
        for c, v, own in zip(data["chance"], data["value"], data["own"]):
            both = c * math.prod(P[s // g.A][s % g.A] for o in own for s in o)
            for p, other in ((0, P), (1, F)):
                r = c * math.prod(other[s // g.A][s % g.A] for s in own[1 - p])
                for s in reversed(own[p]):
                    up[s], down[s] = up.get(s, 0.0) + r * (v if p == 0 else -v), down.get(s, 0.0) + r
                    r *= P[s // g.A][s % g.A]
                    came[s // g.A] += both
        total = sum(came)
        hand, push = torch.zeros(g.NI, g.A, dtype=torch.float64), torch.zeros(g.NI, g.A, dtype=torch.float64)
        for i in range(g.NI):
            legal = data["legal"][i]
            low = math.log(sum(math.exp(float(z[i, a])) for a in legal))
            lp = {a: float(z[i, a]) - low for a in legal}
            q = {a: up[i * g.A + a] / down[i * g.A + a] if down.get(i * g.A + a, 0) > 0 else 0.0 for a in legal}
            goal = {a: -q[a] + (lp[a] - math.log(P[i][a])) + alpha * (lp[a] - float(toward[i, a])) for a in legal}      # KL-PPO: worth, brake to the old play, pull to the copy
            mean = sum(math.exp(lp[a]) * goal[a] for a in legal)
            worth = {a: q[a] + alpha * (float(toward[i, a]) - math.log(P[i][a])) for a in legal}
            for a in legal:
                hand[i, a], push[i, a] = came[i] / total * math.exp(lp[a]) * (goal[a] - mean), -(worth[a] - sum(worth.values()) / len(legal)) / len(legal) / (1 + alpha)

        def gradient(at, weight, alike):
            x = at[None].clone().requires_grad_()
            return torch.autograd.grad(T.taught(g, x, aim, weight[None], alike).sum(), x)[0][0]
        off = (gradient(z, w, False) * (1 + alpha) - hand).abs().max()
        say(f"V on {name}", off < 1e-12 < 1e-4 < hand.abs().max(), f"1 + pull times its gradient is KL-PPO's, written out for {g.NI} places move by move; off by {off:.0e}, the largest is {hand.abs().max():.0e}")
        at, by = torch.where(g.legal, play.log(), 0.0), (torch.tensor(came, dtype=torch.float64) / total)[:, None]
        off = (gradient(at, w, True) - by * push).abs().max()
        say(f"M on {name}", off < 1e-12 < 1e-4 < (by * push).abs().max(), f"from its own play the first step is NeuRD's push with the pull in the worth, a place by its visits; off by {off:.0e}, the largest is {(by * push).abs().max():.0e}")
        many = (g.legal.sum(1) > 1).double()
        off = (gradient(at, many / many.sum(), True) - push / many.sum()).abs().max()
        say(f"E on {name}", off < 1e-12, f"the same push, {int(many.sum())} places with a choice alike; off by {off:.0e}")
    # PT, and P by the same code: the loss over single decisions
    for name in (C.DATA / "f5/games/duel_seed_55245.json", file(TUNE["goofspiel"]), file(TUNE["cards"])):
        TURN.piece(20)
        g, draw, data, alpha = L.Game(str(name)), torch.Generator().manual_seed(77), json.loads(name.read_text()), 0.045
        play, new, v = T.lift(g, soft(g, 1, draw)), torch.randn(1, g.NI, g.A, generator=draw), torch.randn(1, g.NI, generator=draw)
        toward, old, worth = soft(g, 1, draw).clamp_min(1e-30).log().float(), play.clamp_min(1e-30).log().float(), torch.randn(g.NI, generator=draw)
        n = (g.reach(g.plan(play)) * N.BATCH).float()
        lp = torch.log_softmax(torch.where(g.legal, new[0], L.MASKED), 1).double()
        for seat in (None, 0, 1):
            sums, spread = T.counted(g, worth, n, seat)
            L.CLIP = 0.2
            mine = L.loss_of(g, lambda: (new, v), old[None], toward[None], spread[None], torch.tensor([alpha]), *(x for x in sums))[0].item()      # noqa: B023
            seen = []
            for m, end, own in zip(n.tolist(), data["value"], data["own"]):
                for p in (0, 1) if seat is None else (seat,):
                    x, after, later = own[p], 0.0, end if p == 0 else -end
                    for s in reversed(x):
                        i = s // g.A
                        after = later - float(worth[i]) + 0.95 * after
                        later = float(worth[i])
                        seen.append((m, s, after))
            total = sum(m for m, _, _ in seen)
            mean = sum(m * a for m, _, a in seen) / total
            width = math.sqrt(sum(m * (a - mean) ** 2 for m, _, a in seen) / total) + 1e-8
            pulls = (lp.exp() * torch.where(g.legal, lp - toward.double(), 0.0)).sum(1).tolist()
            LP, OLD, VAL = lp.tolist(), old.double().tolist(), v[0].double().tolist()
            loss = 0.0
            for m, s, a in seen:
                i, ratio = s // g.A, math.exp(LP[s // g.A][s % g.A] - OLD[s // g.A][s % g.A])
                loss += m / total * ((alpha * pulls[i] - min(ratio * a, min(max(ratio, 0.8), 1.2) * a)) / width + 0.5 * (VAL[i] ** 2 - 2 * (a + float(worth[i])) * VAL[i]))
            say(f"{'P' if seat is None else f'PT, seat {seat + 1}'} on {json.loads(name.read_text())['game']}", abs(mine - loss) < 1e-4 * max(1, abs(loss)), f"{mine:.6f}, over {len(seen):,} decisions by hand {loss:.6f}")
    # other shapes: a duel, topic 72's one-round cards, dice, a file whose seat 2 has no place at all
    f = C.HOME / "one-seat.json"
    shapes = [C.DATA / "f5/games/duel_seed_55245.json", file(K.chosen("K1")[-1][2]), C.DATA / "t72/games/liars_dice_3_skew_0.5_30727_noise_0.02_30727.json", f]
    C.write(f, json.dumps(dict(game="made up: one seat, one place", actions=3, player=[0], before=[-1], legal=[[0, 2]], inputs=[[0, 1]], chance=[1.0, 1.0], value=[1.0, -1.0], own=[[[0], []], [[2], []]])))
    for name in shapes:
        TURN.piece(10)
        g, keep, avg = L.Game(str(name)), {}, {}
        x = T.learn(g, [1, 2], 100, T.options(ARMS["PT"].replace("400", "50") + ",rate:0.003"), keep, avg)
        say(f"100 passes of PT, {g.NI} places, {g.A} kinds of move", all(math.isfinite(e) for r in x for e in r[2:]) and float((keep[100].sum(2) - 1).abs().max()) < 1e-6, "whole error by the last weights " + ", ".join(f"{r[2]:.4f}" for r in x))
    f.unlink()
    TURN.end()
    print(f"{sum(ok)} of {len(ok)} hold")
    return all(ok)


def onepass():
    import torch
    T, name, ok, seeds = learner(), C.DATA / "t72/games/liars_dice_3_skew_0.5_30727_noise_0.02_30727.json", [], [1, 2]
    N, L = T.N, T.L
    TURN.piece(10)
    for arm in T.TAUGHT:
        g, o, end = L.Game(str(name)), T.options(ARMS[arm] + ",rate:0.003,avg_from:1"), {}
        T.learn(g, seeds, 1, o, {}, {}, end)
        model, loss = L.Network(g, seeds), []
        with torch.no_grad():
            even = torch.log_softmax(torch.where(g.legal, 0.0, L.MASKED), 1)
            start = torch.log_softmax(torch.where(g.legal, model()[0], L.MASKED), 2).double().exp()
            aim = torch.stack([T.aims(g, T.lift(g, x), N.with_share(g, even, 0.05).double(), 0.045) for x in start]).float()
            w = torch.stack([T.visits(g, g.reach(g.plan(x))) for x in start]).float() if arm != "E" else (g.legal.sum(1) > 1).float().repeat(2, 1)
            for again in (False, True):
                if again:
                    for p, x in zip(model.parameters(), end["weights"]):
                        p.copy_(x)
                loss.append(T.taught(g, model()[0], aim, w / w.sum(1, keepdim=True), arm != "V").tolist())
        ok.append(all(b < a for a, b in zip(*loss)))
        print(f"{'ok  ' if ok[-1] else 'FAIL'} {arm}, one pass at 0.003: the distance to its aim falls from {loss[0][0]:.4f} and {loss[0][1]:.4f} to {loss[1][0]:.4f} and {loss[1][1]:.4f}", flush=True)
    return all(ok)


def rates(arm, *families):
    T = learner()
    for family, game in (FIRST_TUNE if arm == "P" else TUNE).items():
        if families and family not in families:
            continue

        def value(rate):
            stored = stem(game, arm, rate, "check")                         # the check's part has seed 1, too
            return level(stored if there(stored) else train(T, game, arm, rate, "rates", (1,)), (1,))      # noqa: B023
        x = {r: value(r) for r in RATES}
        best = min(x, key=x.get)
        if best in (RATES[0], RATES[-1]):
            more = WIDER[best == RATES[-1]]
            x[more] = value(more)
            best = min(x, key=x.get)
        print(f"{arm} on {game}, seed 1: whole error " + ", ".join(f"{r:g}: {x[r]:.4f}" for r in sorted(x)) + f"; best {best:g}" + (" (still at the edge)" if best in WIDER else ""), flush=True)
    TURN.end()


def beside():
    T = learner()
    for rate in (0.003, 0.01):
        print(f"P on {TUNE['goofspiel']}, seed 1, {rate:g}: whole error {level(train(T, TUNE['goofspiel'], 'P', rate, 'rates', (1,)), (1,)):.4f}", flush=True)


def main(family, *arms):
    T, todo = learner(), [(g, a, float(r)) for g in games(family) for a, r in (x.split("=") for x in arms)]
    if any(a != "P" for _, a, _ in todo):
        assert (C.HOME / "GO").exists(), "arms other than P wait for the coordinator's word"
    print(f"{sum(not there(stem(*j)) for j in todo)} of {len(todo)} parts to do; {C.spent():.0f} core-seconds so far", flush=True)
    for j in todo:
        train(T, *j)
    TURN.end()
    print(f"all {len(todo)} parts are there; {C.spent():.0f} core-seconds", flush=True)


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    stages = dict(pin=pin, check=check, tests=tests, onepass=onepass, rates=rates, beside=beside, main=main)
    if what not in stages:
        sys.exit(__doc__)
    if what == "rates" and rest[:1] != ["P"]:
        assert (C.HOME / "GO").exists(), "arms other than P wait for the coordinator's word"
    C.begin(f"{what} {' '.join(rest)}".strip()[:100])
    good = stages[what](*rest)
    TURN.end()
    sys.exit(good is False)
