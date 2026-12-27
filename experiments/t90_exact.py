"""Topic 90: the exact update with misjudged credit, and the stored guesses' errors (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in t90/bin by t90_runs.py. Prints no error of play

    python t90_exact.py errors BET        guess, exact worth of own play and their difference for the stored S-l0 at pass 1,000, and the shuffled errors -> t90/errors
    python t90_exact.py time BET          40 passes of arm 0, arm 1 and arm 2, seconds only
    python t90_exact.py run BET FOLDER [NAME ...]      the bet's runs that aren't there yet (or the named ones) -> FOLDER

`values` gives a move's worth: the mean of the seat's own payoff after it if both go on by today's play, over the foe's hidden cards as they are likely at that place. `misjudgment` is a mean of the same kind.
"""

import ctypes
import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True
import t90_core as K
import t84_trainer as T                                                     # sets idle priority and one thread
import t29_learn as L
import torch

BIN = os.path.normcase(os.path.abspath(K.HOME / "bin"))
for m in (K, T, L):
    assert os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))) == BIN, m.__file__


def misjudgment(game, policy, p, reach, e, lam):
    """By place and move, for player p: the mean over what follows of (1 - lam) * sum of lam^k * e at the k-th own place after this one. reach: the places' counterfactual reach, as `values` gives it"""
    g = torch.zeros(game.NI * game.A + 1, dtype=torch.float64)              # by move, still times the reach of its place
    for level in reversed(game.levels):
        mine = level[game.player[level] == p]
        behind = (1 - lam) * e[mine] * reach[mine]
        if lam:
            behind = behind + lam * (g[:-1].view(game.NI, game.A)[mine] * policy[mine]).sum(1)
        g.index_add_(0, game.before[mine], behind)
    return g[:-1].view(game.NI, game.A) / reach.clamp_min(1e-300)[:, None]


def run(game, passes=K.PASSES, share=K.SHARE, e=None, lam=0.0, alpha=K.ALPHA, every=K.EVERY, keep=()):
    """t84_trainer.run (ref "last", eta 1) with a share of even play in the reference and misjudged credit; no error of play is worked out. -> {pass: policy after it}"""
    even = game.legal.double() / game.legal.sum(1, keepdim=True)
    pol, copied, kept = even.clone(), even.clone(), {}
    log = lambda x: x.clamp_min(1e-300).log()                               # noqa: E731
    seat = [(game.player == p)[:, None] for p in (0, 1)]
    for t in range(1, passes + 1):
        toward = (1 - share) * copied + share * even                       # anew from the raw copy
        for p in (0, 1):
            q, reach = T.values(game, pol, p)
            if e is not None:
                q = q + misjudgment(game, pol, p, reach, e, lam)
            x = (log(pol) + alpha * log(toward) + q) / (1 + alpha)
            pol = torch.where(seat[p], torch.softmax(torch.where(game.legal, x, -math.inf), 1), pol)
        if t % every == 0:
            copied = pol.clone()
        if t in keep:
            kept[t] = pol.clone()
    return kept


def size(game, policy, e, lam):
    """Root mean square of the misjudgment under `policy`, over places with more than one move, less its play-weighted mean at each place, over the payoff range.
    by_play: a move counts by its place's visits x its chance; moves_alike: by its place's visits, the legal moves of a place alike"""
    plan, many, out = game.plan(policy), game.legal.sum(1) > 1, dict(by_play=0.0, moves_alike=0.0)
    visited, span = 0.0, (game.value.max() - game.value.min()).item()
    for p in (0, 1):
        _, reach = T.values(game, policy, p)
        m = misjudgment(game, policy, p, reach, e, lam)
        m = torch.where(game.legal, m - (m * policy).sum(1, keepdim=True), 0.0) ** 2
        on = many & (game.player == p)
        visits = (reach * plan[game.before])[on]
        visited += visits.sum().item()
        out["by_play"] += (visits * (m * policy).sum(1)[on]).sum().item()
        out["moves_alike"] += (visits * (m.sum(1) / game.legal.sum(1))[on]).sum().item()
    return {k: math.sqrt(v / visited) / span for k, v in out.items()} | dict(visits=visited)


# ---------------------------------------------------------------- the stored guesses


def stored(game, bet):
    """The stored S-l0 at pass 1,000: for each seed its play (each place brought to a sum of exactly 1; it was kept in single precision) and its guesses; and how far the play of the weights lies from the kept play"""
    j = json.loads((K.stored(bet).with_name(K.stored(bet).name + ".json")).read_text())
    assert (j["lambda"], j["passes"], j["infosets"], j["actions"]) == (0.0, 1000, K.PLACES, K.MOVES) and j["variant"] == "net=alpha:0.1,share:0.05,games:2000,avg:0.99,avg_from:200,touch:1"
    x = torch.from_file(f"{K.stored(bet)}.f64", size=len(j["index"]) * K.PLACES * K.MOVES, dtype=torch.float64).view(len(j["index"]), K.PLACES, K.MOVES)
    model = L.Network(game, list(K.SEEDS))
    weights = torch.load(f"{K.stored(bet)}.pt")["at"][1000]["weights"]
    with torch.no_grad():
        for p, w in zip(model.parameters(), weights, strict=True):
            assert p.shape == w.shape
            p.copy_(w)
        logits, guess = model()
        again = torch.log_softmax(torch.where(game.legal, logits, L.MASKED), 2).double().exp()
    out, far = [], 0.0
    for r, s in enumerate(K.SEEDS):
        kept = x[j["index"].index(["net", s, 1000])].clone()
        far = max(far, (kept - again[r]).abs().max().item())
        kept = torch.where(game.legal, kept, 0.0)
        out.append((kept / kept.sum(1, keepdim=True), guess[r].double().clone()))
    return out, far


def worths(game, policy):
    """Every own place's exact worth if both go on by `policy`, each seat's from its own view; and how often a game comes by"""
    plan, worth, visits = game.plan(policy), torch.zeros(game.NI, dtype=torch.float64), torch.zeros(game.NI, dtype=torch.float64)
    for p in (0, 1):
        q, reach = T.values(game, policy, p)
        m = game.player == p
        worth[m], visits[m] = (q * policy).sum(1)[m], (reach * plan[game.before])[m]
    return worth, visits


def cells(game, visits):
    """The groups of arm 4: seat, own moves made so far, kind (fold not legal, fold legal, empty), and the fifth of the places of like seat, step and kind when sorted by visits"""
    step = torch.zeros(game.NI, dtype=torch.long)
    for d, level in enumerate(game.levels):
        step[level] = d
    kind = torch.where(game.legal.sum(1) == 1, 2, game.legal[:, 0].long())
    out = {}
    for key in sorted(set(zip(game.player.tolist(), step.tolist(), kind.tolist()))):
        at = ((game.player == key[0]) & (step == key[1]) & (kind == key[2])).nonzero()[:, 0]
        at = at[torch.argsort(visits[at], stable=True)]
        for f in range(5):
            out[*key, f] = at[f * len(at) // 5:(f + 1) * len(at) // 5]
    return out


def errors(bet):
    game = L.Game(K.game(bet))
    assert (game.NI, game.A) == (K.PLACES, K.MOVES) and game.value.max() - game.value.min() == 2
    players, far = stored(game, bet)
    data, groups, rms = [], [], []
    for s, (policy, guess) in zip(K.SEEDS, players):
        worth, visits = worths(game, policy)
        e, source = guess - worth, torch.arange(game.NI)
        draw = torch.Generator().manual_seed(K.shuffle_seed(bet, s))
        split = cells(game, visits)
        for at in split.values():
            source[at] = at[torch.randperm(len(at), generator=draw)]
        assert torch.equal(source.sort().values, torch.arange(game.NI))
        data.append(torch.stack([guess, worth, e, visits, e[source], source.double()]))
        groups.append([[*k, len(at)] for k, at in split.items()])
        rms.append({n: math.sqrt((visits * x * x).sum() / visits.sum()) for n, x in (("e", e), ("shuffled", e[source]))} | {n + ", places alike": x.square().mean().sqrt().item() for n, x in (("e", e), ("shuffled", e[source]))})
    data = torch.stack(data)
    assert data.isfinite().all()
    write(K.errors(bet), data, dict(bet=bet, player=str(K.stored(bet)), at=1000, seeds=K.SEEDS, rows=K.ROWS, shape=list(data.shape), units="payoffs of range 2, each seat's from its own view", shuffle_seeds=[K.shuffle_seed(bet, s) for s in K.SEEDS],
                                    groups="[seat, step, kind (0 fold not legal, 1 fold legal, 2 empty), fifth by visits, places]", cells=groups, rms_by_visits=rms, play_of_weights_off=far))
    print(f"errors {bet}: play of the weights against the kept one {far:.1e}; rms of e by visits {rms}")


def write(stem, data, about):
    stem.parent.mkdir(parents=True, exist_ok=True)
    assert data.dtype == torch.float64
    data = data.contiguous()
    with open(f"{stem}.f64", "wb") as f:
        f.write(ctypes.string_at(data.data_ptr(), 8 * data.numel()))
    with open(f"{stem}.tmp", "w") as f:
        json.dump(about, f)
    os.replace(f"{stem}.tmp", f"{stem}.json")


def read_errors(bet):
    j = json.loads(open(f"{K.errors(bet)}.json").read())
    assert tuple(j["rows"]) == K.ROWS and j["shape"] == [2, len(K.ROWS), K.PLACES]
    x = torch.from_file(f"{K.errors(bet)}.f64", size=2 * len(K.ROWS) * K.PLACES, dtype=torch.float64).view(2, len(K.ROWS), K.PLACES).clone()
    return {s: dict(zip(K.ROWS, x[r])) for r, s in enumerate(K.SEEDS)}


# ---------------------------------------------------------------- the runs


def runs(bet, folder, names=()):
    game, errs, players = L.Game(K.game(bet)), read_errors(bet), None
    for name, arm, s in K.runs(bet):
        stem = K.Path(folder) / name
        if names and name not in names or K.Path(f"{stem}.json").exists():
            continue
        which, lam = K.ARMS[arm]
        e = errs[s][which] if which else None
        clock = time.process_time()
        kept = run(game, e=e, lam=lam, keep=set(K.KEPT))
        took = time.process_time() - clock
        sizes = None
        if which:
            players = players or dict(zip(K.SEEDS, stored(game, bet)[0]))
            sizes = dict(stored=size(game, players[s][0], e, lam), final=size(game, kept[K.PASSES], e, lam))
        data = torch.stack([kept[t] for t in K.KEPT])
        assert data.isfinite().all() and (data.sum(2) - 1).abs().max() < 1e-12
        write(stem, data, dict(game=K.file(bet), settings=dict(arm=arm, errors=which, seed=s, lam=lam, alpha=K.ALPHA, every=K.EVERY, share=K.SHARE, passes=K.PASSES, shuffle_seed=K.shuffle_seed(bet, s) if which == "shuffled" else None),
                               infosets=game.NI, actions=game.A, index=[["exact", s, t] for t in K.KEPT], misjudgment=sizes, seconds=took))
        print(f"  {name}: {took:.1f} s", flush=True)


def timed(bet):
    clock = time.process_time()
    game, errs = L.Game(K.game(bet)), read_errors(bet)
    print(f"reading {time.process_time() - clock:.2f} s, {game.L} ends, levels {[len(x) for x in game.levels]}")
    for arm in ("arm0", "arm1", "arm2"):
        which, lam = K.ARMS[arm]
        clock = time.process_time()
        run(game, passes=40, e=errs[1][which] if which else None, lam=lam)
        print(f"{arm}: {(time.process_time() - clock) / 40 * 1000:.2f} ms a pass")


if __name__ == "__main__":
    what, *args = sys.argv[1:]
    dict(errors=errors, time=timed, run=lambda bet, folder, *names: runs(bet, folder, names))[what](*args)
