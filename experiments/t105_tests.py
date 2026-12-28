"""Topic 105: tests, on topic 103's 1-3 and F18's 1-4 alone. Started by t105_run.py under its lock, one section at a time. Prints no error or level of a player

With PyTorch (C:/Users/Sam/.venvs/t29-torch), from the pinned files:
    python t105_tests.py jobs      every part's settings against the plan written out here and t103's stored S-l60
    python t105_tests.py repeat    without `spar`: t103's stored S-l60 on 1-3 up to pass 100, bit for bit
    python t105_tests.py given     O given L's moves is L25, bit for bit
    python t105_tests.py foes      writes what the trainer makes of three players: the foes' moves, plans per k and plans, and how often each end came in a million drawn games of each kind -> tests/foes-*.f64
    python t105_tests.py batch     writes the games, shuffles and minibatches of passes 1 and 12 of L25, L5 and B -> tests/batch-*.f64; when and from what the foe is made
    python t105_tests.py gone      other numbers in the foe's rows change nothing; STOP
    python t105_tests.py short     the look of `check` at the short parts of t105_run.py
    python t105_tests.py check     what finished parts hold
With numpy, inside t105_run.py, from what `foes` and `batch` wrote; the games are read by b12_lib.py and everything is counted by other ways than the trainer's:
    exact     the perfect foe wins the player's error; the look-ahead's moves and gain are those of a3_learned.py; at most one jump a game; the drawn games fit the exact chances
    counts    every number a minibatch holds, from a plain loop over its games
"""

import json
import math
import os
import pathlib
import sys
import tempfile

sys.dont_write_bytecode = True
ROOT = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"
BIN = ROOT + "t105/bin/T/bin/"
WITH_TORCH = __name__ == "__main__"
if WITH_TORCH:
    sys.path.insert(0, BIN)                                                 # the pinned copies come first, from here on
import t105_core as K

LINES, FAILED = [], []
OUT = K.HOME / "tests"
STORED = ROOT + "t103/parts/thin-1_3-S-l60"
G13, G14 = ROOT + "t103/games/thin_1_3.json", ROOT + "b12-f18/games/thin_1_4.json"
#          game, stored player, which weights, seed. The third plays check or call everywhere and values nothing: nearly all its worths tie, and many places never come
PLAYERS = {"1-3": (G13, STORED, "net", 1), "1-4": (G14, ROOT + "b12-f18/parts/thin-1_4-S-l0", "avg", 2), "caller": (G13, None, None, None)}
FOES, MILLION, PASSES = ("best", "look", "odd"), 1_000_000, (1, 12)
KINDS = {"L25": [1500, 250, 250], "L5": [1900, 50, 50], "B": [1500, 250, 250]}


def say(name, ok, text):
    FAILED.append(name) if not ok else None
    LINES.append(f"{'ok  ' if ok else 'FAIL'} {name}: {text}")
    if WITH_TORCH:
        print(LINES[-1], flush=True)


def meta(stem):
    return json.load(open(f"{stem}.json"))


# ---------------------------------------------------------------- with the pinned trainer


def write(name, x):
    """Tensors as doubles in one file, their shapes beside it"""
    A.V.write(OUT / f"{name}.f64", torch.cat([y.double().reshape(-1) for y in x.values()]))
    (OUT / f"{name}.json").write_text(json.dumps({k: list(y.shape) for k, y in x.items()}))


def policies(stem, m):
    x = torch.frombuffer(bytearray(open(f"{stem}.f64", "rb").read()), dtype=torch.float64).view(len(m["index"]), m["infosets"], m["actions"])
    return {tuple(k): p for k, p in zip(m["index"], x)}


def visits(stem, m):
    kept, seeds = [list(dict.fromkeys(k[i] for k in m["index"] if k[0] == "net")) for i in (2, 1)]
    return dict(zip(kept, torch.frombuffer(bytearray(open(f"{stem}-seen.i64", "rb").read()), dtype=torch.int64).view(len(kept), len(seeds), m["infosets"])))


def network(w, x):
    """What a network with these weights says of run by run: two layers of GELU, then the moves' logits and the value"""
    for k in range(3):
        x = torch.matmul(x, w[k]) + w[k + 3]
        x = torch.nn.functional.gelu(x) if k < 2 else x
    return x[..., :-1], x[..., -1]


class Ended(Exception):
    pass


class Until(dict):
    """The visits' dict, filled after the policies: ends the training there"""

    def __init__(self, last):
        super().__init__()
        self.last = last

    def __setitem__(self, t, x):
        super().__setitem__(t, x)
        if t == self.last:
            raise Ended


def upto(job, last, keep_at=()):
    """The schedule of 1,000 passes, ended after pass `last` -> policies, visits, saved weights"""
    keep, seen, saved = {}, Until(last), {}
    try:
        A.learn(job | dict(keep=sorted({0, last, *keep_at}), save=[last]), keep, {}, seen, {}, saved)
    except Ended:
        return keep, seen, saved
    raise AssertionError("it didn't stop")


def on_14(arm):
    return K.job("1-5", arm) | dict(game=G14)


def jobs():
    m, bad, named = meta(STORED), [], {}
    plan = {"U": (0.0, "", 10), "B": (0.25, "best", 10), "L25": (0.25, "look", 10), "L5": (0.05, "look", 10), "O": (0.25, "odd", 10)}
    bets = ["1-5", "4-5", "5-2", "5-3", "3-6", "4-3", "6-2", "4-2", "2-6", "4-4"]
    names = [f"thin-{b.replace('-', '_')}-{a}" for b in bets for a in plan]
    for p in K.parts():
        j, n = p["job"], p["stem"].name
        _, b, a = n.split("-")
        want = m["settings"] | dict(alpha=0.045, alpha_end=0.045) | dict(zip(("spar", "spar_by", "spar_every"), plan[a]))
        got = G.options(j["variant"])[1]
        no = [f"setting {k}" for k in {*want, *got} if want.get(k, "none") != got.get(k, "none")]
        no += [k for k, (x, y) in dict(lam=(j["lambda"], 0.6), aim=(j["lambda_value"], 0.6), passes=(j["passes"], 1000), seeds=(j["seeds"], [1, 2]), keep=(j["keep"], sorted({t for _, _, t in m["index"]})), save=(j["save"], [300, 800, 900, 1000]), extra=(j["extra"], None), step=(j["step"], None),
                                               game=(j["game"], f"{ROOT}t105/games/thin_{b}.json"), rival=(j["rival"], None if a == "U" else f"{ROOT}t105/parts/thin-{b}-U")).items() if x != y]
        if b not in named:
            named[b] = json.load(open(j["game"]))["game"]
        no += [] if named[b] == f"leduc:ranks=20:suits=1:rounds=2:cap=1:independent=1:ante=1:bets={b.replace('_', '-')}" else ["file"]
        bad += [f"{n}: {', '.join(no)}"] if no else []
    refused = 0
    for x in ("spar:0.25", "spar:0.25,spar_by:worst", "spar_by:look", "spar:0.25,spar_by:look,coin:0.6", "spar:0.25,spar_by:look,touch:0", "spar:0.25,spar_by:look,odd:0.25"):
        try:
            G.options(K.USUAL + "," + x)
        except ValueError:
            refused += 1
    say("the jobs", not bad and [p["stem"].name for p in K.parts()] == names and refused == 6, f"{len(names)} parts, bet by bet in the lot's order; settings, passes, kept passes and seeds of t103's stored S-l60 but for pull 0.045 and the plan's three keys; weights after 300, 800, 900, 1,000; {refused} of 6 senseless settings are refused" + "".join(f"; NOT {x}" for x in bad))


def repeat():
    m = meta(STORED)
    old, seen_ = policies(STORED, m), visits(STORED, m)
    keep, seen, _ = upto(K.job("1-5", "U") | dict(game=m["file"], variant=m["variant"]), 100)
    same = all(torch.equal(keep[t][r], old["net", s, t]) for t in (0, 100) for r, s in enumerate((1, 2))) and torch.equal(seen[100], seen_[100]) and not torch.equal(keep[0], keep[100])
    say("1, bit for bit", same, f"without `spar`, 1-3, both seeds: play at passes 0 and 100 of 1,000 and the visits are {'bit for bit' if same else 'NOT'} those of t103's stored S-l60")


def given():
    look, odd = upto(on_14("L25"), 12), upto(on_14("O"), 12)
    kept = G.JUMPS["odd"]
    G.JUMPS["odd"] = G.JUMPS["look"]
    try:
        both = upto(on_14("O"), 12)
    finally:
        G.JUMPS["odd"] = kept
    alike = lambda x, y: torch.equal(x[0][12], y[0][12]) and torch.equal(x[1][12], y[1][12]) and all(torch.equal(a, b) for k in ("weights", "m", "v") for a, b in zip(x[2][12][k], y[2][12][k]))      # noqa: E731
    say("5, O given L's moves is L", alike(look, both) and not alike(look, odd), "1-4, both seeds, 12 passes, so with two foes made: play, visits, weights and both memories are L25's bit for bit; with its own even mix O is another player")


def players():
    for name, (path, stem, who, seed) in PLAYERS.items():
        game = A.L.Game(path)
        if stem:
            w = torch.load(stem + ".pt")[dict(net="weights", avg="avg")[who]]
            r = [s for _, s, _ in meta(stem)["index"][:2]].index(seed)
            q, v = policies(stem, meta(stem))[who, seed, 1000], network([x[r] for x in w], game.inputs)[1]
        else:
            q, v = torch.zeros(game.NI, game.A, dtype=torch.float64), torch.zeros(game.NI)
            q[:, 1] = 1
        yield name, game, q, v


def foes():
    drawn = 0
    for n, (name, game, q, v) in enumerate(players()):
        moves = {"look": G.rated_best(game, q, v), "odd": G.even_mix(game, q, v)}
        out = dict(policy=q, values=v, plan=game.plan(q), best=G.perfect(game, q), look=moves["look"], odd=moves["odd"], everywhere=game.plan(moves["look"]))
        for by in FOES:
            out[f"foe {by}"] = G.foe_plan(game, by, q, v)
            if by != "best":
                out["number"], plans = G.jumping(game, q, moves[by])
                out[f"plans {by}"] = torch.stack(plans)
            if name != "caller":
                draw = torch.Generator().manual_seed(105 + n)
                x = G.sparred(game, game.plan(q), out[f"foe {by}"], [MILLION] * 3, draw).split(MILLION)
                out[f"drawn {by}"] = torch.stack([torch.bincount(y, minlength=game.L) for y in x])
                drawn += 3
        write(f"foes-{name}", out)
    say("the foes", drawn == 18, f"made by the trainer's own functions for t103's 1-3 (latest weights, seed 1), F18's 1-4 (averaged, seed 2) and a player that always checks or calls; {drawn} million games drawn; written for the numpy half")


def batch():
    fine = []
    for arm in KINDS:
        out, now, foe, spread = {}, [0], [], {}
        real = dict(eased=G.eased, drawn=G.Drawn, touched=G.touched, foe=G.foe_plan, loss=G.loss_of)
        once = A.T.once

        def eased(o, t):
            now[0] = t
            return real["eased"](o, t)

        def make(game, leaves, kinds):
            out.setdefault(f"{now[0]} leaves", []).append(leaves.clone())
            fine.append(kinds == KINDS[arm])
            return real["drawn"](game, leaves, kinds)

        def values(game, v):
            out.setdefault(f"{now[0]} values", []).append(v.clone())
            return once(game, v)

        def touched(game, played, orders, part, kind):
            made = list(real["touched"](game, played, orders, part, kind))
            t = now[0]
            if t in PASSES:
                out.setdefault(f"{t} orders", []).append(torch.stack(orders))
                out.setdefault(f"{t} sizes", []).append(torch.tensor([x[0].shape[1] for x in made]))
                for k, what in enumerate(("at", "up", "down", "visits", "returns")):      # minibatch after minibatch along the places
                    out.setdefault(f"{t} {what}", []).append(torch.cat([x[k].view(2, x[0].shape[1], -1) for x in made], 1))
            return iter(made)

        def foe_plan(game, by, policy, v):
            foe.append((now[0], by, policy.clone(), v.clone()))
            return real["foe"](game, by, policy, v)

        def loss(game, model, old, toward, spread_, *rest):
            spread.setdefault(now[0], spread_.clone())
            return real["loss"](game, model, old, toward, spread_, *rest)
        G.eased, G.Drawn, G.touched, G.foe_plan, G.loss_of, A.T.once = eased, make, touched, foe_plan, loss, values
        try:
            keep, seen, _ = upto(on_14(arm), 12, (1, 10, 11))
        finally:
            G.eased, G.Drawn, G.touched, G.foe_plan, G.loss_of, A.T.once = *real.values(), once
        fine.append([(t, by) for t, by, _, _ in foe] == [(t, dict(B="best").get(arm, "look")) for t in (1, 1, 11, 11)])
        fine.append(all(torch.equal(p, keep[t - 1][k % 2]) and torch.equal(v, out[f"{t} values"][2 * (k % 2)]) for k, (t, _, p, v) in enumerate(foe)))
        data = {}
        for t in PASSES:
            data |= {f"{t} leaves": torch.stack(out[f"{t} leaves"]), f"{t} values": torch.stack(out[f"{t} values"][::2]), f"{t} orders": torch.stack(out[f"{t} orders"]), f"{t} sizes": torch.stack(out[f"{t} sizes"]), f"{t} spread": spread[t]}
            data |= {f"{t} {what} {number}": x for what in ("at", "up", "down", "visits", "returns") for number, x in enumerate(out[f"{t} {what}"])}
        write(f"batch-{arm}", data | {"1 seen": seen[1], "11 seen": seen[11], "12 seen": seen[12]})
    say("when the foe is made", all(fine), "L25, L5 and B on 1-4, 12 passes: before passes 1 and 11 and at no other time, for each run from the play and the values its games of that pass begin with, bit for bit; 1,500 + 250 + 250 games, with 5% 1,900 + 50 + 50")


def gone():
    rest, swapped, clean, noise = {}, [0], G.Drawn, torch.Generator().manual_seed(7)

    def dirty(spare):
        """`Drawn` from a game in which every row that no learner plays in these games holds other numbers; spare: also one row that a learner does play"""
        def make(game, leaves, kinds):
            usual, first, second = leaves.split(kinds)
            used = torch.zeros(2 * game.L, dtype=torch.bool)
            for rows in (usual, usual + game.L, first + game.L, second):    # both seats of an ordinary game; player 2 where the foe is player 1; player 1 where it is player 2
                used[rows] = True
            swapped[0] = max(swapped[0], (~used[torch.cat([first, second + game.L])]).sum().item())
            if spare:
                used[first[0] + game.L] = False
            other = torch.randint(0, C.REAL, game.infosets.shape, generator=noise)
            on = used[:, None]
            return clean(types.SimpleNamespace(L=game.L, A=game.A, NI=game.NI, infosets=torch.where(on, game.infosets, other), slots=torch.where(on, game.slots, other * game.A), valid=game.valid | ~on,
                                               final=torch.where(used, game.final, 1e3 * torch.randn(len(used), generator=noise))), leaves, kinds)
        return make
    first = upto(on_14("L25"), 3)
    for spare in (False, True):
        G.Drawn = dirty(spare)
        try:
            x = upto(on_14("L25"), 3)
        finally:
            G.Drawn = clean
        rest[spare] = torch.equal(x[0][3], first[0][3]) and torch.equal(x[1][3], first[1][3])
    game, losses = A.L.Game(G14), {}
    old, new = A.L.Network(game, [1]), A.L.Network(game, [2])
    plan = lambda net: torch.log_softmax(torch.where(game.legal, net()[0], A.L.MASKED), 2)      # noqa: E731
    with torch.no_grad():
        now, values, full = plan(old), old()[1][0], new.x
        for seat, kinds in enumerate(([0, 500, 0], [0, 0, 500])):           # passes of special games alone: all of the foe's rows can be filled
            own = game.plan(now[0].double().exp())
            leaves = G.sparred(game, own, G.foe_plan(game, "look", now[0].double().exp(), values), kinds, torch.Generator().manual_seed(3))
            for how in ("clean", "dirty", "learner's"):
                drawn = (clean if how == "clean" else dirty(how != "dirty" and seat == 0))(game, leaves, kinds)
                if how == "learner's" and seat == 1:
                    continue
                drawn.coins = torch.zeros(500, 2)
                adv, ret = A.T.once(drawn, values)                          # at the lambda the trainings above have left, 0.6
                spread, out = ((adv - adv.mean()) ** 2).mean().sqrt() + 1e-8, []
                for at, *four in G.touched(game, [(drawn, adv, ret, spread, None)], [torch.arange(500)], torch.arange(500) * 16 // 500, torch.float32):
                    new.x = full[at]
                    out.append(G.loss_of(types.SimpleNamespace(legal=game.legal[at]), new, now[:, at[0]], now[:, at[0]], spread[None], torch.tensor([0.045]), four, None, None))
                losses[seat, how] = torch.cat(out)
    same = all(torch.equal(losses[s, "clean"], losses[s, "dirty"]) for s in (0, 1))
    say("7, the foe's rows are gone", A.L.LAMBDA == 0.6 and rest == {False: True, True: False} and same and not torch.equal(losses[0, "clean"], losses[0, "learner's"]) and swapped[0] == 500,
        "1-4: with random places, moves and payoffs of about 1,000 in every row that no learner plays, three passes of L25 end with the same play and visits, and the 16 losses of 500 games with the foe as player 1, and as player 2, stay the same bit for bit (there all 500 of its rows are filled); with one row of a learner filled, both change")
    home, passes, code, eased = C.HOME, [], None, G.eased

    def later(o, t):
        passes.append(t)
        return eased(o, t)
    with tempfile.TemporaryDirectory(dir=OUT) as d:
        (pathlib.Path(d) / "STOP").touch()
        C.HOME, G.eased = pathlib.Path(d), later
        try:
            B.train(K.text(pathlib.Path(d) / "x"), json.dumps(on_14("L5") | dict(passes=5, keep=[0, 5], save=[5])))
        except SystemExit as e:
            code = e.code
        finally:
            C.HOME, G.eased = home, eased
        left = [x.name for x in pathlib.Path(d).iterdir()]
    say("STOP, and no error", home.resolve() == K.HOME.resolve() and (code, passes, left) == (3, [1], ["STOP"]) and math.isnan(Q.NOW["game"].nash_conv(None)), f"looked for in t105 once a pass: ended in pass 1 with code {code} and no file; the trainer's look at a player's error gives nan")


def finite(x):
    if isinstance(x, torch.Tensor):
        return bool(torch.isfinite(x).all())
    return all(finite(y) for y in (x.values() if isinstance(x, dict) else x)) if isinstance(x, (dict, list, tuple)) else True


GAMES = {}


def faults(p):
    """-> what is wrong with a part, its play at the first two kept passes"""
    j, stem, out, (_, _, arm) = p["job"], K.text(p["stem"]), [], p["stem"].name.split("-")
    if missing := [e for e in (".f64", ".json", ".csv", ".pt", "-seen.i64") if not os.path.exists(stem + e)]:
        return [f"missing {', '.join(missing)}"], None
    if j["game"] not in GAMES:
        GAMES.clear()
        GAMES[j["game"]] = json.load(open(j["game"]))
    m, g, keep, save = meta(stem), GAMES[j["game"]], j["keep"], j["save"]
    out += [k for k in ("arm", "variant", "lambda", "lambda_value", "passes", "step", "rival", "differs") if m[k] != j[k]] + (["game"] if m["file"] != j["game"] else [])
    out += ["settings"] if m["settings"] != G.options(j["variant"])[1] or (m["coin"], m["pull"], m.get("extra")) != (0, 0.045, None) else []
    if m["index"] != [[w, s, t] for w in ("net", "avg") for t in keep if w == "net" or t >= 200 for s in (1, 2)] or os.path.getsize(stem + ".f64") != 8 * len(m["index"]) * m["infosets"] * m["actions"]:
        return [*out, "kept passes or size"], None
    legal = torch.zeros(m["infosets"], m["actions"], dtype=torch.bool)
    for i, moves in enumerate(g["legal"]):
        legal[i, moves] = True
    plays, w, seen = policies(stem, m), torch.load(f"{stem}.pt"), visits(stem, m)
    x = torch.stack(list(plays.values()))
    out += ["not finite, or not chances that add up to 1"] if not finite(x) or (x < 0).any() or (x[:, ~legal] != 0).any() or (x.sum(2) - 1).abs().max() > 1e-5 else []
    out += [".pt"] if list(w["at"]) != save or not finite(w) or [w["at"][t]["steps"] for t in save] != [32 * t for t in save] or not all(torch.equal(a, b) for a, b in zip(w["at"][save[-1]]["weights"], w["weights"])) else []
    inputs = torch.tensor(g["inputs"], dtype=torch.float32)
    for who, k in (("net", "weights"), ("avg", "avg")):
        for t in [t for t in save if t in keep and (who == "net" or t >= 200)]:
            y = torch.where(legal, network(w["at"][t][k], inputs)[0], -1e9).softmax(2).double()
            out += [f"{k} after {t}"] if max((y[r] - plays[who, s, t]).abs().max().item() for r, s in enumerate((1, 2))) > 1e-5 else []
    first = torch.tensor([b < 0 for b in g["before"]])
    a_pass = {"U": 2000, "L5": 1950}.get(arm, 1750)
    out += ["visits"] if list(seen) != keep or not all((n[:, first & (torch.tensor(g["player"]) == s)].sum(1) == a_pass * t).all() for t, n in seen.items() for s in (0, 1)) else []
    with open(stem + ".csv") as f:
        head = f.readline().strip().split(",")
        rows = [dict(zip(head, r.strip().split(","))) for r in f]
    out += [".csv"] if not rows or any(r[k] not in ("nan", "") for r in rows for k in ("level", "average", "exact_at_mixed", "exact_at_others")) else []
    return out, [plays["net", s, t] for t in keep[:2] for s in (1, 2)]


def look(name, rows):
    bad, starts = {}, {}
    for p in rows:
        out, x = faults(p)
        bad |= {p["stem"].name: out} if out else {}
        if x:
            starts.setdefault(p["stem"].name.split("-")[1], []).append((p["stem"].name, x))
    for of in starts.values():
        for n, x in of[1:]:
            bad |= {n: [*bad.get(n, []), "another start than the bet's first part"]} if not all(torch.equal(x[k], of[0][1][k]) for k in (0, 1)) else {}
        alike = [(a, b) for i, (a, x) in enumerate(of) for b, y in of[:i] if any(torch.equal(x[k], y[k]) for k in (2, 3))]
        bad |= {a: [*bad.get(a, []), f"plays as {b} at the second kept pass"] for a, b in alike}
    say(name, not bad, f"{len(rows) - len(bad)} of {len(rows)} parts are whole and finite: the settings, kept passes and game asked for, chances that add up to 1, saved weights ({', '.join(map(str, rows[0]['job']['save']))}) that give the kept play, 2,000 games a pass of which either seat learns from 2,000 (U), 1,950 (L5) or 1,750, no error written; "
        f"a bet's arms begin alike and no two of them play alike at pass {rows[0]['job']['keep'][1]}" + "".join(f"\n     {k}: {', '.join(x)}" for k, x in bad.items()))


def check():
    look("check", K.parts())


def short():
    """The same look at the short parts t105_run.py has just made"""
    look("short parts", [dict(stem=OUT / f"thin-1_4-{a}", job=short_job(a)) for a in K.SPAR])


def short_job(arm):
    return K.job("1-5", arm) | dict(game=G14, passes=40, keep=[0, 40], save=[20, 40])


# ---------------------------------------------------------------- with numpy, inside t105_run.py


def read(name):
    import numpy as np
    shapes, x, out, at = json.loads((OUT / f"{name}.json").read_text()), np.fromfile(OUT / f"{name}.f64"), {}, 0
    for k, s in shapes.items():
        n = math.prod(s)
        out[k], at = x[at:at + n].reshape(s), at + n
    assert at == len(x)
    return out


def thrown_away(name):
    """These files were only for the way from one half of the tests to the other"""
    for e in (".f64", ".json"):
        (OUT / f"{name}{e}").unlink()


def theirs():
    """`learned` of a3_learned.py and the network it reads values with, taken out of the files as they are; `T` of a1_attackers.py"""
    import ast
    import numpy as np
    top = pathlib.Path("C:/Users/Sam/repos/claude-scratch")
    source = (top / "research_topics_16/candidates/a-scripts/a3_learned.py").read_text(encoding="utf-8")
    ours = {"np": np}
    exec(compile(ast.Module([x for x in ast.parse(source).body if isinstance(x, ast.FunctionDef) and x.name == "learned"], []), "a3_learned.py", "exec"), ours)
    k = (top / "research_topics_13/critic-scripts/k.py").read_text(encoding="utf-8")
    net = {}
    exec(k[k.index("import sys"):], net)
    sys.path.append(str(top / "research_topics_16/candidates/a-scripts"))
    import a1_attackers
    return ours["learned"], net["net"], a1_attackers.T


def misfit(count, chance):
    """Pearson's sum over the ends as a number of standard deviations from its mean; ends expected less than ten times are put together, in order, until ten are expected"""
    import numpy as np
    want = chance / chance.sum() * count.sum()
    big = want >= 10
    group = np.floor(np.cumsum(want[~big]) / 10).astype(int)
    x, e = (np.concatenate([y[big], np.bincount(group, y[~big])]) for y in (count, want))
    x, e = x[e > 0], e[e > 0]
    free = len(x) - 1
    return float((((x - e) ** 2 / e).sum() - free) / (2 * free) ** .5), free


def exact():
    import numpy as np
    import b12_lib
    learned, net, T = theirs()
    won, wins, ties, moves, leaps, gain, guess, jumps, plan_off, empties, kept, fits, wrong, never = 0.0, 0.0, 0, True, True, 0.0, 0.0, 0, 0.0, 0, {}, [], [], True
    for name, (path, stem, who, seed) in PLAYERS.items():
        d, g = read(f"foes-{name}"), b12_lib.Game(path)
        q, root, seats = d["policy"], g.n * g.A, (0, 1)
        assert not q[~g.ok].any() and abs(np.ptp(json.load(open(path))["value"]) - 2) < 1e-15
        come = [x.prod(1) for x in g.chances(q)]
        there = [w < root for w in g.way]
        last = [np.where(on.any(1), w[np.arange(g.N), np.maximum(on.sum(1) - 1, 0)], root) for w, on in zip(g.way, there)]

        # 3: the perfect foe
        best, share = d["best"], [x.prod(1) for x in g.chances(d["best"])]
        moves = moves and bool((best.sum(1) == 1).all() and (best.max(1) == 1).all() and not best[~g.ok].any())
        value = [(g.luck * come[0] * come[1] * g.pay * (1 - 2 * p)).sum() for p in seats]
        won_ = [(g.luck * share[p] * come[1 - p] * g.pay * (1 - 2 * p)).sum() for p in seats]
        whole, _, part, _ = g.loss(q)
        won = max(won, *(abs(won_[p] - value[p] - 2 * part[g.seat == p].sum()) for p in seats))
        wins = max(wins, abs(sum(won_) / 2 - whole))
        plan_off = max(plan_off, *(abs(d["foe best"][last[p]] - share[p]).max() for p in seats))
        t = np.zeros(root + 1)                                              # its moves once more, going back from the ends place by place
        for p in seats:
            t += np.bincount(last[p], g.luck * come[1 - p] * g.pay * (1 - 2 * p), root + 1)
        for i in sorted(range(g.n), key=lambda i: -g.step[i]):
            m = np.where(g.ok[i], t[i * g.A:(i + 1) * g.A], -np.inf)
            top = int(m.argmax())                                           # the lowest of equals
            t[g.before[i] if g.before[i] >= 0 else root] += m[top]
            here = int(best[i].argmax())
            ties += name == "caller" and int((m == m[top]).sum() > 1)
            moves = moves and (here == top or name != "caller" and m[top] - m[here] < 1e-15)

        # 4: the look-ahead, by a3_learned.py
        theirs_, caught = T(path), []
        beat = theirs_.beat
        theirs_.beat = lambda y, o: caught.append(y) or beat(y, o)
        said = learned(theirs_, np.where(g.ok, q, 0.0), d["values"], np.where(g.ok, q, 0.0), (0.0,))[0.0]
        leaps = leaps and np.array_equal(caught[0], d["look"])
        x, y = d["everywhere"], d["plan"]
        gain = max(gain, abs((g.luck * g.pay * (x[last[0]] * y[last[1]] - y[last[0]] * x[last[1]])).sum() / 2 - said))
        if stem:
            r = [s for _, s, _ in meta(stem)["index"][:2]].index(seed)
            guess = max(guess, abs(net(stem, np.array(json.load(open(path))["inputs"], float), r, dict(net="weights", avg="avg")[who])[1] - d["values"]).max())
            kept[name] = int((d["look"][g.free] == q[g.free]).all(1).sum())

        # 6: one jump a game
        flat = lambda x: np.append(x.ravel(), 1.0)                          # noqa: E731
        foe, most = {"best": share}, (4, 2)
        for by in ("look", "odd"):
            foe[by] = []
            for p in seats:
                w, on = g.way[p], there[p]
                real = on & np.append(g.free, False)[w // g.A]
                count = real.cumsum(1)
                assert count.max() == most[p]
                plans = [np.where(real & (count == k), flat(d[by])[w], flat(q)[w]).prod(1) for k in range(1, most[p] + 1)]
                foe[by].append(np.mean(plans, 0))
                plan_off = max(plan_off, abs(foe[by][p] - d[f"foe {by}"][last[p]]).max(), *(abs(x - d[f"plans {by}"][k][last[p]]).max() for k, x in enumerate(plans)))
                never = never and bool((d["number"][w[on] // g.A] == np.where(real, count, 0)[on]).all())
            for k in range(4):
                x = d[f"plans {by}"][k]
                before = np.where(g.before < 0, root, g.before)
                chance = np.divide(x[:-1].reshape(g.n, g.A), x[before][:, None], out=q.copy(), where=x[before][:, None] > 1e-200)
                other = np.append((abs(chance - q) > 1e-9).any(1), False)   # from the plan alone: where this foe leaves the player's play
                empties += int(other[:-1][~g.free].sum())
                jumps = max(jumps, *(int(other[w // g.A].sum(1).max()) for w in g.way))

        # 2: a million games of each kind
        if name != "caller":
            for by in FOES:
                chance = [g.luck * a * b for a, b in ((come[0], come[1]), (foe[by][0], come[1]), (come[0], foe[by][1]))]
                never = never and not any(n[c == 0].any() or n.sum() != MILLION for n, c in zip(d[f"drawn {by}"], chance))
                fits += [misfit(n, c) for n, c in zip(d[f"drawn {by}"], chance)]
                wrong += [misfit(d[f"drawn {by}"][k], chance[0])[0] for k in (1, 2)]
            wrong += [misfit(d["drawn look"][k], g.luck * (foe["odd"][0] * come[1] if k == 1 else come[0] * foe["odd"][1]))[0] for k in (1, 2)]
    say("2, the drawn games", max(abs(z) for z, _ in fits) < 4 and never and min(wrong) > 20, f"1-3 and 1-4, three foes, a million games ordinary, with the foe as player 1 and as player 2: Pearson's sum over the ends ({min(n for _, n in fits):,} to {max(n for _, n in fits):,} groups with ten or more expected) lies {min(z for z, _ in fits):+.1f} to {max(z for z, _ in fits):+.1f} "
        f"standard deviations from its mean, asked was under 4; no end came that can't come. The chances are counted from b12_lib.py's ways, the foe's as the mean over k. Held against a wrong foe's chances the same draws are off by {min(wrong):.0f} or more")
    say("3, the perfect foe", won < 1e-12 and wins < 1e-12 and moves and ties > 1000, f"what it wins as player 1 and as player 2 beyond the player's own result there is b12_lib.py's error of that seat to {won:.0e}, the mean of its two wins the whole error to {wins:.0e}; one lawful move at every place, the same as by a plain walk back from the ends; for the caller {ties:,} places have equals, and the lowest is taken")
    say("4, the look-ahead", leaps and gain < 1e-12 and guess < 1e-5, f"its moves are those of `learned` in a3_learned.py at bar 0 at every place of both stored players and the caller, bit for bit; jumping everywhere it gains what that script says to {gain:.0e}; the values it was given are those a3's network reads from the weights to {guess:.0e}; places where it keeps the mix: " + ", ".join(f"{n} {k} of 4,880" for n, k in kept.items()))
    say("6, one jump", jumps == 1 and empties == 0 and plan_off < 1e-15 and never, f"look and odd, k from 1 to 4 (player 1) and 1 to 2 (player 2): on every way to an end each k's plan leaves the player's play at {jumps} place at most and at no empty one; each plan is the product of the moves along the way with the k-th real one swapped, and what is drawn from their mean, to {plan_off:.0e}")
    for name in PLAYERS:
        thrown_away(f"foes-{name}")


def counts():
    import numpy as np
    import b12_lib
    g = b12_lib.Game(G14)
    root, games, off, equal, even, total = g.n * g.A, 0, 0.0, True, True, {}
    for arm, kinds in KINDS.items():
        d = read(f"batch-{arm}")
        first, seen = [sum(kinds[:k]) for k in range(4)], {}
        for t in PASSES:
            for r in (0, 1):
                rows, visited = [], np.zeros(g.n)                           # (game, place, move, credit, aim) of every decision a learner made
                for i, e in enumerate(d[f"{t} leaves"][r].astype(int)):
                    kind = sum(i >= x for x in first[1:3])
                    for seat in ((0, 1), (1,), (0,))[kind]:                 # with the foe as player 1 only player 2 learns, and the other way round
                        way = [s for s in g.way[seat][e] if s < root]
                        v = [d[f"{t} values"][r][s // g.A] for s in way] + [g.pay[e] * (1 - 2 * seat)]
                        credit = 0.0
                        for k in reversed(range(len(way))):
                            credit = v[k + 1] - v[k] + 0.6 * credit
                            rows.append((i, way[k] // g.A, way[k] % g.A, credit, credit + v[k]))
                            visited[way[k] // g.A] += 1
                games += 2000
                seen[t, r] = visited
                total[arm] = [int(visited[(g.before < 0) & (g.seat == s)].sum()) for s in (0, 1)]
                game, place, move, credit, aim = (np.array(x) for x in zip(*rows))
                off = max(off, abs(credit.std() - d[f"{t} spread"][r]) / credit.std())
                for number in (0, 1):
                    order, of = d[f"{t} orders"][number][r].astype(int), np.full(2000, -1)
                    for k, c in enumerate(kinds):
                        some = order[first[k]:first[k + 1]]
                        equal = equal and sorted(some) == list(range(first[k], first[k + 1]))      # every kind is shuffled by itself
                        of[some] = [j * 16 // c for j in range(c)]
                        n = np.bincount(of[some], minlength=16)
                        even = even and n.max() - n.min() <= 1 and n.sum() == c
                    sizes = d[f"{t} sizes"][number].astype(int)
                    ends = np.cumsum(sizes)
                    for b in range(16):
                        there = slice(ends[b] - sizes[b], ends[b])
                        at = d[f"{t} at {number}"][r][there, 0].astype(int)
                        here = of[game] == b
                        for what, by, x in (("visits", place, np.ones(len(place))), ("returns", place, aim), ("up", place * g.A + move, np.where(credit >= 0, credit, 0)), ("down", place * g.A + move, np.where(credit < 0, credit, 0))):
                            wide = 1 if what in ("visits", "returns") else g.A
                            mine, theirs_ = np.bincount(by[here], x[here], g.n * wide), np.zeros((g.n, wide))
                            np.add.at(theirs_, at, d[f"{t} {what} {number}"][r][there])
                            gap = abs(mine - theirs_.ravel()).max()
                            equal, off = equal and (what != "visits" or gap == 0), max(off, gap)
        for r in (0, 1):
            equal = equal and np.array_equal(seen[1, r], d["1 seen"][r]) and np.array_equal(seen[12, r], d["12 seen"][r] - d["11 seen"][r])
        thrown_away(f"batch-{arm}")
    say("2, the minibatches", equal and even and off < 1e-4 and total == {"L25": [1750, 1750], "L5": [1950, 1950], "B": [1750, 1750]}, f"passes 1 and 12 of L25, L5 and B on 1-4, both runs and rounds, {games:,} games gone through one by one in plain Python: visits by place and minibatch are the same numbers, credit above and below 0, aims and the advantages' spread agree to {off:.0e}, "
        f"and so none of the foe's decisions is in there; either seat learns from {total['L25'][0]:,} games a pass, with 5% from {total['L5'][0]:,}; kept visits are these; every kind is shuffled by itself, and two minibatches differ by one game of a kind at most")


SECTIONS = dict(jobs=jobs, repeat=repeat, given=given, foes=foes, batch=batch, gone=gone, short=short, check=check, exact=exact, counts=counts)

if WITH_TORCH:
    import types
    import t105_learn as Q
    A, B, G, C, torch = Q.A, Q.B, Q.G, Q.C, Q.torch
    assert all(m.__file__.replace("\\", "/").startswith(BIN) for m in (Q, Q.Q, B, A, G, C, A.T, A.R, A.L, A.N))
    SECTIONS[sys.argv[1]]()
    sys.exit(bool(FAILED))
