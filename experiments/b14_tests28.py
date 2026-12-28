"""Follow-up F28 of batch 14: tests (C:/Users/Sam/.venvs/t29-torch). Started by b14_run28.py under its lock, one section at a time. Prints no error, level, rise or lead of a player

    python b14_tests28.py neutral     the jobs against the stored Scattered's files; Neutral's game files end by end against scattered + 0.75 x (all - scattered) and against the rule written out a second time; and `check` on a part made from a stored one
    python b14_tests28.py quiet       Quiet with no silent place against the stored Scattered on 1-2, bit for bit up to pass 50; the gradients of real minibatches at the logits and the values, at silent places and elsewhere; what stays in pass 1; STOP
    python b14_tests28.py check       what finished parts hold, beside topic 96's
"""

import hashlib
import json
import os
import pathlib
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
ROOT = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"
sys.path.insert(0, f"{ROOT}b14/bin/96/bin")                                 # the pinned copies come first
import b14_core28 as Q
import b14_tests as U                                                       # for its helpers
import torch

K, say, meta, policies, alike, ends_with = Q.K, U.say, U.meta, U.policies, U.alike, U.ends_with
RAISE, PLACES = 2, 4_880


def places_of(bet, g):
    """(with a raise, of the tenth), from the game file and the rule in t96_core.py's description, without topic 96's lists"""
    raises = [i for i, legal in enumerate(g["legal"]) if RAISE in legal]
    return raises, [i for i in raises if int(hashlib.sha256(f"t96 {bet} {i}".encode()).hexdigest(), 16) % 10 == 0]


def mask(some):
    return torch.zeros(PLACES, dtype=torch.bool).index_fill_(0, torch.tensor(some, dtype=torch.long), True)


# ---------------------------------------------------------------- jobs and game files


def neutral():
    bad, names, rows = [], [], K.parts("f28")
    for p in rows:
        j, m = p["job"], meta(p["job"]["rival"])
        want = dict(arm=j["arm"], variant=m["variant"], seeds=m["seeds"], passes=m["passes"], start=m["start"], keep=sorted({t for _, _, t in m["index"]}), forced=False, step=None, silent={"Quiet": "outside", "Neutral": None}[j["arm"]])
        no = [k for k, v in want.items() if j[k] != v] + [k for k, v in dict(arm=(m["arm"], "Scattered"), passes=(m["passes"], 300), seeds=(m["seeds"], [1, 2]), credit=(m["lambda"], 0.95), start=(os.path.basename(m["start"]), os.path.basename(j["rival"]).replace("Scattered", "One"))).items() if v[0] != v[1]]
        no += ["game"] if j["game"] != (m["file"] if j["arm"] == "Quiet" else f"{ROOT}b14/games/" + os.path.basename(m["file"]).replace("scattered", "neutral")) else []
        no += ["name"] if p["stem"].name != os.path.basename(j["rival"]).replace("Scattered", j["arm"]) or None in j["sha"].values() else []
        names.append(p["stem"].name)
        bad += [f"{p['stem'].name}: {', '.join(no)}"] if no else []
    say("jobs", not bad and names == [f"thin-{b}-f0p3-{a}" for b in ("1_5", "2_6", "3_5", "4_2", "4_3", "5_2") for a in ("Quiet", "Neutral")], f"{len(names)} parts in their order, each with its stored Scattered's settings, seeds, passes, kept passes and start; Quiet with its game, Neutral with a new one" + "".join(f"; NOT {x}" for x in bad))
    off, slow, bad, counts, moved = 0.0, 0.0, [], [], 0
    for bet in (Q.OLD, *Q.BETS):
        old, some, every, new, m = (json.load(open(f)) for f in (Q.plain(bet), Q.game(bet, "scattered"), Q.game(bet, "all"), Q.game(bet, "neutral"), Q.marks(bet)))
        raises, tenth = places_of(bet, old)
        counts.append((len(raises), len(tenth)))
        v = [torch.tensor(g["value"], dtype=torch.float64) for g in (old, some, every, new)]
        off = max(off, (v[1] + 0.75 * (v[2] - v[1]) - v[3]).abs().max().item())
        inside, A = set(tenth), old["actions"]
        rule = [x + sum(0.1 * (1 if seat == 0 else -1) for seat in (0, 1) for s in own[seat] if s % A == RAISE and s // A in inside) for x, own in zip(old["value"], old["own"])]      # player 1's payoff: its own raises there earn, player 2's cost it
        slow = max(slow, (torch.tensor(rule, dtype=torch.float64) - v[3]).abs().max().item())
        moved += int((v[3] != v[1]).sum())
        bad += [bet] if [k for k in some if k != "value" and some[k] != new[k]] or set(some) != set(new) or (raises, tenth) != (m["raise"], m["tenth"]) or A != 3 else []
    say("Neutral's games", off < 1e-12 and slow < 1e-12 and not bad and moved > 1000, f"seven files (1-2 and the six bets): every end is scattered + 0.75 x (all - scattered), off by at most {off:.0e}, and the plain game's end with 0.1 for each raise at a place of the tenth and nothing for any other, off by at most {slow:.0e}; "
        f"nothing but the payoffs differs from Scattered's file; places with a raise and those of the tenth, by the rule: {', '.join(f'{a} and {b}' for a, b in sorted(set(counts)))}" + "".join(f"; NOT {x}" for x in bad))


    home = K.HOME
    with tempfile.TemporaryDirectory(dir=home / "tests") as d:              # `check` itself, on a part made from the stored Scattered's files
        K.HOME = pathlib.Path(d)
        try:
            p = K.parts("f28")[0]
            stem, rival = K.text(p["stem"]), p["job"]["rival"]
            p["stem"].parent.mkdir()
            for end in (".f64", ".csv", ".pt", "-seen.i64"):
                shutil.copyfile(rival + end, stem + end)
            m = meta(rival)
            size, start = 8 * m["infosets"] * m["actions"], {tuple(k): i for i, k in enumerate(m["index"])}
            json.dump(m, open(stem + ".json", "w"))
            plain = faults(p)
            json.dump(m | {k: p["job"][k] for k in ("arm", "step", "rival", "differs")} | dict(silent=2440 - len(places_of("1-5", json.load(open(p["job"]["game"])))[1])), open(stem + ".json", "w"))
            copy = faults(p)

            def swap(to, by):
                with open(rival + ".f64", "rb") as f, open(stem + ".f64", "r+b") as g:
                    f.seek(size * start[by]); x = f.read(size)
                    g.seek(size * start[to]); g.write(x)
            swap(("net", 1, 50), ("net", 1, 100)); swap(("net", 2, 50), ("net", 2, 100))
            good = faults(p)
            swap(("net", 2, 0), ("net", 2, 50))
            wrong = faults(p)
        finally:
            K.HOME = home
        say("the check", plain == ["description", "pass 50 is the rival's"] and copy == ["pass 50 is the rival's"] and good == [] and wrong == ["the start isn't phase 1's end"], "a part made from the stored Scattered's files is found by its description and by pass 50; with another pass 50 it holds; with another pass 0 that is named" + ("" if good == [] else f". Found: {plain} {copy} {good} {wrong}"))


# ---------------------------------------------------------------- Quiet


def quiet():
    import b14_learn96 as B
    N, L = B.N, B.T.L
    assert all(m.__file__.replace("\\", "/").startswith(f"{ROOT}b14/bin/96/bin/") for m in (B, B.K, B.T, N, L))
    stem, job = str(Q.stored(Q.OLD, "Scattered")), Q.job(Q.OLD, "Quiet")
    m = meta(stem)
    game, _, kept, _, _ = B.learn(job | dict(silent=[], passes=50, keep=[0, 50]))
    old, seen = policies(stem, m), U.visits(stem, m)
    at = torch.load(stem + ".pt")["at"][50]["weights"]
    same = dict(play=all(torch.equal(kept["keep"][t][r], old["net", s, t]) for t in (0, 50) for r, s in enumerate((1, 2))), visits=torch.equal(kept["kept_seen"][50], seen[50]), weights=alike(kept["kept_weights"][50], at))
    say("no silent place", all(same.values()) and B.NOW["silent"] is not None and not B.NOW["silent"].any() and not torch.equal(kept["keep"][0], kept["keep"][50]), "50 passes of phase 2 on 1-2 through all of the new code: play at passes 0 and 50, visits and weights are " + ("bit for bit the stored Scattered's" if all(same.values()) else f"NOT the stored Scattered's {same}"))

    raises, tenth = places_of(Q.OLD, json.load(open(job["game"])))
    hush = mask(sorted(set(raises) - set(tenth)))
    inner_touched, inner_loss, places, count = N.touched, N.loss_of, [], dict(steps=0, silent=0, pushed=0, pull=0, gain=0, tenth=0, without=0)
    good, spreads = dict(zero=True, elsewhere=True, value=True, number=True), []

    def touched(*rest):
        for x in inner_touched(*rest):
            places.append(x[0])
            yield x

    def loss_of(game, model, old, toward, spread, alpha, batch, turned, brake):
        with torch.no_grad():
            logits, values = (x.clone() for x in model())

        def grads(loss, a, b):
            l, v = logits.clone().requires_grad_(), values.clone().requires_grad_()
            out = loss(game, lambda: (l, v), old, toward, spread, a, b, turned, brake)
            return out.detach(), *torch.autograd.grad(out.sum(), (l, v))
        here, seen_ = places[-1], batch[2] > 0
        s = hush[here]
        spreads.append(spread)
        count["steps"] += 1
        (n1, l1, v1), (n2, l2, v2) = grads(inner_loss, alpha, batch), grads(B.usual, alpha, batch)
        good["zero"] &= bool((l1[s] == 0).all())
        good["elsewhere"] &= torch.equal(l1[~s], l2[~s])
        good["value"] &= torch.equal(v1, v2) and bool((v1[s & seen_] != 0).any())
        good["number"] &= torch.equal(n1, n2)
        up, down, n, ret = batch
        nothing = torch.zeros_like(up)
        for name, a, b in (("pull", alpha, [nothing, nothing, n, ret]), ("gain", 0 * alpha, batch)):      # each of the two alone
            one, two = grads(inner_loss, a, b)[1], grads(B.usual, a, b)[1]
            good["zero"] &= bool((one[s] == 0).all())
            good["elsewhere"] &= torch.equal(one[~s], two[~s])
            count[name] += int((two[s & seen_] != 0).any(1).sum())
        count["silent"] += int((s & seen_).sum())
        count["pushed"] += int((l2[s & seen_] != 0).any(1).sum())
        count["tenth"] += int((l1[mask(tenth)[here] & seen_] != 0).any(1).sum())
        count["without"] += int((l1[~mask(raises)[here] & seen_] != 0).any(1).sum())
        return inner_loss(game, model, old, toward, spread, alpha, batch, turned, brake)
    N.touched, N.loss_of = touched, loss_of
    try:
        _, _, still, _, _ = B.learn(job | dict(passes=2, keep=[0, 1, 2]))
    finally:
        N.touched, N.loss_of = inner_touched, inner_loss
    named = torch.equal(B.NOW["silent"], hush)
    say("the places", named and int(hush.sum()) == len(raises) - len(tenth), f"{int(hush.sum())} silent on 1-2: the {len(raises)} with a raise but the {len(tenth)} of the tenth, by the rule written out again")
    say("the gradients", all(good.values()) and count["steps"] == 64 and min(count.values()) > 0, f"{count['steps']} real minibatches of passes 1 and 2, both seeds: at {count['silent']:,} visited silent places the policy loss's gradient at the logits is exactly 0, for gain and pull together and for either alone (without the silence it isn't at {count['pushed']:,}, by the pull alone at {count['pull']:,}, "
        f"by the gain alone at {count['gain']:,}); at all other places it is bit for bit the old one ({count['tenth']:,} times a place of the tenth, {count['without']:,} times one without a raise); the value's gradient and the loss itself are bit for bit the old ones everywhere, so the divisor is, too" + ("" if all(good.values()) else f" NOT: {good}"))
    first = []
    N.loss_of = lambda game, model, old, toward, spread, *rest: (first.append((spread, toward)), inner_loss(game, model, old, toward, spread, *rest))[1]
    try:
        _, _, loud, _, _ = B.learn(job | dict(silent=None, passes=2, keep=[0, 1, 2]))
    finally:
        N.loss_of = inner_loss
    say("what stays in pass 1", torch.equal(still["kept_seen"][1], loud["kept_seen"][1]) and torch.equal(spreads[0], first[0][0]) and torch.equal(still["keep"][0], loud["keep"][0]) and not torch.equal(still["keep"][1], loud["keep"][1]) and torch.equal(still["keep"][0][0], policies(job["start"])["net", 1, 300]),
        "start (phase 1's play at pass 300), games drawn and spread are those of a run without silence; the play after it isn't")
    home, eased = B.HOME, N.eased
    with tempfile.TemporaryDirectory(dir=K.HOME / "tests") as d:
        passes = []

        def later(o, t):
            passes.append(t)
            (pathlib.Path(d) / "STOP").touch() if t == 3 else None
            return eased(o, t)
        real = home == K.HOME
        B.HOME, N.eased = pathlib.Path(d), later
        try:
            code = ends_with(lambda: B.train(str(pathlib.Path(d) / "x"), json.dumps(job | dict(passes=10, keep=[0, 10]))))
        finally:
            B.HOME, N.eased = home, eased
        files = sorted(x.name for x in pathlib.Path(d).iterdir())
        say("STOP", real and code == 3 and passes == [1, 2, 3] and files == ["STOP"], f"looked for in b14; made at the beginning of pass 3 of a part: ended there with code {code}, files of the part: {[x for x in files if x != 'STOP'] or 'none'}")


# ---------------------------------------------------------------- finished parts


def faults(p):
    j, stem, out = p["job"], K.text(p["stem"]), []
    if not K.there(p["stem"], "96"):
        return ["missing"]
    rival, one = j["rival"], j["start"]
    m, r = meta(stem), meta(rival)
    out += [f"{k} isn't the rival's" for k in ("settings", "variant", "lambda", "passes", "infosets", "actions", "seeds", "start", "index") if m[k] != r[k]]
    g = json.load(open(j["game"]))
    raises, tenth = places_of(p["stem"].name.split("-")[1].replace("_", "-"), g)
    out += ["description"] if any(m[k] != j[k] for k in ("arm", "step", "rival", "differs")) or m["file"] != j["game"] or m["start_off"] != 0 or m["silent"] != (len(raises) - len(tenth) if j["arm"] == "Quiet" else None) else []
    if any(os.path.getsize(stem + e) != os.path.getsize(rival + e) for e in (".f64", "-seen.i64")):
        return [*out, "size"]
    new, old, before = policies(stem, m), policies(rival, r), policies(one)
    legal = torch.zeros(m["infosets"], m["actions"], dtype=torch.bool)
    for i, moves in enumerate(g["legal"]):
        legal[i, moves] = True
    x = torch.stack(list(new.values()))
    if not U.finite(x) or (x < 0).any() or (x[:, ~legal] != 0).any() or (x.sum(2) - 1).abs().max() > 1e-5:
        out.append("not finite, or not chances that add up to 1")
    w, v = torch.load(stem + ".pt")["at"], torch.load(one + ".pt")["at"]
    out += [".pt"] if not U.finite(w) or list(w) != j["keep"] else []
    out += ["the start isn't phase 1's end"] if not all(torch.equal(new["net", s, 0], before["net", s, 300]) for s in j["seeds"]) or not alike(w[0]["weights"], v[300]["weights"]) else []
    seen = U.visits(stem, m)
    first = torch.tensor([b < 0 for b in g["before"]])
    out += ["games a pass"] if not all((seen[t][:, first].sum(1) == 2 * 2000 * t).all() for t in j["keep"]) else []
    out += ["pass 50 is the rival's"] if any(torch.equal(new["net", s, 50], old["net", s, 50]) for s in j["seeds"]) else []
    rows = [[a, *b[2:]] for a, b in enumerate(U.rows_of(stem, 5))]
    return out + (["rows of .csv"] if rows != [[a, *b[2:]] for a, b in enumerate(U.rows_of(rival, 5))] else [])


def check():
    rows = K.parts("f28")
    bad = {p["stem"].name: x for p in rows if (x := faults(p))}
    say("f28", not bad, f"{len(rows) - len(bad)} of {len(rows)} parts are whole, finite, their chances add up to 1, settings and kept passes are Scattered's, 2,000 games a pass; pass 0 is phase 1's pass 300 bit for bit, play and weights, and pass 50 isn't Scattered's" + "".join(f"\n     {k}: {', '.join(x)}" for k, x in bad.items()))


if __name__ == "__main__":
    dict(neutral=neutral, quiet=quiet, check=check)[sys.argv[1]]()
    sys.exit(bool(U.FAILED))
