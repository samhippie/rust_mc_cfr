"""Follow-up F28 of batch 14: tests (C:/Users/Sam/.venvs/t29-torch). Started by b14_run28.py under its lock, one section at a time. Prints no error, level, rise or lead of a player

    python b14_tests28.py neutral     the jobs against the stored Scattered's files; Neutral's game files end by end against scattered + 0.75 x (all - scattered) and against the rule written out a second time; and `check` on a part made from a stored one
    python b14_tests28.py quiet       Quiet with no silent place against the stored Scattered on 1-2, bit for bit up to pass 50; the gradients of real minibatches at the logits and the values, at silent places and elsewhere; what stays in pass 1; STOP
    python b14_tests28.py hush        Hush with no silent place against the stored Scattered, bit for bit up to pass 50; the cap and all three Adam memories, step by step through passes 1 and 2, and that no step is longer than over the full divider alone; the first step from the turn beside Scattered's and Quiet's;
                                      the log of the steps' lengths against the weights themselves, and a run without it bit for bit the run with it; how long Hush's steps are and at how many weights the silenced memory is the larger one (readings of the optimizer alone)
    python b14_tests28.py check       what finished parts hold, beside topic 96's
"""

import hashlib
import inspect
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
        last = 100 if j["arm"] == "Scattered" else m["passes"]
        want = dict(arm=j["arm"], variant=m["variant"], seeds=m["seeds"], passes=last, start=m["start"], keep=sorted({t for _, _, t in m["index"] if t <= last}), forced=False, step=None, silent={"Scattered": None, "Hush": "outside", "Quiet": "outside", "Neutral": None}[j["arm"]], larger_divider=j["arm"] == "Hush", log=True)
        no = [k for k, v in want.items() if j[k] != v] + [k for k, v in dict(arm=(m["arm"], "Scattered"), passes=(m["passes"], 300), seeds=(m["seeds"], [1, 2]), credit=(m["lambda"], 0.95), start=(os.path.basename(m["start"]), os.path.basename(j["rival"]).replace("Scattered", "One"))).items() if v[0] != v[1]]
        no += ["game"] if j["game"] != (m["file"] if j["arm"] != "Neutral" else f"{ROOT}b14/games/" + os.path.basename(m["file"]).replace("scattered", "neutral")) else []
        no += ["name"] if p["stem"].name != os.path.basename(j["rival"]).replace("Scattered", "Scattered-steps" if j["arm"] == "Scattered" else j["arm"]) or p["stem"].parent.name != ("steps-96" if j["arm"] == "Scattered" else "parts-96") or None in j["sha"].values() else []
        names.append(p["stem"].name)
        bad += [f"{p['stem'].name}: {', '.join(no)}"] if no else []
    say("jobs", not bad and names == [f"thin-{b}-f0p3-{a}" for b in ("1_5", "2_6", "3_5", "4_2", "4_3", "5_2") for a in ("Scattered-steps", "Hush", "Quiet", "Neutral")], f"{len(names)} parts in their order, each with its stored Scattered's settings, seeds, passes, kept passes (Scattered itself up to 100) and start; Scattered, Hush and Quiet with its game, Neutral with a new one" + "".join(f"; NOT {x}" for x in bad))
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
            p = K.parts("f28")[1]
            stem, rival = K.text(p["stem"]), p["job"]["rival"]
            p["stem"].parent.mkdir()
            for end in (".f64", ".csv", ".pt", "-seen.i64"):
                shutil.copyfile(rival + end, stem + end)
            log = "t,seed,rms,longest\n" + "".join(f"{t},{x},0.25,1.5\n" for t in range(1, 301) for x in (1, 2))
            with open(stem + "-steps.csv", "w") as f:
                f.write(log)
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
            swap(("net", 2, 0), ("net", 2, 0))
            with open(stem + "-steps.csv", "w") as f:
                f.write(log.replace("200,1,0.25", "200,1,nan"))
            hole = faults(p)
            with open(stem + "-steps.csv", "w") as f:
                f.write(log.rsplit("\n", 2)[0] + "\n")
            short = faults(p)
        finally:
            K.HOME = home
        say("the check", plain == ["description", "pass 50 is the rival's"] and copy == ["pass 50 is the rival's"] and good == [] and wrong == ["the start isn't phase 1's end"] and hole == short == ["-steps.csv"], "a part made from the stored Scattered's files is found by its description and by pass 50; with another pass 50 it holds; with another pass 0 that is named, and so is a log of steps with a hole or without its last row" + ("" if good == [] and hole == short == ["-steps.csv"] else f". Found: {plain} {copy} {good} {wrong} {hole} {short}"))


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


# ---------------------------------------------------------------- Hush


def hush():
    import b14_learn96 as B
    N = B.N
    quiet_, hush_ = Q.job(Q.OLD, "Quiet"), Q.job(Q.OLD, "Hush")
    source = inspect.getsource(B.plain)
    a = source.splitlines()
    for old, new in B.LINES:
        source = source.replace(old, new)
    lines = [k for k, (x, y) in enumerate(zip(a, source.splitlines())) if x != y]
    inner, second = N.loss_of, N.silenced
    larger, ways = [], {}

    def counted(k, q):
        """`silenced`, and at how many weights it is larger than the full one, by run"""
        u = second(k, q)
        larger.append((u > sys._getframe(1).f_locals["v"]).flatten(1).sum(1))
        return u

    def fifty(job):
        larger.clear()
        N.silenced = counted
        try:
            kept = B.learn(job | dict(passes=50, keep=[0, 50]))[2]
        finally:
            N.silenced = second
        return kept, torch.stack(larger).view(50, 32, -1, 2).sum(2).double().mean(1)
    stem = str(Q.stored(Q.OLD, "Scattered"))
    m = meta(stem)
    kept, none = fifty(hush_ | dict(silent=[]))
    ways["Scattered"] = B.lengths()                                         # Hush without silence is bit for bit Scattered, as the next line shows, so its steps are Scattered's
    old, seen, at = policies(stem, m), U.visits(stem, m), torch.load(stem + ".pt")["at"][50]["weights"]
    same = dict(play=all(torch.equal(kept["keep"][t][r], old["net", s, t]) for t in (0, 50) for r, s in enumerate((1, 2))), visits=torch.equal(kept["kept_seen"][50], seen[50]), weights=alike(kept["kept_weights"][50], at))
    say("Hush without silence", all(same.values()) and N.learn is B.hush and N.learn is not B.plain and not B.NOW["silent"].any() and len(a) == len(source.splitlines()) and len(lines) == 4 and none.max() == 0, f"`learn` with {len(lines)} of its {len(a)} lines changed, 50 passes of phase 2 on 1-2: play at passes 0 and 50, visits and weights are "
        + ("bit for bit the stored Scattered's" if all(same.values()) else f"NOT the stored Scattered's {same}"))

    def followed(job, passes):
        """What the trainer has at every step of these passes: weights, the memories (u: the silenced second one), the last cap; and the two gradients there, worked out beside it with the pinned loss"""
        out = []

        def loss_of(game, model, *rest):
            f = sys._getframe(1).f_locals                                   # the trainer's own names
            everything = f["everything"]
            here = dict(weights=[p.detach().clone() for p in everything], m=[x.clone() for x, _ in f["moments"]], v=[x.clone() for _, x in f["moments"]], u=[x.clone() for x in B.NOW["second"]] or [torch.zeros_like(p) for p in everything], cap=f["shrink"].clone() if f["steps"] else None, steps=f["steps"], rate=f["groups"][0]["lr"])
            silent = places[B.NOW["at"]][:, :, None]

            def held():
                logits, values = model()
                return torch.where(silent, logits.detach(), logits), values
            here["full"], here["quiet"] = (torch.autograd.grad(B.usual(game, x, *rest).sum(), everything) for x in (model, held))
            out.append(here)
            return inner(game, model, *rest)
        N.loss_of = loss_of
        try:
            _, _, kept, _, _ = B.learn(job | dict(passes=passes, keep=[0, passes]))
        finally:
            N.loss_of = inner
        return out, kept["kept_weights"][passes]
    raises, tenth = places_of(Q.OLD, json.load(open(hush_["game"])))
    places = mask(sorted(set(raises) - set(tenth)))
    long = lambda grads: sum((g.flatten(1) ** 2).sum(1) for g in grads).sqrt()      # noqa: E731
    cap = lambda grads, most=1.0: (most / (long(grads) + 1e-6)).clamp_max(1.0)      # noqa: E731
    by = lambda x, c: x * c.view(-1, *[1] * (x.dim() - 1))                  # noqa: E731
    step = lambda m, v, n, rate: rate * (m / (1 - 0.9 ** n)) / ((v / (1 - 0.999 ** n)).sqrt() + 1e-8)      # noqa: E731
    most_of = lambda xs: max(float(x.abs().max()) for x in xs)              # noqa: E731

    def holds(way, end, most):
        """What holds in all these steps, and: how often the cap bites, how often it is another than the silenced gradient's own, at how many weights the full divider alone would have gone more than one and more than ten rates further"""
        good, bites, own, further = dict(cap=True, m=True, v=True, u=True, step=True, shorter=True), 0, 0, [0, 0]
        for n, (x, y) in enumerate(zip(way, [*way[1:], None]), 1):
            c, rate = cap(x["full"], most), x["rate"]
            m = [j.clone().mul_(0.9).add_(by(g, c), alpha=0.1) for j, g in zip(x["m"], x["quiet"])]
            v, u = ([j.clone().mul_(0.999).addcmul_(by(g, c), by(g, c), value=0.001) for j, g in zip(x[k], x[of])] for k, of in (("v", "full"), ("u", "quiet")))
            if y:                                                           # the last step has no next one to look at, only the weights after it
                good["cap"] &= torch.equal(y["cap"], c)
                for k, z in (("m", m), ("v", v), ("u", u)):
                    good[k] &= alike(y[k], z)
            corrected = [torch.maximum(b / (1 - 0.999 ** n), e / (1 - 0.999 ** n)) for b, e in zip(v, u)]      # the larger of the two after their correction, as it was asked for; the trainer takes it before
            good["step"] &= x["steps"] == n - 1 and all(torch.equal(k, j - rate * (p / (1 - 0.9 ** n)) / (z.sqrt() + 1e-8)) for k, j, p, z in zip(y["weights"] if y else end, x["weights"], m, corrected))
            for p, b, e in zip(m, v, u):
                ours, alone, silenced = (step(p, z, n, rate).abs() for z in (torch.maximum(b, e), b, e))
                good["shorter"] &= bool((ours <= alone).all()) and torch.equal(ours, torch.minimum(alone, silenced))
                further = [k + int((alone - ours > z * rate).sum()) for k, z in zip(further, (1, 10))]
            bites += int((c < 1).sum())
            own += int((c != cap(x["quiet"], most)).sum())
        return good, bites, own, further
    way, end = followed(hush_, 2)
    logged = B.lengths()
    rows = [torch.cat([p.flatten(1) for p in w], 1).double() for w in [*(x["weights"] for x in way), end]]
    moved = [(y - x).abs() / 0.001 for x, y in zip(rows, rows[1:])]
    off = 0.0
    for t in (1, 2):
        x = torch.stack(moved[32 * t - 32:32 * t])                          # steps x runs x weights
        for r_ in (0, 1):
            off = max(off, abs(logged[t][r_][0] / x[:, r_].square().mean().sqrt().item() - 1), abs(logged[t][r_][1] / x[:, r_].max().item() - 1))
    good, bites, own, further = holds(way, end, 1.0)
    most = float(f"{torch.stack([long(x['full']) for x in way]).median():.3g}")
    tight = holds(*followed(hush_ | dict(variant=f"{hush_['variant']},norm:{most}"), 2), most)
    fine = all(good.values()) and all(tight[0].values())
    say("the three memories", fine and len(way) == 64 and 0 < tight[1] < 128 and tight[2] > 0, f"the 64 steps of passes 1 and 2 on 1-2, both seeds: the cap is that of the full gradient at the same weights; the first memory takes the silenced gradient x cap, the two second ones the squares of the full and of the silenced gradient x the same cap; "
        f"the weights go by m-hat over the root of the larger second memory after its correction, all bit for bit. The cap of 1 bites in {bites} of the 128 (gradients at most {max(float(long(x['full']).max()) for x in way):.3f} long), so once more with a cap of {most:g}: it bites in {tight[1]}, is another than the silenced gradient's own in {tight[2]}, and all of it holds"
        + ("" if fine else f" NOT: {good} {tight[0]}"))
    say("no longer step", good["shorter"] and tight[0]["shorter"] and further[0] > 0, f"at every weight in all of these steps the step is the shorter of the two that the same first memory would make over the full divider alone and over the silenced one alone; the full one alone would have gone more than 1 rate further {further[0]} times, more than 10 rates {further[1]} times")
    (s0, s1), (q0, q1), (h0, h1) = followed(quiet_ | dict(silent=None), 1)[0][:2], followed(quiet_, 1)[0][:2], way[:2]
    planned = [step(m_, torch.maximum(v_, u_), 1, 0.001) for m_, v_, u_ in zip(h1["m"], s1["v"], q1["v"])]
    alone = [step(m_, v_, 1, 0.001) for m_, v_ in zip(h1["m"], s1["v"])]
    first = dict(weights=alike(h0["weights"], s0["weights"]) and alike(h0["weights"], q0["weights"]), gradient=alike(h0["full"], s0["full"]) and alike(h0["quiet"], q0["quiet"]), cap=torch.equal(h1["cap"], s1["cap"]) and torch.equal(cap(s0["full"]), s1["cap"]), v=alike(h1["v"], s1["v"]),
                 m=all(torch.equal(x, torch.zeros_like(x).add_(by(g, s1["cap"]), alpha=0.1)) for x, g in zip(h1["m"], h0["quiet"])), quiets=bool((s1["cap"] == 1).all() and (q1["cap"] == 1).all()) and alike(h1["u"], q1["v"]) and alike(h1["m"], q1["m"]) and not alike(q1["v"], s1["v"]),
                 step=all(torch.equal(w, u - z) for w, u, z in zip(h1["weights"], s0["weights"], planned)), one_rate=most_of(planned) <= 0.001 * (1 + 1e-6))
    say("the first step from the turn", all(first.values()), f"from the same weights and minibatch as Scattered and Quiet: cap and full second memory are Scattered's bit for bit, first memory (silenced gradient x cap x 0.1) and silenced second memory are Quiet's (no cap bites here), and Scattered's weights with these three give Hush's new ones bit for bit. The longest step at any "
        f"of the {2 * rows[0].shape[1]:,} weights of both seeds is {most_of(planned) / 0.001:.7f} rates; over the full divider alone it would be {most_of(alone) / 0.001:.0f}" + ("" if all(first.values()) else f" NOT: {first}"))
    kept, share = fifty(hush_)
    ways["Hush"] = B.lengths()
    bare = B.learn(hush_ | dict(passes=50, keep=[0, 50], log=False))[2]
    same = all(alike(kept[k], bare[k]) for k in ("keep", "kept_seen", "kept_weights"))
    say("the log", same and B.LOG["steps"] == {} and off < 1e-9 and list(ways["Hush"]) == list(range(1, 51)), f"root mean square and longest step of passes 1 and 2 are those worked out from the weights before and after each of the 64 steps, off by at most {off:.0e} of them; 50 passes of Hush without the log are {'bit for bit' if same else 'NOT'} those with it: play, visits, weights")
    share /= rows[0].shape[1]
    say("the steps' length", all(x > 0 for w in ways.values() for p in w.values() for r_ in p for x in r_) and 0 < share.max() < 1, f"in units of the rate, by pass, seed 1/seed 2, over all {rows[0].shape[1]:,} weights and the 32 steps of the pass")
    for k, w in ways.items():
        for i, words in enumerate(("root mean square", "longest single  ")):
            print(f"       {k:9} {words}  " + "   ".join(f"{t}: {w[t][0][i]:.3f}/{w[t][1][i]:.3f}" for t in (1, 2, 10, 50)))
    print("       Hush: at this share of the weights the silenced second memory is the larger one, mean over the pass's steps  " + "   ".join(f"{t}: {share[t - 1][0]:.1%}/{share[t - 1][1]:.1%}" for t in (1, 2, 10, 50)))


# ---------------------------------------------------------------- finished parts


def steps_of(path, j):
    """Is the log of steps whole: every pass and seed in order, finite, the longest no shorter than the mean"""
    try:
        rows = [x.split(",") for x in open(path).read().splitlines()]
        return rows[0] == ["t", "seed", "rms", "longest"] and [(int(a), int(b)) for a, b, *_ in rows[1:]] == [(t, s) for t in range(1, j["passes"] + 1) for s in j["seeds"]] and all(0 < float(a) <= float(b) < float("inf") for _, _, a, b in rows[1:])
    except (OSError, ValueError):
        return False


def faults(p):
    j, stem, out = p["job"], K.text(p["stem"]), []
    if not K.there(p["stem"], "96"):
        return ["missing"]
    if j["arm"] == "Scattered":                                             # it was held against the stored one before its file was written
        return [] if steps_of(stem + ".csv", j) else ["its rows"]
    out += [] if steps_of(stem + "-steps.csv", j) else ["-steps.csv"]
    rival, one = j["rival"], j["start"]
    m, r = meta(stem), meta(rival)
    out += [f"{k} isn't the rival's" for k in ("settings", "variant", "lambda", "passes", "infosets", "actions", "seeds", "start", "index") if m[k] != r[k]]
    g = json.load(open(j["game"]))
    raises, tenth = places_of(p["stem"].name.split("-")[1].replace("_", "-"), g)
    out += ["description"] if any(m[k] != j[k] for k in ("arm", "step", "rival", "differs")) or m["file"] != j["game"] or m["start_off"] != 0 or m["silent"] != (len(raises) - len(tenth) if j["arm"] != "Neutral" else None) else []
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
    twin = K.with_end(p["stem"].with_name(p["stem"].name.replace(j["arm"], "Quiet")), "")
    out += ["pass 50 is Quiet's"] if j["arm"] == "Hush" and K.there(twin, "96") and torch.equal(new["net", 1, 50], policies(twin)["net", 1, 50]) else []
    rows = [[a, *b[2:]] for a, b in enumerate(U.rows_of(stem, 5))]
    return out + (["rows of .csv"] if rows != [[a, *b[2:]] for a, b in enumerate(U.rows_of(rival, 5))] else [])


def check():
    rows = K.parts("f28")
    bad = {p["stem"].name: x for p in rows if (x := faults(p))}
    say("f28", not bad, f"{len(rows) - len(bad)} of {len(rows)} parts are whole, finite, their chances add up to 1, settings and kept passes are Scattered's, 2,000 games a pass; pass 0 is phase 1's pass 300 bit for bit, play and weights, and pass 50 isn't Scattered's; every part has the length of its steps for every pass and seed" + "".join(f"\n     {k}: {', '.join(x)}" for k, x in bad.items()))


if __name__ == "__main__":
    dict(neutral=neutral, quiet=quiet, hush=hush, check=check)[sys.argv[1]]()
    sys.exit(bool(U.FAILED))
