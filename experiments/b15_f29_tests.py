"""Follow-up F29 of batch 15: tests (C:/Users/Sam/.venvs/t29-torch). Started by b15_f29_run.py under its lock, one section at a time. Prints no error or level of a player

    python b15_f29_tests.py jobs        every part's settings against the .json of t103's stored part and of F18's KS-l0
    python b15_f29_tests.py repeat      K60 at lambda 0 on F18's 1-4 against the stored KS-l0, and R60 with the base's rate on 1-3 against t103's stored S-l60, both up to pass 100, bit for bit
    python b15_f29_tests.py arms        three passes of both arms on 1-3: start, games and dice are the base's; rate, clip and brake as they are at work in the loss, against a loss written out here
    python b15_f29_tests.py check       what finished parts hold, beside t103's
"""

import json
import os
import sys

sys.dont_write_bytecode = True
BIN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/b15-f29/bin/T/bin/"
sys.path.insert(0, BIN)                                                     # the pinned copies come first, from here on
import b15_f29_core as K
import b15_f29_learn as Q

A, G, C, torch = Q.A, Q.G, Q.C, Q.A.torch
L, T = A.L, A.T
assert all(m.__file__.replace("\\", "/").startswith(BIN) for m in (Q, Q.Q, Q.B, A, C, G, T, A.R, L, A.N)) and C.HOME == K.HOME
FAILED, SEEDS = [], (1, 2)
# written by hand from the plan: what the settings have that t103's haven't
CHANGES = {"R60": dict(rate=0.003), "K60": dict(rate=0.003, clip=0.0, brake=4.0)}


def say(name, ok, text):
    FAILED.append(name) if not ok else None
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


def meta(stem):
    return json.load(open(f"{stem}.json"))


def policies(stem, m):
    x = torch.frombuffer(bytearray(open(f"{stem}.f64", "rb").read()), dtype=torch.float64).view(len(m["index"]), m["infosets"], m["actions"])
    return {tuple(k): p for k, p in zip(m["index"], x)}


def visits(stem, m):
    kept = [t for w, s, t in m["index"] if w == "net" and s == 1]
    return dict(zip(kept, torch.frombuffer(bytearray(open(f"{stem}-seen.i64", "rb").read()), dtype=torch.int64).view(len(kept), 2, m["infosets"])))


def alike(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return set(a) == set(b) and all(alike(a[k], b[k]) for k in a)
    return len(a) == len(b) and all(alike(x, y) for x, y in zip(a, b)) if isinstance(a, (list, tuple)) else a == b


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


def upto(job, last):
    keep, seen, saved = {}, Until(last), {}
    try:
        A.learn(job | dict(keep=sorted({0, last}), save=[last]), keep, {}, seen, {}, saved)
    except Ended:
        return keep, seen, saved
    raise AssertionError("it didn't stop")


def jobs():
    f18, bad = meta(K.K103.F18 / "parts/thin-1_4-KS-l0"), []
    for p in K.parts():
        j, (_, b, arm) = p["job"], p["stem"].name.split("-")
        m, got, no = meta(j["rival"]), G.options(j["variant"])[1], []
        want = m["settings"] | CHANGES[arm]
        no += [f"setting {k}" for k in set(want) | set(got) if want.get(k) != got.get(k)]
        no += [f"KS's {k}" for k, v in f18["settings"].items() if arm == "K60" and got[k] != v]
        no += [k for k, (x, y) in dict(arm=(j["arm"], arm), lam=(j["lambda"], m["lambda"], ), aim=(j["lambda_value"], m["lambda_value"]), lam06=(j["lambda"], 0.6), passes=(j["passes"], m["passes"]), thousand=(j["passes"], 1000), seeds=(j["seeds"], [1, 2]), keep=(j["keep"], sorted({t for _, _, t in m["index"]})), save=(j["save"], [300, 500, 1000]),
                                               extra=(j["extra"], m.get("extra")), game=(j["game"], m["file"]), rival=(j["rival"], f"F:/claude-hdd-scratch/rust_mc_cfr-lab/t103/parts/thin-{b}-S-l60")).items() if x != y]
        no += [] if j["exact"].endswith(f"/thin_{b}.pt") and os.path.exists(j["exact"]) else ["exact"]
        bad += [f"{p['stem'].name}: {', '.join(no)}"] if no else []
    n = len(K.parts())
    say("jobs", not bad and n == 16, f"{n} parts, each with the game, lambda, seeds, passes, kept passes and settings of t103's stored part but for {CHANGES}; K60's settings are F18's KS-l0's" + "".join(f"; NOT {x}" for x in bad))


def repeat():
    f18, t103 = K.K103.F18 / "parts/thin-1_4-KS-l0", K.rival("1-3")
    m = meta(f18)
    one = K.job("1-3", "K60") | {"game": m["file"], "exact": K.text(K.F.exact("1-4")), "lambda": m["lambda"], "lambda_value": m["lambda"]}
    two = K.job("1-3", "R60")
    two["variant"] = two["variant"].replace(",rate:0.003", "")
    for stem, j, name in ((f18, one, "K60 at lambda 0 on 1-4 against F18's stored KS-l0"), (t103, two, "R60 without its rate on 1-3 against t103's stored S-l60")):
        m = meta(stem)
        old, seen_ = policies(stem, m), visits(stem, m)
        keep, seen, _ = upto(j, 100)
        same = all(torch.equal(keep[t][r], old["net", s, t]) for t in (0, 100) for r, s in enumerate(SEEDS)) and torch.equal(seen[100], seen_[100]) and not torch.equal(keep[0], keep[100])
        say("bit for bit", same and j["variant"] == m["variant"] and j["lambda"] == m["lambda"], f"{name}, lambda {j['lambda']:g}: play at passes 0 and 100 of 1,000, seeds 1 and 2, and the visits are {'bit for bit' if same else 'NOT'} the stored ones")


def by_hand(game, logits, values, old, toward, spread, alpha, batch, clip, brake):
    """Each run's loss, written out -> loss, KL from the pass's start, share of the weight on moves whose chance has left the clip's band"""
    up, down, seen, returns = (x.double() for x in batch)
    logits, values, old, toward = (x.detach().double() for x in (logits, values, old, toward))
    n = seen.sum(1)
    logp = torch.log_softmax(logits.masked_fill(~game.legal, -1e9), 2)
    ratio = (logp - old).exp().flatten(1)
    good, bad = (ratio, ratio) if clip is None else (ratio.clamp(max=1 + clip), ratio.clamp(min=1 - clip))
    kl = lambda to: (seen * (logp.exp() * (logp - to)).masked_fill(~game.legal, 0).sum(2)).sum(1) / n      # noqa: E731
    far, weight = kl(old), up - down
    loss = (alpha * kl(toward) - (good * up + bad * down).sum(1) / n + brake * far) / spread + 0.5 * (seen * values ** 2 - 2 * returns * values).sum(1) / n
    return loss, far, (weight * ((ratio - 1).abs() > 0.2)).sum(1) / weight.sum(1)


def arms():
    base = K.rival("1-3")
    m, first = meta(base), torch.load(f"{base}.pt")["first"]
    old_, loss_of, call, moved = policies(base, m), G.loss_of, A.Watch.__call__, {}
    for arm, (clip, brake) in {"R60": (0.2, 0.0), "K60": (None, 4.0)}.items():
        rates, off, wrong, brakes, out, count, most = [], [], [], [], [], [0], 0.0
        dice, own = torch.Generator().manual_seed(29), []

        def loss(game, model, old, toward, spread, alpha, batch, turned, brake_):
            nonlocal most
            x = loss_of(game, model, old, toward, spread, alpha, batch, turned, brake_)
            count[0] += 1
            if count[0] % 32 in (17, 0):                                    # in the middle and at the end of a pass, when play has moved
                with torch.no_grad():
                    logits, values = model()
                hand, far, left = by_hand(game, logits, values, old, toward, spread, alpha, batch, clip, brake)
                none = by_hand(game, logits, values, old, toward, spread, alpha, batch, clip, 0.0)[0]
                off.append((x.detach() - hand).abs().max().item()); own.extend(left.tolist())
                brakes.extend(((x.detach() - none) * spread / far).tolist())
                most = max(most, far.max().item())
                away = torch.log_softmax(torch.where(game.legal, old + 0.5 * torch.randn(old.shape, generator=dice), L.MASKED), 2)      # with the brake no move leaves the band by itself: the same loss from a start far enough away for a clip to bite
                with torch.no_grad():
                    y = loss_of(game, lambda: (logits, values), away, toward, spread, alpha, batch, turned, brake_)
                hand, _, left = by_hand(game, logits, values, away, toward, spread, alpha, batch, clip, brake)
                other = by_hand(game, logits, values, away, toward, spread, alpha, batch, 0.2 if clip is None else None, brake)[0]
                off.append((y - hand).abs().max().item()); wrong.append((y - other).abs().min().item()); out.extend(left.tolist())
            return x

        def watch(self, t, played, **rest):
            rates.append(rest["rate"])
            return call(self, t, played, **rest)
        G.loss_of, A.Watch.__call__ = loss, watch
        try:
            keep, _, _ = upto(K.job("1-3", arm), 3)
        finally:
            G.loss_of, A.Watch.__call__ = loss_of, call
        same = all(torch.equal(keep[0][r], old_["net", s, 0]) for r, s in enumerate(SEEDS)) and alike(A.LAST["watch"].first, first)
        want = [0.003 * (1 - 0.9 * (t - 1) / 999) for t in (1, 2, 3)]
        say(f"{arm}, its start and rate", same and max(abs(a - b) for a, b in zip(rates, want)) < 1e-15 and len(rates) == 3, f"1-3, seeds 1 and 2: play at pass 0, games and tosses of pass 1 are bit for bit the stored base's; rate {rates[0]:g} in pass 1, falling to a tenth by pass 1,000 ({rates[2]:.8f} in pass 3)")
        ok = max(off) < 1e-5 and min(wrong) > 100 * max(off) and min(out) > 0.1 and len(wrong) == 6 and L.CLIP == (0.2 if clip else 1e9)
        say(f"{arm}, its clip", ok, f"six steps of passes 1 to 3, each from the play at the pass's start and from one drawn far away from it: the loss is the one written out here {'with a clip of 0.2' if clip else 'without a clip'} to {max(off):.0e}; from far away, where {100 * min(out):.0f} to {100 * max(out):.0f}% of the credit lies at moves "
            f"outside the band of 0.8 to 1.2, it is at least {min(wrong):.0e} from the one {'without' if clip else 'with'}. In the run itself up to {100 * max(own):.1f}% lies outside")
        moved[arm] = most
        near = max(abs(b - brake) for b in brakes)
        say(f"{arm}, its brake", near < 0.02, f"what the loss holds beside gain, pull and value, times the spread, over KL(play || play at the pass's start): {min(brakes):.4f} to {max(brakes):.4f} in {len(brakes)} readings, {brake:g} asked for; that KL is at most {most:.4f}")
    say("the brake holds", moved["K60"] < 0.7 * moved["R60"], f"play moves from the pass's start by a KL of at most {moved['K60']:.4f} with it and {moved['R60']:.4f} in R60")


def finite(x):
    if isinstance(x, torch.Tensor):
        return bool(torch.isfinite(x).all())
    return all(finite(y) for y in (x.values() if isinstance(x, dict) else x)) if isinstance(x, (dict, list, tuple)) else True


def faults(p):
    j, stem, out = p["job"], K.text(p["stem"]), []
    if not K.there(p["stem"]):
        return ["missing"]
    m, r = meta(stem), meta(j["rival"])
    out += [k for k in ("arm", "variant", "lambda", "lambda_value", "passes", "step", "rival", "differs") if m[k] != j[k]]
    out += [f"{k} isn't the base's" for k in ("game", "file", "lambda", "lambda_value", "passes", "infosets", "actions", "index", "coin", "pull") if m[k] != r[k]] + ["other fields"] * (set(m) != set(r))
    out += ["settings"] if m["settings"] != r["settings"] | CHANGES[j["arm"]] else []
    legal = torch.zeros(m["infosets"], m["actions"], dtype=torch.bool)
    for i, moves in enumerate(json.load(open(j["game"]))["legal"]):
        legal[i, moves] = True
    plays, old, w, v, seen = policies(stem, m), policies(j["rival"], r), torch.load(f"{stem}.pt"), torch.load(f"{j['rival']}.pt"), visits(stem, m)
    x = torch.stack(list(plays.values()))
    out += ["not finite, or not chances that add up to 1"] if not finite(x) or (x < 0).any() or (x[:, ~legal] != 0).any() or (x.sum(2) - 1).abs().max() > 1e-5 else []
    out += [".pt"] if list(w["at"]) != [300, 500, 1000] or not finite(w) or [w["at"][t]["steps"] for t in (300, 500, 1000)] != [9_600, 16_000, 32_000] or not alike(w["at"][1000]["weights"], w["weights"]) else []
    out += ["start or games of pass 1 aren't the base's"] if not all(torch.equal(plays["net", s, 0], old["net", s, 0]) for s in SEEDS) or not alike(w["first"], v["first"]) else []
    out += ["dice aren't the base's"] if any(m["states"][t] != r["states"][t] for t in ("300", "1000")) else []
    out += ["pass 100 is the base's"] if any(torch.equal(plays["net", s, 100], old["net", s, 100]) for s in SEEDS) else []
    out += ["visits"] if list(seen) != K.K103.KEPT or seen[0].any() or any((seen[b] - seen[a] < 0).any() for a, b in zip(K.K103.KEPT, K.K103.KEPT[1:])) else []
    return out


def check():
    rows = K.parts()
    bad = {p["stem"].name: x for p in rows if (x := faults(p))}
    say("check", not bad, f"{len(rows) - len(bad)} of {len(rows)} parts are whole and finite, their chances add up to 1, settings are t103's but for the plan's changes, weights are there after 300, 500 and 1,000; start, games of pass 1 and dice are the base's, pass 100 isn't" + "".join(f"\n     {k}: {', '.join(x)}" for k, x in bad.items()))


if __name__ == "__main__":
    dict(jobs=jobs, repeat=repeat, arms=arms, check=check)[sys.argv[1]]()
    sys.exit(bool(FAILED))
