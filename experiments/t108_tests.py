"""Topic 108: tests (C:/Users/Sam/.venvs/t29-torch). Started by t108_run.py under its lock, one section at a time. Prints no error or level of a player

    python t108_tests.py jobs       every part's job and settings against t103_core.py's job and the .json of t103's stored part
    python t108_tests.py gate       t103's S-l60 on 1-3 trained again with the pinned files, as a run of 1,000 passes ended after pass 100, against the stored part, bit for bit
    python t108_tests.py arm        P-l60 on 1-3 to pass 100: start, games and tosses are the stored S's, pass 100 isn't; the pull at work in the loss, the rate
    python t108_tests.py teeth      `check` on t103's stored part, taken for a new one
    python t108_tests.py check      what finished parts hold, beside t103's
"""

import json
import os
import sys

sys.dont_write_bytecode = True
BIN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t108/bin/T/bin/"
sys.path.insert(0, BIN)                                                     # the pinned copies come first, from here on
import t108_core as K
import t108_learn as Q

A, G, C, torch = Q.A, Q.G, Q.C, Q.A.torch
L, T = A.L, A.T
assert all(m.__file__.replace("\\", "/").startswith(BIN) for m in (Q, Q.Q, Q.B, A, C, G, T, A.R, L, A.N)) and C.HOME == K.HOME
FAILED, SEEDS = [], (1, 2)
# written by hand from the plan: the settings that aren't t103's. `alpha_end` follows `alpha` and does nothing without `fall`
CHANGES, KEPT, AVERAGED = dict(alpha=0.045, alpha_end=0.045), [0, 100, 200, 300, 400, 460, 480, 500, 600, 700, 800, 900, 960, 980, 1000], [200, 300, 400, 460, 480, 500, 600, 700, 800, 900, 960, 980, 1000]
VARIANT = "net=alpha:0.045,share:0.05,games:2000,avg:0.99,avg_from:200,touch:1"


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
    keep, seen = {}, Until(last)
    try:
        A.learn(job | dict(keep=sorted({0, last}), save=[last]), keep, {}, seen, {}, {})
    except Ended:
        return keep, seen
    raise AssertionError("it didn't stop")


def jobs():
    bad, rows = [], K.parts()
    for p in rows:
        j, (_, b, arm) = p["job"], p["stem"].name.split("-", 2)
        old, stem = K.K103.job(b.replace("_", "-"), "S-l60"), f"F:/claude-hdd-scratch/rust_mc_cfr-lab/t103/parts/thin-{b}-S-l60"
        m, got = meta(stem), G.options(j["variant"])[1]
        no = [f"job's {k}" for k in set(j) | set(old) if j.get(k, "-") != old.get(k, "-") and k not in ("arm", "variant", "save", "rival", "differs")]
        no += [f"setting {k}" for k in set(got) | set(m["settings"]) if got.get(k) != (m["settings"] | CHANGES).get(k)]
        no += [k for k, (x, y) in dict(arm=(arm, "P-l60"), name=(j["arm"], "P-l60"), variant=(j["variant"], VARIANT), old=(m["variant"], VARIANT.replace("0.045", "0.1")), lam=(j["lambda"], 0.6), lam_old=(m["lambda"], 0.6), aim=(j["lambda_value"], 0.6), aim_old=(m["lambda_value"], 0.6), passes=(j["passes"], 1000), passes_old=(m["passes"], 1000),
                                               seeds=(j["seeds"], [1, 2]), seeds_old=(sorted({s for _, s, _ in m["index"]}), [1, 2]), keep=(j["keep"], KEPT), keep_old=(sorted({t for _, _, t in m["index"]}), KEPT), save=(j["save"], [300, 500, 1000]), game=(j["game"], m["file"]), rival=(j["rival"], stem)).items() if x != y]
        no += [] if os.path.exists(j["exact"]) and j["exact"].endswith(f"/thin_{b}.pt") else ["exact"]
        bad += [f"{p['stem'].name}: {', '.join(no)}"] if no else []
    say("jobs", not bad and len(rows) == 8 == len({p["job"]["game"] for p in rows}), f"{len(rows)} parts on eight games, each with t103's job but for name, rival and saved passes and for the pull: {CHANGES} are the only settings that differ from the stored part's" + "".join(f"; NOT {x}" for x in bad))


def gate():
    stem = K.rival("1-3")
    m, j = meta(stem), K.K103.job("1-3", "S-l60")
    old, seen_ = policies(stem, m), visits(stem, m)
    keep, seen = upto(j, 100)
    plays = all(torch.equal(keep[t][r], old["net", s, t]) for t in (0, 100) for r, s in enumerate(SEEDS))
    counts = torch.equal(seen[0], seen_[0]) and torch.equal(seen[100], seen_[100]) if 0 in seen else torch.equal(seen[100], seen_[100])
    moved = all(not torch.equal(old["net", s, 0], old["net", s, 100]) for s in SEEDS) and int(seen[100].sum()) > 0
    first = alike(A.LAST["watch"].first, torch.load(f"{stem}.pt")["first"])
    say("gate", plays and counts and moved and first and j["variant"] == m["variant"] and j["game"] == m["file"], f"t103's S-l60 on 1-3 with t108's pinned files, a run of 1,000 passes ended after pass 100: play at passes 0 and 100, seeds 1 and 2, {'bit for bit' if plays else 'NOT'} the stored one, visits {'too' if counts else 'NOT'}, games and tosses of pass 1 {'too' if first else 'NOT'}")


def arm():
    stem = K.rival("1-3")
    m = meta(stem)
    old, loss_of, call = policies(stem, m), G.loss_of, A.Watch.__call__
    rates, pulls, none, count = [], [], [], [0]

    def kl(game, p, q, seen):
        return (seen * (p.exp() * (p - q)).masked_fill(~game.legal, 0).sum(2)).sum(1) / seen.sum(1)

    def loss(game, model, before, toward, spread, alpha, batch, turned, brake):
        x = loss_of(game, model, before, toward, spread, alpha, batch, turned, brake)
        count[0] += 1
        if count[0] % 32 in (17, 0) and (count[0] - 1) // 32 + 1 in (1, 2, 3, 50, 100):      # in the middle and at the end of a pass
            with torch.no_grad():
                logits, values = model()
                without = loss_of(game, lambda: (logits, values), before, toward, spread, torch.zeros_like(alpha), batch, turned, brake)
                now = torch.log_softmax(logits.double().masked_fill(~game.legal, -1e9), 2)
                far = kl(game, now, toward.double(), batch[2].double())
                pulls.extend(((x.detach().double() - without.double()) * spread.double() / far).tolist())
            none.append(turned is None and brake is None)
        return x

    def watch(self, t, played, **rest):
        rates.append(rest["rate"])
        return call(self, t, played, **rest)
    G.loss_of, A.Watch.__call__ = loss, watch
    try:
        keep, _ = upto(K.job("1-3"), 100)
    finally:
        G.loss_of, A.Watch.__call__ = loss_of, call
    same = all(torch.equal(keep[0][r], old["net", s, 0]) for r, s in enumerate(SEEDS)) and alike(A.LAST["watch"].first, torch.load(f"{stem}.pt")["first"])
    say("its start", same, f"P-l60 on 1-3: play at pass 0, games and tosses of pass 1 are {'bit for bit' if same else 'NOT'} the stored S's, seeds 1 and 2")
    say("it differs", all(not torch.equal(keep[100][r], old["net", s, 100]) for r, s in enumerate(SEEDS)), "play at pass 100 isn't the stored S's, in either seed")
    say("its pull", len(pulls) == 20 and max(abs(x - 0.045) for x in pulls) < 5e-4 and all(none), f"what the pull adds to the loss, times the spread, over KL(play || what it is pulled to): {min(pulls):.5f} to {max(pulls):.5f} in {len(pulls)} readings of passes 1, 2, 3, 50 and 100, 0.045 asked for; no brake and no turned pull")
    want = [0.001 * (1 - 0.9 * (t - 1) / 999) for t in range(1, 101)]
    say("its rate", len(rates) in (99, 100) and max(abs(a - b) for a, b in zip(rates, want)) < 1e-15 and L.CLIP == 0.2, f"{rates[0]:g} in pass 1, falling to a tenth by pass 1,000, in all {len(rates)} passes looked at; clip {L.CLIP:g}")


def finite(x):
    if isinstance(x, torch.Tensor):
        return bool(torch.isfinite(x).all())
    return all(finite(y) for y in (x.values() if isinstance(x, dict) else x)) if isinstance(x, (dict, list, tuple)) else True


def played(inputs, legal, w, r):
    """The play of run r's weights, worked out here"""
    x = inputs
    for k in range(3):
        x = x @ w[k][r].double() + w[k + 3][r].double().view(1, -1)
        x = torch.nn.functional.gelu(x) if k < 2 else x
    return torch.softmax(x[:, :-1].masked_fill(~legal, -torch.inf), 1)


def numbers(path):
    """A .csv: its header, its rows without the two names, all as numbers"""
    rows = [x.split(",") for x in open(path).read().splitlines()]
    return rows[0], torch.tensor([[float(v or 0) for v in x[2:]] for x in rows[1:]], dtype=torch.float64)


def faults(p):
    j, stem, out = p["job"], K.text(p["stem"]), []
    if not K.there(p["stem"]):
        return ["missing"]
    m, r = meta(stem), meta(j["rival"])
    out += [k for k in ("arm", "variant", "lambda", "lambda_value", "passes", "step", "rival", "differs") if m[k] != j[k]] + (["pull"] if m["pull"] != 0.045 else [])
    out += [f"{k} isn't the stored S's" for k in ("game", "file", "lambda", "lambda_value", "passes", "infosets", "actions", "index", "coin") if m[k] != r[k]] + ["other fields"] * (set(m) != set(r))
    out += ["settings"] if m["settings"] != r["settings"] | CHANGES else []
    g = json.load(open(j["game"]))
    legal = torch.zeros(m["infosets"], m["actions"], dtype=torch.bool)
    for i, moves in enumerate(g["legal"]):
        legal[i, moves] = True
    plays, old, w, v, seen = policies(stem, m), policies(j["rival"], r), torch.load(f"{stem}.pt"), torch.load(f"{j['rival']}.pt"), visits(stem, m)
    x = torch.stack(list(plays.values()))
    out += ["kept passes"] if set(plays) != {("net", s, t) for s in SEEDS for t in KEPT} | {("avg", s, t) for s in SEEDS for t in AVERAGED} else []
    out += ["not finite, or not chances that add up to 1"] if not finite(x) or (x < 0).any() or (x[:, ~legal] != 0).any() or (x.sum(2) - 1).abs().max() > 1e-5 else []
    out += [".pt"] if list(w["at"]) != [300, 500, 1000] or not finite(w) or [w["at"][t]["steps"] for t in (300, 500, 1000)] != [9_600, 16_000, 32_000] or not alike(w["at"][1000]["weights"], w["weights"]) else []
    inputs = torch.tensor(g["inputs"], dtype=torch.float64)
    out += [f"{who} play of pass {t} isn't its weights'" for t in w["at"] for who, k in (("net", "weights"), ("avg", "avg")) if max((played(inputs, legal, w["at"][t][k], i) - plays[who, s, t]).abs().max() for i, s in enumerate(SEEDS)) > 2e-5]
    out += ["start or games of pass 1 aren't the stored S's"] if not all(torch.equal(plays["net", s, 0], old["net", s, 0]) for s in SEEDS) or not alike(w["first"], v["first"]) else []
    out += ["dice aren't the stored S's"] if any(m["states"][t] != r["states"][t] for t in ("300", "1000")) else []
    out += ["pass 100 is the stored S's"] if any(torch.equal(plays["net", s, 100], old["net", s, 100]) for s in SEEDS) else []
    out += ["visits"] if list(seen) != KEPT or seen[0].any() or any((seen[b] - seen[a] < 0).any() for a, b in zip(KEPT, KEPT[1:])) else []
    (h, a), (h_, b) = numbers(f"{stem}.csv"), numbers(f"{j['rival']}.csv")
    out += [".csv"] if h != h_ or a.shape != b.shape or not finite(a) or not torch.equal(a[:, :3], b[:, :3]) else []
    return out


def teeth():
    """`check` on t103's stored S as if it were the new part: it has to name what is wrong with it, and nothing else"""
    stem = K.rival("1-3")
    got = faults(dict(stem=stem, job=K.job("1-3")))
    want = ["arm", "variant", "rival", "differs", "pull", "settings", ".pt", "pass 100 is the stored S's"]
    say("check can fail", got == want, f"on t103's stored S-l60 of 1-3, taken for the new part, it complains of: {', '.join(got)}" + ("" if got == want else f"; NOT what was expected: {', '.join(want)}"))


def check():
    rows = K.parts()
    bad = {p["stem"].name: x for p in rows if (x := faults(p))}
    say("check", not bad, f"{len(rows) - len(bad)} of {len(rows)} parts are whole and finite, their chances add up to 1, settings are t103's but for the pull; latest and averaged play of passes 300, 500 and 1,000 is that of the weights kept there; start, games of pass 1 and dice are the stored S's, pass 100 isn't" + "".join(f"\n     {k}: {', '.join(x)}" for k, x in bad.items()))


if __name__ == "__main__":
    dict(jobs=jobs, gate=gate, arm=arm, teeth=teeth, check=check)[sys.argv[1]]()
    sys.exit(bool(FAILED))
