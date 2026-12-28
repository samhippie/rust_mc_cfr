"""Topic 103: tests (C:/Users/Sam/.venvs/t29-torch). Started by t103_run.py under its lock, one section at a time, on F18's game 1-4. Prints no error or level of a player

    python t103_tests.py jobs        every part's settings against the .json of F18's stored S-l0
    python t103_tests.py repeat      the new way at lambda 0 and at 0.95 against F18's stored S-l0 and S-l95 up to pass 100, bit for bit
    python t103_tests.py credit      lambda 0.6: credit and aims of the games of passes 1 and 3 against a plain loop over every game
    python t103_tests.py check       what finished parts hold
"""

import json
import math
import os
import sys

sys.dont_write_bytecode = True
BIN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t103/bin/T/bin/"
sys.path.insert(0, BIN)                                                     # the pinned copies come first, from here on
import t103_core as K
import t103_learn as Q

A, G, C, torch = Q.A, Q.G, Q.C, Q.A.torch
L, T = A.L, A.T
assert all(m.__file__.replace("\\", "/").startswith(BIN) for m in (Q, Q.B, A, C, G, T, A.R, L, A.N))
FAILED, SEEDS = [], (1, 2)


def say(name, ok, text):
    FAILED.append(name) if not ok else None
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


def meta(stem):
    return json.load(open(f"{stem}.json"))


def policies(stem, m):
    x = torch.frombuffer(bytearray(open(f"{stem}.f64", "rb").read()), dtype=torch.float64).view(len(m["index"]), m["infosets"], m["actions"])
    return {tuple(k): p for k, p in zip(m["index"], x)}


def visits(stem, m):
    kept, seeds = [list(dict.fromkeys(k[i] for k in m["index"] if k[0] == "net")) for i in (2, 1)]
    return dict(zip(kept, torch.frombuffer(bytearray(open(f"{stem}-seen.i64", "rb").read()), dtype=torch.int64).view(len(kept), len(seeds), m["infosets"])))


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


def stored(arm):
    return K.F18 / "parts" / f"thin-1_4-{arm}"


def old_job(arm):
    m = meta(stored(arm))
    return K.job("1-3", "S-l60") | {"game": m["file"], "exact": K.text(K.F.exact(K.OLD)), "lambda": m["lambda"], "lambda_value": m["lambda"], "seeds": [1] if arm == "S-l95" else [1, 2]}


def jobs():
    m, bad = meta(stored("S-l0")), []
    for p in K.parts():
        j, b = p["job"], p["stem"].name.split("-")[1]
        got = G.options(j["variant"])[1]
        no = [f"setting {k}" for k in m["settings"] if got.get(k) != m["settings"][k]] + ["more settings"] * ({k: v for k, v in got.items() if k not in m["settings"]} != dict(rounds=2, coin=0.0))
        no += [k for k, (x, y) in dict(lam=(j["lambda"], 0.6), aim=(j["lambda_value"], 0.6), passes=(j["passes"], m["passes"]), seeds=(j["seeds"], [1, 2]), keep=(j["keep"], sorted({t for _, _, t in m["index"]})), save=(j["save"], [300, 1000]), extra=(j["extra"], None), variant=(j["variant"], m["variant"]),
                                               stem=(p["stem"].name, f"thin-{b}-S-l60"), game=(j["game"], f"F:/claude-hdd-scratch/rust_mc_cfr-lab/t103/games/thin_{b}.json")).items() if x != y]
        no += [] if all(os.path.exists(j[k]) for k in ("game", "exact")) and f"bets={b.replace('_', '-')}" in json.load(open(j["game"]))["game"] else ["files"]
        bad += [f"{p['stem'].name}: {', '.join(no)}"] if no else []
    n = len(K.parts())
    say("jobs", not bad and n == 8, f"{n} parts, each with the settings, passes, kept passes and seeds of F18's stored S-l0, two rounds and no coin; lambda 0.6 for credit and aims" + "".join(f"; NOT {x}" for x in bad))


def repeat():
    for arm in ("S-l0", "S-l95"):
        m = meta(stored(arm))
        old, seen_ = policies(stored(arm), m), visits(stored(arm), m)
        j = old_job(arm)
        keep, seen = upto(j, 100)
        same = all(torch.equal(keep[t][r], old["net", s, t]) for t in (0, 100) for r, s in enumerate(j["seeds"])) and torch.equal(seen[100], seen_[100]) and not torch.equal(keep[0], keep[100])
        say("bit for bit", same, f"lambda {j['lambda']:g}, 1-4: play at passes 0 and 100 of 1,000, seed{'s 1 and 2' if len(j['seeds']) == 2 else ' 1'}, and the visits are {'bit for bit' if same else 'NOT'} those of F18's stored {arm}")


def credit():
    found, owns, call, once = {}, [], A.Watch.__call__, T.once

    def watch(self, t, played, **rest):
        found[t] = [(x[0], x[1].clone(), x[2].clone()) for x in played]
        return call(self, t, played, **rest)

    def once_(game, values):
        owns.append((L.LAMBDA, values.clone()))
        return once(game, values)
    A.Watch.__call__, T.once = watch, once_
    try:
        upto(old_job("S-l0") | {"lambda": 0.6, "lambda_value": 0.6}, 3)
    finally:
        A.Watch.__call__, T.once = call, once
    off, other, n, empties, same = [0.0, 0.0], 0.0, 0, 0, True
    for t in (1, 3):
        for r in range(2):
            drawn, adv, aims = found[t][r]
            v, final, place, mine, short = owns[4 * (t - 1) + 2 * r][1].double().tolist(), drawn.final.double().tolist(), [], [], []
            for row, way in enumerate(torch.where(drawn.valid, drawn.infosets, -1).tolist()):
                way = [p for p in way if p >= 0]
                s = [(v[way[k + 1]] if k + 1 < len(way) else final[row]) - v[way[k]] for k in range(len(way))]
                place += way
                mine += [math.fsum(0.6 ** (m - k) * s[m] for m in range(k, len(way))) for k in range(len(way))]
                short += s
            a, own = torch.tensor(mine, dtype=torch.float64), torch.tensor([v[p] for p in place], dtype=torch.float64)
            same = same and place == drawn.place.tolist()
            off, other = [max(off[0], (adv - a).abs().max().item()), max(off[1], (aims - a - own).abs().max().item())], max(other, (adv - torch.tensor(short, dtype=torch.float64)).abs().max().item())
            n, empties = n + len(place), empties + sum(p >= 4_880 for p in place)
    say("the credit", same and max(off) < 1e-5 and other > 0.05 and {x for x, _ in owns} == {0.6} and empties > 1000, f"lambda 0.6, passes 1 and 3 on 1-4, both seeds, {n:,} places passed ({empties:,} of them empty) against a plain loop: credit off by at most {off[0]:.0e}, the value's aims by {off[1]:.0e}; at lambda 0 credit would be off by up to {other:.2f}")


def finite(x):
    if isinstance(x, torch.Tensor):
        return bool(torch.isfinite(x).all())
    return all(finite(y) for y in (x.values() if isinstance(x, dict) else x)) if isinstance(x, (dict, list, tuple)) else True


def faults(p, model):
    j, stem, out = p["job"], K.text(p["stem"]), []
    if not K.there(p["stem"]):
        return ["missing"]
    m = meta(stem)
    out += [k for k in ("arm", "variant", "lambda", "lambda_value", "passes", "step", "differs") if m[k] != j[k]] + (["game"] if m["file"] != j["game"] else [])
    out += ["settings"] if m["settings"] != G.options(j["variant"])[1] or (m["coin"], m["pull"], m.get("extra")) != (0, 0.1, None) else []
    out += ["index"] if m["index"] != model["index"] else []
    legal = torch.zeros(m["infosets"], m["actions"], dtype=torch.bool)
    for i, moves in enumerate(json.load(open(j["game"]))["legal"]):
        legal[i, moves] = True
    plays, w, seen = policies(stem, m), torch.load(f"{stem}.pt"), visits(stem, m)
    x = torch.stack(list(plays.values()))
    out += ["not finite, or not chances that add up to 1"] if not finite(x) or (x < 0).any() or (x[:, ~legal] != 0).any() or (x.sum(2) - 1).abs().max() > 1e-5 else []
    out += [".pt"] if list(w["at"]) != [300, 1000] or not finite(w) or [w["at"][t]["steps"] for t in (300, 1000)] != [9_600, 32_000] or not all(torch.equal(a, b) for a, b in zip(w["at"][1000]["weights"], w["weights"])) else []
    out += ["visits"] if list(seen) != K.KEPT or seen[0].any() or any((seen[b] - seen[a] < 0).any() for a, b in zip(K.KEPT, K.KEPT[1:])) or seen[1000][:, 4_880:].sum() == 0 else []
    return out


def check():
    model, rows = meta(stored("S-l0")), K.parts()
    bad = {p["stem"].name: x for p in rows if (x := faults(p, model))}
    say("check", not bad, f"{len(rows) - len(bad)} of {len(rows)} parts are whole and finite, their chances add up to 1, settings, kept passes, saved weights (300 and 1,000) and steps are the plan's" + "".join(f"\n     {k}: {', '.join(x)}" for k, x in bad.items()))


if __name__ == "__main__":
    dict(jobs=jobs, repeat=repeat, credit=credit, check=check)[sys.argv[1]]()
    sys.exit(bool(FAILED))
