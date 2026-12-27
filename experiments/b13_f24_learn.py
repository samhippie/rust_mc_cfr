"""Follow-up F24 of batch 13: topic 92's `on` once more, taught at the player's own rate            (C:/Users/Sam/.venvs/t29-torch)

    python experiments/b13_f24_learn.py test        thin-1_1-S-s1's stored `on` again at 0.01, bit for bit; the 12 settings against the list below -> tests/tested.json
    python experiments/b13_f24_learn.py run         the 12 values -> values/PLAYER-onown.{f64,json,pt}, then what can be checked without reading a loss or the hole -> after.json

Plan: research_topics_13/follow-ups.md, F24 and amendment 1, point 10, in claude-scratch. Everything is topic 92's, imported from its pinned files (t92/bin), which are checked against their hashes; the only change is the rate at the start: 0.001 for S, 0.003 for
KS, falling to a tenth over the 400 passes as before. Lessons, start, fresh games and formats are t92's (README.txt there); its folder is only read. One process, lock22, logical processor 22, idle priority; core-seconds in b13-f24/cpu.jsonl, 200 at most.
"""

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
BIN = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t92/bin")
sys.path.insert(0, str(BIN))
import t92_core as K                                                        # K.HOME stays t92, where the games, players and fresh games are

M = K.M
M.BUDGET["b13-f24"] = 200
M.use("b13-f24")
HOME = M.HOME
assert HOME == K.DATA / "b13-f24" and K.HOME == K.DATA / "t92" and M.LOCK.name == "lock22" and M.CORE == 22 and M.IDLE == 0x40

#         player          rate   seed of the lessons
HAND = """thin-1_1-S-s1   0.001  920000
          thin-1_1-KS-s1  0.003  920001
          thin-1_2-S-s1   0.001  920002
          thin-1_2-KS-s1  0.003  920003
          thin-2_4-S-s1   0.001  920004
          thin-2_4-KS-s1  0.003  920005
          thin-1_4-S-s1   0.001  920006
          thin-1_4-KS-s1  0.003  920007
          thin-3_3-S-s1   0.001  920008
          thin-3_3-KS-s1  0.003  920009
          thin-2_2-S-s1   0.001  920010
          thin-2_2-KS-s1  0.003  920011"""
ALIKE = dict(build="on", end=0.1, passes=400, games=2000, minibatches=16, rounds=2, value=0.5, kl=0.0, norm=1.0, avg=0.99, avg_from=80, width=64, inputs=57, begin="player", odd=0.0)
RATE = {"S": 0.001, "KS": 0.003}
PLAYERS = [p for p in K.PLAYERS if p["seed"] == 1]


def wanted():
    return {n: ALIKE | dict(player=n, rate=float(r), draws=int(d)) for n, r, d in map(str.split, HAND.splitlines())}


def settings(p):
    return K.settings(p, "on", RATE[p["arm"]])


def read(path):
    return json.loads(Path(path).read_text())


def shas():
    """The pinned files are what sha256.txt says -> their hashes and this script's"""
    now = dict(reversed(x.split("  ")) for x in (BIN / "sha256.txt").read_text().splitlines())
    assert all(M.sha(BIN / n) == h for n, h in now.items())
    return now | {Path(__file__).name: M.sha(__file__)}


OK = []


def say(name, good, text):
    OK.append(bool(good))
    print(f"{'ok  ' if good else 'FAIL'} {name}: {text}", flush=True)


def test(turn):
    want = wanted()
    say("settings", list(want) == [p["name"] for p in PLAYERS] and all(settings(p) == want[p["name"]] for p in PLAYERS), f"{len(want)} values, {len(settings(PLAYERS[0]))} settings each, are the list's")
    stored = {p["name"]: read(K.HOME / "values" / f"{p['name']}-on.json")["settings"] for p in PLAYERS}
    say("the only change", all({k for k in x if x[k] != want[n][k]} == {"rate"} and x["rate"] == 0.01 and set(x) == set(want[n]) for n, x in stored.items()), "against topic 92's stored `on`: the rate, nothing else")
    p = PLAYERS[0]
    s, old, new = R.Player(p), K.HOME / "values" / f"{p['name']}-on", HOME / "tests" / f"{p['name']}-on-again"
    M.WHAT = "test again"
    R.value(s, K.settings(p, "on", 0.01), new, R.counts_of(s))
    a, b, x, y = read(f"{old}.json"), read(f"{new}.json"), *(torch.load(f"{z}.pt") for z in (old, new))
    same = all(torch.equal(u, v) for k in ("weights", "avg") for u, v in zip(x[k], y[k], strict=True))
    say("again", same and Path(f"{old}.f64").read_bytes() == Path(f"{new}.f64").read_bytes() and all(a[k] == b[k] for k in a if k != "seconds"), f"{p['name']}'s stored `on` at 0.01 after {b['updates']} updates: guesses, weights and losses, latest and averaged, bit for bit")
    M.write(HOME / "tests/tested.json", json.dumps(dict(ok=all(OK), sha=shas()), indent=1))


def run(turn):
    t = read(HOME / "tests/tested.json")
    assert t["ok"] and t["sha"] == shas(), "the tests come first"
    for p in PLAYERS:
        stem = HOME / "values" / f"{p['name']}-onown"
        if Path(f"{stem}.json").exists():
            continue
        turn.piece(12)
        M.WHAT = stem.name
        s = R.Player(p)
        R.value(s, settings(p), stem, R.counts_of(s))
        print(f"  {stem.name}: {M.note(M.WHAT):.1f} core-seconds", flush=True)
    turn.piece(3)
    M.WHAT = "after"
    want, good = wanted(), {}
    for p in PLAYERS:
        stem = HOME / "values" / f"{p['name']}-onown"
        h, old, v, w = read(f"{stem}.json"), read(K.HOME / "values" / f"{p['name']}-on.json"), R.unpack_rows(stem), torch.load(f"{stem}.pt")
        own = R.unpack_rows(K.HOME / "own" / p["name"])[0]
        for k, x in dict(settings=h["settings"] == want[p["name"]], updates=h["updates"] == 12_800, same_lessons=h["lessons"] == old["lessons"], shape=v.shape == (2, K.PLACES) and h["rows"] == ["latest", "averaged"],
                         finite=h["finite"] and h["weights_finite"] and bool(v.isfinite().all()) and all(abs(z) < 1e9 for y in h["loss"].values() for z in y.values()), size=v.abs().max().item() < 5,
                         learned=not torch.equal(v[0], own), moves_untouched=torch.equal(w["weights"][2][:, :K.MOVES], torch.load(f"{K.stored(p)}.pt")["weights"][2][0][:, :K.MOVES])).items():
            good.setdefault(k, []).append(bool(x))
    say("after", all(all(x) for x in good.values()) and len(good["finite"]) == 12, ", ".join(f"{k} {sum(x)} of {len(x)}" for k, x in good.items()))
    M.write(HOME / "after.json", json.dumps(dict(ok=all(OK), checks={k: sum(x) for k, x in good.items()}, sha=shas()), indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("test", "run"):
        sys.exit(__doc__)
    M.begin(sys.argv[1])
    TURN = M.Turn(40)                                                       # a turn is set against the limit as a whole when it begins: at 100 the last three values were refused with 103 of 200 used
    TURN.piece(20)                                                          # before PyTorch is loaded
    import torch
    import t92_learn as R
    assert Path(R.__file__).resolve().parent == BIN.resolve()
    dict(test=test, run=run)[sys.argv[1]](TURN)
    TURN.end()
    print(f"{M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all")
    sys.exit(not all(OK))
