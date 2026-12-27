"""Follow-up F17 of batch 12: tests (C:/Users/Sam/.venvs/t29-torch). Started by b12_f17_runs.py, one section at a time. Prints no error of a player

    python b12_f17_tests.py settings     what the trainer understands of the trunk's and the branches' settings, against lists written here by hand; and that their texts are topic 84's stored ones
    python b12_f17_tests.py again        topic 84's KS1 on 1-4 to pass 100 of 1,000, against t84/long and t84/parts: policies, visits, step lengths, weights and Adam's memories bit for bit
    python b12_f17_tests.py middle       P on 1-4 to pass 300 of 1,000 with weights saved after 100 and 300, against topic 84's trunk, which saved only after 1,000: the same bit for bit. Then starts from both saved passes
    python b12_f17_tests.py start        on all four fresh games, once the trunks are there: pass 0 of a branch from the trunk's pass 100, 300 and 1,000 against the policy the trunk kept, and that 100 against 300 is refused
"""

import json
import sys

sys.dont_write_bytecode = True
BIN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/b12-f17/bin"
sys.path.insert(0, BIN)
import b12_f17_core as K                                                    # the pinned copies, from here on
import b12_f17_learn as R

N, L, V, torch = R.N, R.L, R.V, R.torch
assert all(m.__file__.replace("\\", "/").startswith(BIN) for m in (K, R, N, L, V))
FAILED = []


def say(name, ok, text):
    FAILED.append(name) if not ok else None
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


def known(bet):
    return V.read_exact(str(K.exact(bet)), R.H.name_of(str(K.game(bet))))


def settings():
    both = dict(kind="net", noise=1, noisy="all", value="shared", layers="shared", games=2000, scale="each", norm=1.0, ref="own", decay=0.99, window=50, double=0, every=100, share=0.05, share_end=0.05, fall=0, avg=0.99, last_copy=0, width=64,
                odd=0.0, touch=1, turned=0.0)
    for what, text, stored, want in (("trunk P", K.TRUNK, K.T84 / "trunks/thin-1_4-P", dict(alpha=0.045, alpha_end=0.045, rate=0.001, end=0.1, clip=0.2, brake=0.0, avg_from=200)),
                                     ("branches", K.THREE, K.T84 / "long/thin-1_4-KS1", dict(alpha=0.1, alpha_end=0.1, rate=0.003, end=1.0, clip=0.0, brake=4.0, avg_from=0))):
        o, m = N.options(text)[1], json.loads(stored.with_name(stored.name + ".json").read_text())
        say(f"settings, {what}", o == both | want and m["variant"] == text and m["settings"] == o and m["passes"] == K.PASSES, f"pull {o['alpha']}, rate {o['rate']} to {o['rate'] * o['end']:g}, clip {o['clip']}, brake {o['brake']}, average from {o['avg_from']}; the text and "
            f"what the trainer makes of it are those of {stored.parent.parent.name}/{stored.parent.name}/{stored.name}")
    new = json.loads((K.T84 / "long/thin-1_4-N.json").read_text())
    say("settings, new", new["variant"] == K.THREE and new["start"] is None, "topic 84's N has the same settings and no start")
    say("passes", K.KEPT == [0, 100, 200, 260, 280, 290, 300, 400, 500, 600, 700, 800, 900, 960, 980, 990, 1000] and K.BRANCHES == {"from100": 100, "from300": 300, "from1000": 1000, "new": None} and {100, 300, 1000} <= set(K.KEPT_TRUNK), "policies kept as the plan has them")
    say("fixed settings", (L.LAMBDA, L.VALUE, L.MINIBATCHES, N.M) == (0.95, 0.5, 16, 16), "lambda 0.95, value weight 0.5, 16 minibatches")


class Stop(Exception):
    pass


def until(text, last, start, keep_at, save_at):
    """A run of 1,000 passes left by force after pass `last`: the rate goes as in the whole run"""
    keep, seen, lengths, saved = {}, {}, [], {}

    class Last(dict):                                                       # the averaged policy is the last thing that is kept of a pass
        def __setitem__(self, t, x):
            super().__setitem__(t, x)
            if t == last:
                raise Stop
    avg = Last()
    try:
        N.learn(L.Game(str(K.game(K.TESTED))), list(K.SEEDS), K.PASSES, N.options(text)[1], *known(K.TESTED), keep, avg, start=start, keep_at=keep_at, kept_seen=seen, lengths=lengths, save_at=save_at, saved=saved)
    except Stop:
        return keep, avg, seen, lengths, saved
    raise AssertionError("it didn't stop")


def compare(what, got, stem, passes):
    """Policies, visits and step lengths up to the last of `passes` against a stored part"""
    (keep, avg, seen, lengths, _), theirs, m = got, V.policies(str(stem)), json.loads(stem.with_name(stem.name + ".json").read_text())
    times = list(dict.fromkeys(k[2] for k in m["index"] if k[0] == "net"))
    visits = torch.frombuffer(bytearray(stem.with_name(stem.name + "-seen.i64").read_bytes()), dtype=torch.int64).view(len(times), 2, m["infosets"])
    pairs = [(x[t][r], theirs[who, s, t]) for who, x in (("net", keep), ("avg", avg)) for t in passes if (who, 1, t) in theirs for r, s in enumerate(K.SEEDS)]
    steps = ["pass,seed,rms,mean_abs", *(f"{t},{s},{a:.17g},{b:.17g}" for t, s, a, b in lengths)]
    same = [all(torch.equal(a, b) for a, b in pairs), all(torch.equal(seen[t], visits[times.index(t)]) for t in passes), len(steps) == 1 + 2 * passes[-1] and steps == stem.with_name(stem.name + ".steps.csv").read_text().splitlines()[:len(steps)]]
    say(what, all(same), f"to pass {passes[-1]} of 1,000 against {stem.parent.parent.name}/{stem.parent.name}/{stem.name}, two seeds: " + ", ".join(f"{n} {'bit for bit' if s else 'NOT the same'}" for n, s in zip((f"{len(pairs)} policies", "visits", f"{len(steps) - 1} step lengths"), same)))


def again():
    got = until(K.THREE, 100, torch.load(K.T84 / "trunks/thin-1_4-P.pt")["at"][1000]["weights"], [0, 100], [100])
    compare("KS1 again", got, K.T84 / "long/thin-1_4-KS1", [0, 100])
    x, y = got[4][100], torch.load(K.T84 / "parts/thin-1_4-KS1.pt")["at"][100]      # t84/long saved nothing after pass 100; the branch of 300 passes did
    same = x["steps"] == y["steps"] and all(len(x[k]) == len(y[k]) and all(torch.equal(a, b) for a, b in zip(x[k], y[k])) for k in ("weights", "avg", "m", "v"))
    say("KS1 again, weights", same, f"weights, averaged weights and Adam's memories after pass 100 {'bit for bit' if same else 'NOT the same'} as in t84/parts")


def first_policy(game, exact, weights):
    keep = {}
    N.learn(game, list(K.SEEDS), 1, N.options(K.THREE)[1], *exact, keep, start=weights, keep_at=[0])
    return keep[0]


def starts(bet, stem, weights, passes):
    """weights: {pass: a trunk's latest weights}. Every start against the policy of its pass, and the start from pass 100 against the policy of pass 300, which must be refused"""
    game, exact = L.Game(str(K.game(bet))), known(bet)
    off = {}
    for t in passes:
        first = first_policy(game, exact, weights[t])
        try:
            off[t] = R.start_off(first, stem, t)
        except ValueError as e:
            off[t] = str(e)
        if t == 100:
            try:
                wrong = f"NOT refused, {R.start_off(first, stem, 300)}"
            except ValueError as e:
                wrong = f"refused: {e}"
    say(f"starts, {bet}", all(isinstance(x, float) for x in off.values()) and wrong.startswith("refused"), "policy at pass 0 against the trunk's: " + ", ".join(f"pass {t} off by {x}" for t, x in off.items()) + f"; pass 100 against 300 {wrong}")


def middle():
    got = until(K.TRUNK, 300, None, [100, 200, 300], [100, 300])
    stem = K.T84 / "trunks/thin-1_4-P"
    assert sorted(torch.load(f"{stem}.pt")["at"]) == [1000]
    compare("saving in the middle", got, stem, [100, 200, 300])
    starts(K.TESTED, stem, {t: got[4][t]["weights"] for t in (100, 300)}, (100, 300))


def start():
    for bet in K.BETS:
        starts(bet, K.trunk(bet), {t: R.weights_after(K.trunk(bet), t) for t in K.SAVED_TRUNK}, K.SAVED_TRUNK)


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(settings=settings, again=again, middle=middle, start=start)[what](*rest)
    sys.exit(bool(FAILED))
