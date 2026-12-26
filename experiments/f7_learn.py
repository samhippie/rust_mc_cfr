"""Follow-up F7: topic 67's two networks on cell A            (C:/Users/Sam/.venvs/t29-torch)

    python f7_learn.py test      topic 67's stored table A with *low* on its first 210 passes, bit for bit; the networks' settings; the counting changes nothing for a network. Times both networks. Prints no result
    python f7_learn.py run       both networks, 20 seeds each, 1,000 passes (t67_learn.NETS, t67_learn.do). Needs the coordinator's word (f6_runs.py go)
    python f7_learn.py again     the network with *low* once more, bit for bit

Everything that computes is t67_learn.py's, unchanged; what stopped the networks there was `run`, which isn't called. Files of a part: see t67_learn.py."""

import json
import sys
import time

sys.dont_write_bytecode = True
import f7_core as Q
import t67_learn as T
import torch

C, G, N, HOME = Q.C, T.G, T.N, Q.C.HOME
assert T.HOME == HOME == Q.F.F7 and [p["stem"] for p in T.NETS] == ["net-A-alike", "net-A-low"]


class Stop(Exception):
    pass


def short(p, stop, counting=True):
    """The first passes of a part at the rates of 1,000 passes -> last and averaged policies (seeds x passes x places), games by leaf, the clock at the start of every pass"""
    learn, eased, got, clock, seen = N.learn, N.eased, {}, [], []

    def catch(*a, **k):
        got.update(last=a[6], avg=a[7])
        return learn(*a, **k)

    def between(o, t):
        clock.append(time.process_time())
        if t > stop:
            raise Stop
        return eased(o, t)
    N.learn, N.eased = catch, between
    try:
        if counting:
            T.train(p, watch=seen)
        else:
            game, exact = T.L.Game(str(G.path(p["cell"], p["common"]))), T.Exactly(p)
            N.learn(game, list(p["seeds"]), T.PASSES, N.options("x=" + p["settings"])[1], exact, N.mixed_infosets(game, exact[0]), {}, {}, keep_at=range(1, T.PASSES + 1))
    except Stop:
        pass
    finally:
        N.learn, N.eased = learn, eased
    stack = lambda d: torch.stack([d[t] for t in sorted(d)], 1)[..., 1].contiguous() if d else None      # noqa: E731
    played = {(t, r): w.sum(1).to(torch.int32) for r, turn, t, w in seen if turn == 0}
    return stack(got["last"]), stack(got["avg"]), torch.stack([torch.stack([played[t, r] for t in range(stop)]) for r in range(len(p["seeds"]))]) if seen else None, clock


def stored(path, kind, *shape):
    return torch.frombuffer(bytearray(path.read_bytes()), dtype=kind).view(*shape)


def test():
    ok = []

    def say(name, good, text):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}: {text}", flush=True)
    G.write()
    names = ("t67_A_alike.json", "t67_A_low.json")
    say("the games", all((HOME / "games" / n).read_bytes() == (Q.OLD / "games" / n).read_bytes() for n in names), "written anew, byte by byte topic 67's")
    p, stop = T.TABLES[5], 210
    f = Q.OLD / "parts" / p["stem"]
    last, avg, played, _ = short(p, stop)
    a, b, c = stored(f.with_suffix(".f64"), torch.float64, 20, 1000, 4), stored(f.with_suffix(".avg.f64"), torch.float64, 20, 801, 4), stored(f.with_suffix(".i32"), torch.int32, 20, 1000, 10)
    same = [torch.equal(last, a[:, :stop]), torch.equal(avg, b[:, :stop - 199]), torch.equal(played, c[:, :stop])]
    say("topic 67's table", all(same) and p["stem"] == "table-A-low", f"{p['stem']}, 20 seeds, passes 1 to {stop}: last policies, averaged ones (from pass 200) and games by leaf {'the same bit for bit' if all(same) else same}")
    old = json.loads(f.with_suffix(".json").read_text())["all_settings"]
    for q in T.NETS:
        o = N.options("x=" + q["settings"])[1]
        say(f"settings, {q['stem']}", {k: (old[k], v) for k, v in o.items() if old[k] != v} == dict(kind=("table", "net"), rate=(0.003333, 0.001)) and len(q["seeds"]) == 20 and q["pull"] == 0.045 and T.PASSES == 1000,
            "the table's but for kind and rate (0.001): pull 0.045, share 0.05, 20 seeds, 1,000 passes, width 64")
    ms, runs = [], {}
    for q in T.NETS:
        r = q | dict(settings=q["settings"].replace(f"avg_from:{T.AVG_FROM}", "avg_from:31"))
        last, avg, played, clock = short(r, 60)
        runs[q["common"]] = last
        each = [1000 * (clock[b] - clock[a]) / (b - a) for a, b in ((2, 30), (31, 60))]
        ms.append((200 * each[0] + 800 * each[1]) / 1000)
        say(f"{q['stem']}, 60 passes", torch.isfinite(last).all() and torch.isfinite(avg).all() and (played.sum(2) == G.GAMES).all(), f"{each[0]:.0f} ms a pass, {each[1]:.0f} with averaged weights: {ms[-1]:.0f} core-seconds a part")
    x = short(T.NETS[0], 60, counting=False)[0]
    say("the counting", torch.equal(x, runs["alike"]) and not torch.equal(runs["low"], runs["alike"]), "without it, and with the average beginning at another pass, the network's 60 policies are the same bit for bit; *low* and *alike* differ")
    C.write(HOME / "ms.json", json.dumps(dict(net=max(ms))))
    C.write(HOME / "tested.json", json.dumps(all(ok)))
    print(f"{sum(ok)} of {len(ok)} hold")
    return all(ok)


def ready():
    if not Q.F.K.said("go"):
        sys.exit("the coordinator's word is missing (f6_runs.py go)")
    assert all(json.loads((HOME / x).read_text()) is True for x in ("tested.json", "verdict-tested.json", "recount-tested.json"))


def run():
    ready()
    for p in T.NETS:
        T.do(p)


def again():
    ready()
    p = T.NETS[1]
    a, b = T.do(p, "again"), HOME / "parts" / p["stem"]
    same = {x: a.with_name(a.name + x).read_bytes() == b.with_name(b.name + x).read_bytes() for x in (".f64", ".avg.f64", ".i32", ".csv")}
    print(f"{'ok  ' if all(same.values()) else 'FAIL'} {p['stem']} once more: policies of both kinds, games by leaf and readings {'the same bit for bit' if all(same.values()) else same}")
    return all(same.values())


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("test", "run", "again"):
        sys.exit(__doc__)
    C.begin(f"learn {what}")
    if what == "test":
        with C.lock(60):
            good = test()
    else:
        good = dict(run=run, again=again)[what]()
    C.note(f"learn {what}")
    print(f"{C.spent():.0f} core-seconds for both follow-ups so far")
    sys.exit(good is False)
