"""Topic 96, "Its own tries, or its neighbours?": the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t96_runs.py pin                t96/bin: topic 64's trainer files as they are, t96_trainer.py as t45_learn.py, t64_core.py, t96_core.py and t96_learn.py, with their hashes. Refused once a part is there
    python experiments/t96_runs.py games 1-2          the files of a bet, checked, with their hashes in games.jsonl. `games fresh`: all six, once the tests hold and HOME/fresh.txt is there
    python experiments/t96_runs.py tests              t96_tests.py section by section -> tested.json
    python experiments/t96_runs.py look [FEE]         all arms on 1-2, for time and gates only
    python experiments/t96_runs.py first [FEE]        phase 1 alone on 1-2, and how many places each of the plan's conditions leaves
    python experiments/t96_runs.py gates BET [FEE]    the gates of a bet -> gates-BET-fFEE.json
    python experiments/t96_runs.py one [FEE]          phase 1 (One, One-0, One-T) on all six fresh bets, then how many places count in each -> counts-BET-fFEE.json. Refuses unless the tests hold, the parts of 1-2 at this fee are whole and
                                                      the tables' ratio there is inside its gate
    python experiments/t96_runs.py two [FEE]          phase 2 on the bets that HOME/start.txt lists, a JSON list: the coordinator's word, after its own count of the places. A bet that isn't on it is left out
    python experiments/t96_runs.py after [FEE]        whether every part of these bets is whole and finite -> after-fFEE.json
    python experiments/t96_runs.py status

Arms and files: t96_core.py. FEE is 0.2 unless it is given. What is there isn't made again. The machine part is t71_core.py's: idle priority, logical processor 22, one process at a time under the exclusive lock on lock22, which goes back after every
part (about 20 s), STOP in t96 looked for before each piece, core-seconds of everything started in t96/cpu.jsonl, 2,700 at most. No error of a player and no ratio between network arms is worked out or printed anywhere.
"""

import json
import math
import os
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import t71_core as M
import t96_core as K
import t96_games as G

M.BUDGET["t96"] = 2_700
M.use("t96")
assert M.HOME == K.HOME and M.LOCK.name == "lock22" and M.CORE == 22
HERE, BIN, PARTS, PART = M.ROOT / "experiments", K.HOME / "bin", K.HOME / "parts", 30
PINNED = {**{n: K.OLDER / "bin" / n for n in ("t29_learn.py", "t46_learn.py", "t51_learn.py")}, "t45_learn.py": HERE / "t96_trainer.py", **{n: HERE / n for n in ("t64_core.py", "t96_core.py", "t96_learn.py")}}
CODE = ("t96_tests.py", "t96_games.py", "t96_runs.py")
SECTIONS = (("games", 40), ("marks", 5), ("short", 15), ("zero", 25), ("tries", 45), ("again", 20), ("beside", 20), ("settings", 40))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, x):
    M.write(path, json.dumps(x, indent=1))


def hashes(folder):
    return dict(reversed(x.split("  ")) for x in (folder / "sha256.txt").read_text().splitlines())


def pinned():
    """The pinned files are what sha256.txt says, and topic 64's are still topic 64's"""
    now, old = hashes(BIN), hashes(K.OLDER / "bin")
    assert set(now) == set(PINNED) and all(M.sha(BIN / n) == h for n, h in now.items())
    assert all(now[n] == old[n] for n in ("t29_learn.py", "t46_learn.py", "t51_learn.py"))
    return now


def pin():
    if PARTS.exists():
        sys.exit("something has been trained with the pinned files; they stay")
    BIN.mkdir(parents=True, exist_ok=True)
    for n, source in PINNED.items():
        shutil.copyfile(source, BIN / n)
    M.write(BIN / "sha256.txt", "".join(f"{M.sha(BIN / n)}  {n}\n" for n in sorted(PINNED)))
    pinned()
    print((BIN / "sha256.txt").read_text(), end="")


def call(what, seconds, exe, script, *args, may_fail=False):
    """One program under the lock -> what it printed, its core-seconds"""
    with M.lock(seconds):
        p = subprocess.run([exe, "-B", "-W", "ignore", str(script), *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=M.IDLE, env=os.environ | dict(T51_CORE=str(M.CORE)))
        used = M.note(what)
    if p.returncode and not may_fail:
        raise SystemExit(f"{what} failed: {p.stdout[-1500:]} {p.stderr[-2500:]}")
    return (p, used) if may_fail else (p.stdout, used)


# ---------------------------------------------------------------- games and tests


def listed():
    f = K.HOME / "games.jsonl"
    return {(r["bet"], r["fee"]): r for r in map(json.loads, f.read_text().splitlines())} if f.exists() else {}


def whole(bet, fee):
    """The bet's files are the ones that were built"""
    r = listed().get((bet, fee))
    assert r and r["sha"] == {f.name: M.sha(f) for f in G.files(bet, fee)}, f"the files of {bet} aren't there or have changed"
    return r["sha"]


def games(which, fee=K.FEE):
    if which == "fresh":
        ready()
    for bet in K.FRESH if which == "fresh" else [which]:
        G.allowed(bet)
        if (bet, fee) in listed():
            whole(bet, fee)
            continue
        with M.lock(45):
            begun = time.time()
            said = G.build(bet, fee)
            r = dict(bet=bet, fee=fee, sha={f.name: M.sha(f) for f in G.files(bet, fee)}, **said)
            with open(K.HOME / "games.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
            used = M.note(f"games {bet}")
        print(f"  {bet}: {r['places']:,} places, {r['ends']:,} ends, off the rules by {r['off_rules']:.0e}; {r['raise']:,} with a raise, {r['tenth']} in the tenth, {r['tries']} with tries and {r['rest']} without; {used:.0f} core-seconds, {time.time() - begun:.0f} s", flush=True)


def code():
    return {n: M.sha(HERE / n) for n in CODE[:2]}


def tests():
    pinned()
    out = []
    for section, seconds in SECTIONS:
        p, used = call(f"tests {section}", seconds, M.TORCH if section not in ("games", "marks") else sys.executable, HERE / "t96_tests.py", section, may_fail=True)
        text = p.stdout.rstrip() + (p.stderr[-2500:] if p.returncode else "")
        print(text + f"   [{used:.1f} core-seconds]", flush=True)
        out.append((p.returncode == 0, text))
    ok = all(x for x, _ in out)
    save(K.HOME / "tested.json", dict(ok=ok, bin=pinned(), games=whole(K.OLD, K.FEE), code=code(), log=[x for _, x in out]))
    print("tests: " + ("all hold" if ok else "FAIL"))
    return ok


def ready():
    t = read(K.HOME / "tested.json")
    assert t["ok"] and t["bin"] == pinned() and t["games"] == whole(K.OLD, K.FEE) and t["code"] == code(), "the tests come first"


# ---------------------------------------------------------------- parts and gates


def train(bet, arm, fee):
    stem = PARTS / K.name(bet, arm, fee)
    if stem.with_name(stem.name + ".csv").exists():
        return
    PARTS.mkdir(parents=True, exist_ok=True)
    pinned()
    begun = time.time()
    _, used = call(f"parts/{stem.name}", PART, M.TORCH, BIN / "t96_learn.py", "train", str(stem).replace("\\", "/"), json.dumps(K.job(bet, arm, fee)))
    print(f"  {time.strftime('%H:%M:%S')} parts/{stem.name}: {used:.1f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} in all", flush=True)


def play(bet, arm, fee):
    """{(seed, pass): play}"""
    import numpy as np
    stem = PARTS / K.name(bet, arm, fee)
    m = read(stem.with_name(stem.name + ".json"))
    x = np.fromfile(f"{stem}.f64", "<f8").reshape(len(m["index"]), K.PLACES, K.MOVES)
    return {(s, t): x[k] for k, (_, s, t) in enumerate(m["index"])}


LIMITS = {"One": (0.01, 0.02), "One-0": (0.01, 0.02), "One-T": (None,)}      # the raise's chance at the turn has to be under this; the table's gate has no limit (coordinator, 2026-12-27, after the look at a fee of 0.2)


def counted(bet, fee):
    """From phase 1 alone: the counting places by player, limit and seed, and how far their leads are apart -> what is written down, tenth, {(player, limit, seed): which of the tenth count}. Under a lock"""
    import numpy as np
    G.allowed(bet)
    whole(bet, fee)
    m, out, chosen = read(K.marks(bet)), dict(bet=bet, fee=fee, players=[]), {}
    readers = [G.reader(K.game(bet, kind, fee)) for kind in ("all", "scattered")]
    tenth, tries = np.array(m["tenth"]), np.isin(m["tenth"], m["tries"])
    for one, limits in LIMITS.items():
        q = play(bet, one, fee)
        for limit in limits:
            rows = []
            for s in K.SEEDS:
                x = q[s, K.PASSES]
                (at, a, n), (_, b, _) = (G.lead(g, x) for g in readers)
                here = np.searchsorted(at, tenth)
                a, b, n, low = a[here], b[here], n[here], x[tenth, K.RAISE]
                c = chosen[one, limit, s] = (a >= 0.04) & (b >= 0.04) & (n >= 0.5) & (low < (limit or 2))
                rows.append(dict(seed=s, tries=int((c & tries).sum()), rest=int((c & ~tries).sum()), apart=float(np.abs(a - b)[c].mean() / ((a + b) / 2)[c].mean()), lead_all=float(a[c].mean()), lead_scattered=float(b[c].mean()),
                                 raise_at_the_turn=float(np.median(low[c])), visits=float(n[c].mean()), of=len(tenth)))
            half = [sum(r[k] for r in rows) / 2 for k in ("tries", "rest")]
            out["players"].append(dict(player=one, limit=limit, seeds=rows, mean_tries=half[0], mean_rest=half[1], enough=min(half) >= 15 and sum(half) >= 30, level=max(r["apart"] for r in rows) <= 0.1))
    return out, tenth, chosen


def told(out):
    bet = out["bet"]
    for r in out["players"]:
        each = lambda k, how: ", ".join(format(y[k], how) for y in r["seeds"])      # noqa: B023, E731
        word = "no limit" if r["limit"] is None else f"under {r['limit']:.0%}"
        print(f"  {bet} {r['player']:5s} {word}: counting places with tries {each('tries', 'd')} (mean {r['mean_tries']:g}), without {each('rest', 'd')} (mean {r['mean_rest']:g}), of {r['seeds'][0]['of']}: {'enough' if r['enough'] else 'TOO FEW'}; "
              f"leads apart by {each('apart', '.3f')}: {'holds' if r['level'] else 'FAILS'}; lead {each('lead_all', '.3f')}, median chance {each('raise_at_the_turn', '.1e')}, visits a pass {each('visits', '.1f')}")


def gates(bet, fee=K.FEE):
    """The plan's four gates for one bet, for each limit, and nothing that compares two network arms"""
    import numpy as np
    with M.lock(30):
        out, tenth, chosen = counted(bet, fee)

        def rise(arm, one, limit):
            p = play(bet, arm, fee)
            return [np.log(p[s, 100][tenth, K.RAISE] / p[s, 0][tenth, K.RAISE])[chosen[one, limit, s]] for s in K.SEEDS]
        mean = lambda v: float(np.concatenate(v).mean())                    # noqa: E731
        out["all_rises"] = {f"under {limit:g}": dict(mean=mean(x), seeds=[float(v.mean()) for v in x], over_ln_2=mean(x) > math.log(2)) for limit in LIMITS["One"] for x in [rise("All", "One", limit)]}
        a, b = rise("All-T", "One-T", None), rise("Scattered-T", "One-T", None)
        out["table"] = dict(all=mean(a), scattered=mean(b), ratio=mean(b) / mean(a), seeds=[float(v.mean() / u.mean()) for u, v in zip(a, b)])
        out["table"]["holds"] = 0.8 <= out["table"]["ratio"] <= 1.25
    save(K.HOME / f"gates-{bet}-{K.tag(fee)}.json", out)
    told(out)
    t = out["table"]
    print(f"  {bet} All rises in ln chance to pass 100 by " + ", ".join(f"{x['mean']:.2f} ({k}; seeds {x['seeds'][0]:.2f}, {x['seeds'][1]:.2f}): {'over' if x['over_ln_2'] else 'UNDER'} ln 2" for k, x in out["all_rises"].items()))
    print(f"  {bet} tables, all places that lead and are seen: Scattered-T over All-T {t['ratio']:.3f} (seeds {', '.join(format(y, '.3f') for y in t['seeds'])}; All-T rises by {t['all']:.2f}): {'holds' if t['holds'] else 'FAILS'}", flush=True)
    return out


def first(fee=K.FEE):
    """Which condition leaves how many of the tenth's places, one after the other, in the plan's order"""
    import numpy as np
    ready()
    games(K.OLD, fee)
    for arm in ("One", "One-0", "One-T"):
        train(K.OLD, arm, fee)
    with M.lock(15):
        m, readers = read(K.marks(K.OLD)), [G.reader(K.game(K.OLD, kind, fee)) for kind in ("all", "scattered")]
        tenth, tries = np.array(m["tenth"]), np.isin(m["tenth"], m["tries"])
        print(f"  {K.OLD}, fee {fee:g}: places of the tenth with tries + without, of {tries.sum()} + {(~tries).sum()}, each condition on top of those before it")
        for one in ("One", "One-0", "One-T"):
            q = play(K.OLD, one, fee)
            for s in K.SEEDS:
                x = q[s, K.PASSES]
                (at, a, n), (_, b, _) = (G.lead(g, x) for g in readers)
                here = np.searchsorted(at, tenth)
                a, b, n, low = a[here], b[here], n[here], x[tenth, K.RAISE]
                left, words = np.ones(len(tenth), bool), []
                for word, c in (("raise under 1%", low < 0.01), ("lead 0.04 in all", a >= 0.04), ("and in scattered", b >= 0.04), ("half a visit", n >= 0.5)):
                    left = left & c
                    words.append(f"{word} {(left & tries).sum()} + {(left & ~tries).sum()}")
                turns = (a >= 0.04) & (b >= 0.04) & (n >= 0.5)              # a good move after the turn at a place that is seen, whatever its chance
                print(f"  {one:5s} seed {s}: " + ", ".join(words) + f" | good and seen {turns.sum()}, their raise's chance at the turn: quarter under {np.quantile(low[turns], 0.25):.1e}, half under {np.quantile(low[turns], 0.5):.1e}; under 2% {(turns & (low < 0.02)).sum()}, under 5% {(turns & (low < 0.05)).sum()} | leads of the places left apart by {np.abs(a - b)[left].mean() / ((a + b) / 2)[left].mean():.3f}")


def look(fee=K.FEE):
    ready()
    games(K.OLD, fee)
    whole(K.OLD, fee)
    for arm in K.ARMS:
        train(K.OLD, arm, fee)
    gates(K.OLD, fee)
    cost = sum(json.loads(x)["cpu"] for x in (K.HOME / "cpu.jsonl").read_text().splitlines() if json.loads(x)["what"].startswith(f"parts/{K.name(K.OLD, '', fee)}"))
    print(f"all {len(K.ARMS)} arms on {K.OLD}: {cost:.0f} core-seconds; six fresh bets: {6 * cost:.0f}; with what is spent {M.spent() + 6 * cost:.0f} of {M.MOST}")


FIRST = [a for a, x in K.ARMS.items() if x[2] is None]


def one(fee=K.FEE):
    ready()
    x = read(K.HOME / f"gates-{K.OLD}-{K.tag(fee)}.json")
    assert x["table"]["holds"] and after(fee, (K.OLD,)), "the look on 1-2 at this fee comes first"
    for bet in K.FRESH:
        whole(bet, fee)
    for bet in K.FRESH:
        for arm in FIRST:
            train(bet, arm, fee)
    for bet in K.FRESH:
        with M.lock(10):
            out, _, _ = counted(bet, fee)
        save(K.HOME / f"counts-{bet}-{K.tag(fee)}.json", out)
        told(out)
    print(f"phase 1 of all {len(K.FRESH)} bets is there; phase 2 waits for the coordinator")


def staying():
    """The bets of phase 2, by the coordinator's word"""
    f = K.HOME / "start.txt"
    assert f.exists(), "the coordinator's word comes first"
    bets = read(f)
    assert bets and set(bets) <= set(K.FRESH) and len(set(bets)) == len(bets)
    return bets


def two(fee=K.FEE):
    ready()
    bets = staying()
    for bet in bets:
        whole(bet, fee)
        assert all((PARTS / f"{K.name(bet, a, fee)}.csv").exists() for a in FIRST), "phase 1 comes first"
        for arm in K.ARMS:
            train(bet, arm, fee)
        if not (K.HOME / f"gates-{bet}-{K.tag(fee)}.json").exists():
            gates(bet, fee)
    print(f"all {len(bets) * len(K.ARMS)} parts of {', '.join(bets)} are there")


def after(fee=K.FEE, bets=None):
    import numpy as np
    bets = bets or staying()
    bad = []
    with M.lock(30):
        for bet in bets:
            for arm, (_, _, start, chance) in K.ARMS.items():
                stem = PARTS / K.name(bet, arm, fee)
                m, x = read(stem.with_name(stem.name + ".json")), np.fromfile(f"{stem}.f64", "<f8")
                seen = np.fromfile(f"{stem}-seen.i64", "<i8").reshape(7, 2, K.PLACES)
                ok = x.size == 14 * K.PLACES * 3 and np.isfinite(x).all() and np.abs(x.reshape(14, K.PLACES, 3).sum(2) - 1).max() < 1e-6 and m["index"] == [["net", s, t] for t in K.KEPT for s in K.SEEDS] and m["start_off"] == (0 if start else None) and not seen[0].any() and (np.diff(seen, axis=0) >= 0).all()
                ok = ok and m["variant"] == K.job(bet, arm, fee)["variant"] and m["file"] == K.job(bet, arm, fee)["game"]
                if chance is not None:
                    k, p = np.fromfile(f"{stem}-tries.i16", "<i2").reshape(300, 2, K.PLACES), np.fromfile(f"{stem}-push.f64", "<f8").reshape(7, 2, K.PLACES)
                    out = np.setdiff1d(np.arange(K.PLACES), read(K.marks(bet))["tries"])
                    n, v = k.sum((0, 2)), seen[-1][:, read(K.marks(bet))["tries"]].sum(1)
                    ok = ok and not k[:, :, out].any() and not p[:, :, out].any() and np.isfinite(p).all() and k.sum(2).tolist() == m["tries_a_pass"] and (np.abs(n - chance * v) < 5 * np.sqrt(chance * (1 - chance) * v)).all()
                bad += [] if ok else [stem.name]
    save(K.HOME / f"after-{K.tag(fee)}{'-look' if K.OLD in bets else ''}.json", dict(bets=list(bets), fee=fee, bad=bad))
    print(f"{len(bets) * len(K.ARMS)} parts looked at, not whole: {bad or 'none'}")
    return not bad


def status():
    for fee in (0.2, 0.3):
        print(f"fee {fee:g}, parts of {len(K.ARMS)} by bet: " + ", ".join(f"{b} {sum((PARTS / f'{K.name(b, a, fee)}.csv').exists() for a in K.ARMS)}" for b in (K.OLD, *K.FRESH)))
    print(f"{M.spent():.0f} of {M.MOST} core-seconds")


if __name__ == "__main__":
    calls = dict(pin=pin, games=games, tests=tests, look=look, first=first, gates=gates, one=one, two=two, after=after, status=status)
    if len(sys.argv) < 2 or sys.argv[1] not in calls:
        sys.exit(__doc__)
    what, *rest = sys.argv[1:]
    M.begin(what)
    print(f"{time.strftime('%H:%M:%S')} {what}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[what](*(x if n == 0 and what in ("games", "gates") else float(x) for n, x in enumerate(rest)))
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
