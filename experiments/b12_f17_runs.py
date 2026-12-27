"""Follow-up F17 of batch 12, "How late may the three begin?": the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/b12_f17_runs.py pin       b12-f17/bin: topic 84's trainer and helpers as they are, b12_f17_core.py and b12_f17_learn.py, with their hashes. Refused once something was trained with them
    python experiments/b12_f17_runs.py games     the four bet sizes: files, checks, unsettled or not, exact play (t64_games.py's functions), and that no other topic's learner had one of them -> games.csv. Stops at a settled one
    python experiments/b12_f17_runs.py tests     b12_f17_tests.py: settings, again, middle
    python experiments/b12_f17_runs.py trunks    the four trunks, then b12_f17_tests.py start -> tests/tested.json
    python experiments/b12_f17_runs.py run       game by game the four branches
    python experiments/b12_f17_runs.py after     every part there: finite, settings, passes, start, 2,000 games a pass; core-seconds by stage
    python experiments/b12_f17_runs.py status

Plan and arms: b12_f17_core.py. What is there isn't made again. The machine part is t71_core.py's: idle priority, logical processor 22, one process at a time under the exclusive lock on lock22, b12-f17/STOP looked for before each piece,
core-seconds of everything started in b12-f17/cpu.jsonl. No error of a run is printed anywhere.
"""

import json
import os
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import t71_core as M
import b12_f17_core as K

M.BUDGET["b12-f17"] = 1_750                                                 # core-seconds; there everything stops and the coordinator is told
M.use("b12-f17")
assert M.HOME == K.HOME
HERE, BIN = M.ROOT / "experiments", K.HOME / "bin"
PINNED = {**{n: K.T84 / "bin" / n for n in ("t29_learn.py", "t45_learn.py", "t46_learn.py", "t51_learn.py")}, **{n: HERE / n for n in ("b12_f17_core.py", "b12_f17_learn.py")}}


def read(path):
    return json.loads(path.read_text())


def save(path, x):
    M.write(path, json.dumps(x, indent=1))


def beside(stem, end):
    return stem.with_name(stem.name + end)


def hashes(folder):
    return dict(reversed(x.split("  ")) for x in (folder / "sha256.txt").read_text().splitlines())


def pinned():
    """The pinned files are what sha256.txt says, and the trainer with its helpers is topic 84's"""
    now, old = hashes(BIN), hashes(K.T84 / "bin")
    assert set(now) == set(PINNED) and all(M.sha(BIN / n) == h for n, h in now.items()) and all(now[n] == old[n] for n in now if n.startswith("t"))
    return now


def pin():
    if any((K.HOME / x).exists() for x in ("trunks", "parts")):
        sys.exit("something has been trained with the pinned files; they stay")
    BIN.mkdir(parents=True, exist_ok=True)
    for n, source in PINNED.items():
        shutil.copyfile(source, BIN / n)
    M.write(BIN / "sha256.txt", "".join(f"{M.sha(BIN / n)}  {n}\n" for n in sorted(PINNED)))
    pinned()
    print((BIN / "sha256.txt").read_text(), end="")


def call(what, seconds, script, *args, may_fail=False):
    """One program with PyTorch under the lock -> what it printed, its core-seconds"""
    with M.lock(seconds):
        p = subprocess.run([M.TORCH, "-B", "-W", "ignore", str(script), *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=M.IDLE, env=os.environ | dict(T51_CORE=str(M.CORE)))
        used = M.note(what)
    if p.returncode and not may_fail:
        raise SystemExit(f"{what} failed: {p.stdout[-1500:]} {p.stderr[-2500:]}")
    return (p, used) if may_fail else (p.stdout, used)


# ---------------------------------------------------------------- games


def games():
    """As b11_f14_runs.games and t86_games.py"""
    import t64_core as C
    C.HOME = K.HOME                                                         # where t64_games.py's functions write
    import t64_games as G
    import t69_games as T
    rows = []
    for bet in K.BETS:
        kept = K.HOME / "looked" / f"thin_{bet.replace('-', '_')}.json"
        if not kept.exists():
            with M.lock(30):
                G.write("thin", bet)
                r = G.check("thin", bet)
                r["cfr_last"] = G.last_error("thin", bet)
                r["unsettled"] = r["cfr_last"] > 1e-12
                save(kept, r)
        r = read(kept)
        if not r["unsettled"]:
            sys.exit(f"{bet} is settled ({r['cfr_last']:.1e}): stop and tell the coordinator")
        rows.append(r)
    for bet, r in zip(K.BETS, rows):
        done = C.exact_of("thin", bet).with_suffix(".json")
        if not done.exists():
            with M.lock(40):
                G.solve("thin", bet)
        if not K.exact(bet).exists():
            pinned()
            call(f"exact {bet}", 5, BIN / "b12_f17_learn.py", "exact", bet)
        r |= dict(exact_error=read(done)["file"], exact_passes=read(done)["passes"])
    with M.lock(30):
        mine = {T.content(K.game(b)): b for b in K.BETS}
        size = [K.game(b).stat().st_size for b in K.BETS]
        others = [p for p in K.DATA.glob("*/games*/*.json") if K.HOME not in p.parents and 0.8 * min(size) < p.stat().st_size < 1.25 * max(size)]
        contents = [T.content(p) for p in others]
    same = [(mine[h], str(p)) for p, h in zip(others, contents) if h in mine]
    assert len(mine) == len(K.BETS) and not same, same
    M.table(K.HOME / "games.csv", rows)
    for r in rows:
        print("  " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)
    print(f"new: {len(others)} files of about their sizes in other topics' folders ({', '.join(sorted(f'{p.parent.parent.name}/{p.stem}' for p in others))}), {len(set(contents))} different games, none is one of the four")


# ---------------------------------------------------------------- tests, trunks, branches


def sections(names):
    log, good = [], True
    for name, seconds in names:
        p, used = call(f"tests {name}", seconds, HERE / "b12_f17_tests.py", name, may_fail=True)
        log.append(p.stdout.strip() + (p.stderr[-2500:] if p.returncode else ""))
        good = good and p.returncode == 0
        print(log[-1] + f"   [{used:.1f} core-seconds]", flush=True)
    save(K.HOME / f"tests/{names[0][0]}-{time.strftime('%H%M%S')}.json", dict(ok=good, bin=pinned(), tests=M.sha(HERE / "b12_f17_tests.py"), log=log))
    if not good:
        sys.exit("a test failed; nothing more is run")


def tests():
    sections((("settings", 3), ("again", 12), ("middle", 30)))


def held(section):
    """This round of tests held, with these pinned files and this test file"""
    return any(x["ok"] and x["bin"] == pinned() and x["tests"] == M.sha(HERE / "b12_f17_tests.py") for x in map(read, (K.HOME / "tests").glob(f"{section}-*.json")))


def train(stem, seconds, job):
    if beside(stem, ".csv").exists():
        return
    pinned()
    stem.parent.mkdir(parents=True, exist_ok=True)
    begun = time.time()
    _, used = call(f"{stem.parent.name}/{stem.name}", seconds, BIN / "b12_f17_learn.py", "train", stem, json.dumps(job))
    print(f"  {time.strftime('%H:%M:%S')} {stem.parent.name}/{stem.name}: {used:.1f} core-seconds, {time.time() - begun:.0f} s; {M.spent():.0f} in all", flush=True)


def trunks():
    assert held("settings"), "the tests come first"
    for bet in K.BETS:
        train(K.trunk(bet), 70, dict(bet=bet, variant=K.TRUNK, keep=K.KEPT_TRUNK, save=K.SAVED_TRUNK, start=None, start_pass=None))
    sections((("start", 20),))


def job_of(bet, what):
    at = K.BRANCHES[what]
    return dict(bet=bet, variant=K.THREE, keep=K.KEPT, save=K.SAVED, start=str(K.trunk(bet)).replace("\\", "/") if at else None, start_pass=at)


def run():
    assert held("settings") and held("start"), "the tests come first"
    for bet in K.BETS:
        for what in K.BRANCHES:
            train(K.part(bet, what), 75, job_of(bet, what))
    print(f"all {len(K.BETS) * len(K.BRANCHES)} branches are there")


# ---------------------------------------------------------------- after


def after():
    import numpy as np
    stems = [(b, "P", K.trunk(b)) for b in K.BETS] + [(b, w, K.part(b, w)) for b in K.BETS for w in K.BRANCHES]
    said, _ = call("finite", 20, BIN / "b12_f17_learn.py", "finite", *(s for *_, s in stems))
    print(said.splitlines()[0], flush=True)
    bad = []
    with M.lock(15):
        for bet in K.BETS:
            g = read(K.game(bet))
            n, A = len(g["player"]), g["actions"]
            first = [i for i in range(n) if g["before"][i] < 0 and g["player"][i] == 0]
            for _, what, stem in (x for x in stems if x[0] == bet):
                m, trunk = read(beside(stem, ".json")), what == "P"
                o, kept = m["settings"], K.KEPT_TRUNK if trunk else K.KEPT
                hand = (0.045, 0.045, 0.001, 0.1, 0.2, 0, 200) if trunk else (0.1, 0.1, 0.003, 1, 0, 4, 0)
                same = (o["alpha"], o["alpha_end"], o["rate"], o["end"], o["clip"], o["brake"], o["avg_from"]) == hand and (o["share"], o["every"], o["games"], o["noise"], o["touch"], o["avg"], o["norm"], o["fall"], o["turned"], o["double"]) == (0.05, 100, 2000, 1, 1, 0.99, 1, 0, 0, 0)
                index = m["index"] == [[w, s, t] for w in ("net", "avg") for t in kept if w == "net" or not trunk or t >= 200 for s in K.SEEDS]
                begin = (m["start"], m["start_pass"], m["start_off"]) == ((job_of(bet, what)["start"], K.BRANCHES[what], 0.0) if not trunk and K.BRANCHES[what] else (None, None, None))
                x = np.fromfile(beside(stem, "-seen.i64"), "<i8").reshape(len(kept), 2, n)[:, :, first].sum(2)
                q = np.fromfile(beside(stem, ".f64"), "<f8").reshape(len(m["index"]), n, A)
                whole = np.abs(q.sum(2) - 1).max() < 1e-6 and q.min() >= 0 and all((x[i] == 2000 * t).all() for i, t in enumerate(kept))
                rows, steps = (len(beside(stem, e).read_text().splitlines()) - 1 for e in (".csv", ".steps.csv"))
                for word, ok in dict(settings=same, passes=index, start=begin, games=whole, lines=(rows, steps) == (302, 2000), game=m["game"] == K.game(bet).stem and m["passes"] == K.PASSES).items():
                    if not ok:
                        bad.append(f"{stem.name}: {word}")
    print(f"{len(stems)} parts: settings, kept passes, start, 2,000 games a pass and number of lines " + ("as planned" if not bad else "NOT as planned: " + "; ".join(bad)), flush=True)
    by = {}
    for x in map(json.loads, (K.HOME / "cpu.jsonl").read_text().splitlines()):
        w = x["what"]
        stage = "trunks" if w.startswith("trunks/") else "branches" if w.startswith("parts/") else "games" if w.startswith(("games", "exact")) else "tests" if w.startswith("tests") else "the rest"
        by[stage] = by.get(stage, 0) + x["cpu"]
    print("core-seconds: " + ", ".join(f"{a} {x:.0f}" for a, x in by.items()))
    return not bad and said.startswith("not finite: 0 of")


def status():
    print(f"{sum(beside(K.trunk(b), '.csv').exists() for b in K.BETS)} of 4 trunks, {sum(beside(K.part(b, w), '.csv').exists() for b in K.BETS for w in K.BRANCHES)} of 16 branches; {M.spent():.0f} of {M.MOST} core-seconds")


if __name__ == "__main__":
    calls = dict(pin=pin, games=games, tests=tests, trunks=trunks, run=run, after=after, status=status)
    if len(sys.argv) != 2 or sys.argv[1] not in calls:
        sys.exit(__doc__)
    M.begin(sys.argv[1])
    print(f"{time.strftime('%H:%M:%S')} {sys.argv[1]}, logical processor {M.CORE}, {M.LOCK.name}; {M.spent():.0f} core-seconds so far", flush=True)
    good = calls[sys.argv[1]]()
    print(f"{time.strftime('%H:%M:%S')} {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)
    sys.exit(good is False)
