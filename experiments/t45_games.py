"""Topic 45's games: 40 fresh signal games, the exact update's level on each, and the two groups

    python experiments/t45_games.py          -> results/t45-games.csv (again until it prints the groups)

The candidates (research_notes/network-lag/candidates.txt in claude-scratch) are taken in their order. Kept: 500 to 10,000 nodes, a tree that is
neither a used game's (hashes stored by topics 17, 25 and 35, and those of the used plain signal games without one, hashed here) nor taken already, and unsettled: plain CFR's last iterate after 5,000 full
passes above 10^-12 of the payoff range (t35_games.settled). Until there are 40.

`exact`: the exact update of rung 1 (t45_learn.py exact; alpha 0.1, a copy every 100 passes, 1,000 passes), the geometric mean over the readings after pass 800
at multiples of 7, last policy, over the payoff range. `rank` 1 is the lowest. *Low*: the six lowest at or above FLOOR; one below it is passed over and named.
*Ordinary*: ranks 18 to 23. If the low group's geometric mean isn't at most a quarter of the ordinary group's, nothing is to be trained.

Everything runs at idle priority, two processes at most. This file also holds what t45_runs.py needs too: the folders, the count of core-seconds
(a Windows job object around this process and all it starts) and the look at the ML session's training.
"""

import atexit
import ctypes
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["JOBS"] = "2"                                                    # t34_runs reads it: runs at a time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS, HOME = ROOT / "results", Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t45")
LIST = Path("C:/Users/Sam/repos/claude-scratch/research_notes/network-lag/candidates.txt")             # read only
RUNS = Path("D:/claud-ssd-scratch/randbats9/learn/runs")                    # read only: the ML session's
TORCH, LEARN = "C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe", str(ROOT / "experiments/t45_learn.py")
RESERVED = {"leduc:bets=2-2+noise:0.03:8029", "signal:seed=4448", "leduc:bets=2-2+mistake:30:0.25:6046", "signal:seed=3402"}     # never built, run or hashed
WANTED, SIZE, FLOOR, ORDINARY = 40, (500, 10_000), 1e-6, range(18, 24)
MOST, BEGUN, PAUSE = 7200, time.time(), 45                                  # core-seconds for the whole topic; nothing new after PAUSE seconds
TABLE = RESULTS / "t45-games.csv"


# ---------------------------------------------------------------- the machine


def idle():
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype, k.SetPriorityClass.argtypes = ctypes.c_void_p, [ctypes.c_void_p, wintypes.DWORD]
    assert k.SetPriorityClass(k.GetCurrentProcess(), 0x40)


class Meter:
    """Core-seconds of this process and everything it starts, kept in HOME/cpu, one file a call"""

    def __init__(self, what):
        k = self.k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateJobObjectW.restype = k.GetCurrentProcess.restype = ctypes.c_void_p
        k.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        k.QueryInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
        self.job = k.CreateJobObjectW(None, None)
        assert self.job and k.AssignProcessToJobObject(self.job, k.GetCurrentProcess()), ctypes.get_last_error()
        self.what, self.file = what, HOME / "cpu" / f"{int(time.time())}-{os.getpid()}.json"
        self.file.parent.mkdir(parents=True, exist_ok=True)
        atexit.register(self.write)

    def seconds(self):
        x = (ctypes.c_longlong * 6)()                                      # user, kernel, both again for this period, then counts
        assert self.k.QueryInformationJobObject(self.job, 1, x, ctypes.sizeof(x), None), ctypes.get_last_error()
        return (x[0] + x[1]) / 1e7

    def write(self):
        self.file.write_text(json.dumps(dict(what=self.what, start=BEGUN, wall=time.time() - BEGUN, cpu=self.seconds())))


def spent():
    """Core-seconds of all finished calls and parts so far"""
    return sum(json.loads(p.read_text())["cpu"] for p in (HOME / "cpu").glob("*.json"))


def log():
    """The log of the ML session's training if it was written in the last 3 minutes"""
    logs = [p for p in RUNS.glob("*/log.jsonl") if time.time() - p.stat().st_mtime < 180]
    return max(logs, key=lambda p: p.stat().st_mtime) if logs else None


def held_up():
    """Why nothing new may start, or None"""
    if time.time() - BEGUN > PAUSE:
        return f"{PAUSE} seconds"
    if spent() > MOST:
        return "2 core-hours are used up"
    if (now := log()) is None:
        return None
    file = HOME / "levels.json"
    level = (json.loads(file.read_text()) if file.exists() else {}).get(now.parent.name)
    last = [json.loads(x)["iter_s"] for x in now.read_text().splitlines()[-3:]]
    if level is None:
        return f"the training {now.parent.name} is running and has no level yet (t45_runs.py level)"
    if np.median(last) > 1.05 * level:
        return f"the training {now.parent.name} is slow: {last} s an iteration, without us {level}"


def torch(*args):
    """t45_learn.py; its printed levels are never shown. Returns its processor time"""
    p = subprocess.run([TORCH, "-W", "ignore", LEARN, *map(str, args)], capture_output=True, text=True, creationflags=0x40)
    if p.returncode:
        raise RuntimeError(p.stderr[-800:])
    return float(p.stdout.rsplit("cpu ", 1)[1])


def json_of(game):
    return HOME / "games" / (re.sub(r"[^a-z0-9.]+", "_", game) + ".json")   # as t29_views.path


def level(d):
    """Geometric mean over the readings of the last fifth"""
    x = d[(d.t > 0.8 * d.passes) & (d.t % 7 == 0)].level
    return float(np.exp(np.log(x.clip(lower=1e-17)).mean()))


# ---------------------------------------------------------------- the choice


def candidates():
    seeds = [int(s) for s in LIST.read_text(encoding="utf-8").strip().splitlines()[-1].split(",")]
    names = [f"signal:seed={s}" for s in seeds]
    assert len(names) == len(set(names)) and not RESERVED & set(names)
    return names


def unstored(names, stored):
    """Hashes of the used plain signal games whose hash no result file has (amendment 10)"""
    import t35_games
    file = HOME / "used-trees.csv"
    todo = sorted(n for n in t35_games.used() if re.fullmatch(r"signal:seed=\d+", n) and n not in stored and n not in RESERVED and n not in names)
    d = pd.read_csv(file) if file.exists() else pd.DataFrame(columns=["game", "nodes", "tree"])
    if new := [n for n in todo if n not in set(d.game)]:
        with ThreadPoolExecutor(2) as pool:
            looks = list(pool.map(t35_games.look, new))
        assert all(x[1] for x in looks), "a used game wasn't built"
        d = pd.concat([d, pd.DataFrame([dict(game=n, nodes=x[1], tree=x[0]) for n, x in zip(new, looks)])])
        d.to_csv(file, index=False)
    return dict(zip(d.tree, d.game))


def walk():
    """The candidates looked at, in order, with the reason for dropping one; stops at WANTED or at the end of the list, and goes on if the list has grown"""
    file, names = HOME / "walk.csv", candidates()
    rows = pd.read_csv(file, keep_default_na=False).to_dict("records") if file.exists() else []
    assert [r["game"] for r in rows] == names[:len(rows)], "the list has changed at its start"
    if len(rows) == len(names) or sum(not r["dropped"] for r in rows) == WANTED:
        return pd.DataFrame(rows)
    import t35_games
    t35_games.WORK = HOME
    old = t35_games.used() & set(names[len(rows):])
    tables = pd.concat([pd.read_csv(RESULTS / f"{f}-games.csv")[["game", "tree"]] for f in ("t25", "t35", "t17")]).dropna()
    more = unstored(set(names), set(tables.game))
    have = more | {h[:16]: g for g, h in zip(tables.game, tables.tree)}
    assert not [r["game"] for r in rows if not r["dropped"] and r["tree"] in have], "a kept game has a used tree"
    print(f"{len(have)} trees of used games, {len(more)} of them hashed here", flush=True)
    have |= {r["tree"]: r["game"] for r in rows if not r["dropped"]}
    print(f"new candidates named in the lab's results: {sorted(old) or 'none'}", flush=True)
    while (kept := sum(not r["dropped"] for r in rows)) < WANTED and len(rows) < len(names):
        batch = names[len(rows):len(rows) + WANTED - kept]                 # each of these would be looked at one by one as well
        with ThreadPoolExecutor(2) as pool:
            looks = list(pool.map(t35_games.look, batch))
        new = []
        for n, (h, nodes, seqs, choice) in zip(batch, looks):
            why = "named in the lab's results" if n in old else f"not built: {h}" if not nodes else "too small" if nodes < SIZE[0] else "too large" if nodes > SIZE[1] else f"tree of {have[h]}" if h in have else ""
            if not why:
                have[h] = n
            new.append(dict(place=len(rows) + len(new) + 1, game=n, nodes=nodes, sequences=seqs, tree=h, choice=choice, dropped=why))
        fit = [r["game"] for r in new if not r["dropped"]]
        kind = t35_games.settled(fit) if fit else None
        for r in new:
            if not r["dropped"]:
                r |= dict(range=float(kind.range[r["game"]]), cfr_last=float(kind["last"][r["game"]]))
                if not r["cfr_last"] > 1e-12:
                    r["dropped"] = "settled"
        rows += new
    d = pd.DataFrame(rows)
    d.to_csv(file, index=False)
    return pd.read_csv(file, keep_default_na=False)


def prepare(games):
    """The files the learner reads (t29_views.py)"""
    todo = [g for g in games if not json_of(g).exists()]
    if todo:
        import t29_views
        t29_views.HOME = HOME                                              # where it writes; its program keeps its place
        with ThreadPoolExecutor(1) as pool:
            for g in todo:
                if why := held_up():
                    return why
                pool.submit(t29_views.prepare, g).result()


def exact(game):
    out = HOME / "exact" / f"{json_of(game).stem}.csv"
    if not out.exists():
        if why := held_up():
            return why
        out.parent.mkdir(exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        torch("exact", tmp, json_of(game), 1000, "last")
        tmp.replace(out)
    return level(pd.read_csv(out))


def groups(d):
    """Ranks by exact level, the low and the ordinary group"""
    kept = d[d.dropped == ""].sort_values("exact")
    d["rank"] = pd.Series(range(1, len(kept) + 1), index=kept.index, dtype="Int64").reindex(d.index)
    low = kept[kept.exact >= FLOOR].index[:6]
    d["group"] = ""
    d.loc[low, "group"] = "low"
    d.loc[d["rank"].isin(ORDINARY).fillna(False).astype(bool), "group"] = "ordinary"
    d["note"] = np.where(d.exact < FLOOR, "below the floor, passed over", "")
    return d


def mean(d, group):
    return float(np.exp(np.log(d[d.group == group].exact).mean()))


def main():
    d = walk()
    kept = list(d[d.dropped == ""].game)
    print(f"{len(d)} candidates looked at, the last one draw {d.place.iloc[-1]}, {d.game.iloc[-1]}; {len(kept)} kept; dropped: {d[d.dropped != ''].dropped.value_counts().to_dict()}", flush=True)
    if why := prepare(kept):
        return print("stopped:", why)
    with ThreadPoolExecutor(2) as pool:
        levels = dict(zip(kept, pool.map(exact, kept)))
    if bad := [x for x in levels.values() if isinstance(x, str)]:
        return print("stopped:", bad[0])
    d["exact"] = d.game.map(levels)
    d["infosets"] = [len(json.loads(json_of(g).read_text())["player"]) if g in levels else None for g in d.game]
    d["infosets"] = d["infosets"].astype("Int64")
    d = groups(d)
    if short := len(kept) < WANTED:
        d["group"] = ""
    d.to_csv(TABLE, index=False)
    if short:
        print(d[d.dropped == ""].sort_values("rank")[["rank", "place", "game", "nodes", "infosets", "exact", "note"]].to_string(index=False))
        return print(f"STOP: the list is at its end with {len(kept)} of {WANTED} games, so there are no ranks among 40 and no groups")
    print(d[d.group != ""].sort_values("rank")[["rank", "group", "game", "nodes", "infosets", "exact", "note"]].to_string(index=False))
    a, b = mean(d, "low"), mean(d, "ordinary")
    print(f"geometric mean level: low {a:.3e}, ordinary {b:.3e}, ratio {a / b:.4f}: {'goes on' if a <= b / 4 else 'STOP, more than a quarter'}")


if __name__ == "__main__":
    idle()
    meter = Meter("games")
    main()
    meter.write()
    print(f"{meter.seconds():.0f} core-seconds now, {spent() / 60:.1f} core-minutes in all")
