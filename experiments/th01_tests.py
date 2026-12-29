"""Tests of the guard in th01_run.py (a forecast whose program fails doesn't end the runs) and of how th01_read.py counts such a case.
Look trees only. The files go to a folder of their own, HOME/guard.

    PY=C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe
    $PY experiments/th_slot.py --who T01 --most 60 -- $PY experiments/th01_tests.py              # some 10 s
"""

import math
import shutil
import sys
import warnings

import numpy as np

import th01_read as T
import th01_run as R
import th_pool as P

BROKEN, LATE, EARLIER = "signal-079", "leduc-018", "duel-079"    # the program fails; takes too long; fails before there is a T0


def forced():
    """The jobs of the three trees again, each with a failure of another kind. All other rows are the look half's"""
    home, new = R.HOME, R.HOME / "guard"
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir()
    old = {k: P.Lines(home / f"{k}-look.jsonl") for k in ("told", "came")}
    before = T.cases("look")
    for k, rows in old.items():
        (new / f"{k}-look.jsonl").write_text("".join("\n" + line for line in (home / f"{k}-look.jsonl").read_text(encoding="utf-8").splitlines()
                                                     if line and line.split('"')[1].split()[0] not in (BROKEN, LATE, EARLIER)), encoding="utf-8")
    R.HOME, name = new, {P.name_of(t): t for t in (BROKEN, LATE, EARLIER)}
    course, run = R.S.Course, R.G.run
    which = lambda game: next(t for n, t in name.items() if game.name.startswith(n))

    def broken_course(game, H, rho, limit, stop, seconds):
        if which(game) == LATE:
            return course(game, H, rho, limit, stop, seconds=0)
        raise IndexError("forced")

    def broken_run(game, *a, **b):
        if which(game) == EARLIER:
            raise MemoryError("forced, too")
        return run(game, *a, **b)

    try:
        R.S.Course, R.G.run = broken_course, broken_run
        R.main("look", 60, set(name.values()))
    finally:
        R.S.Course, R.G.run = course, run
    told, came = (P.Lines(new / f"{k}-look.jsonl") for k in ("told", "came"))
    assert set(told) == set(old["told"]) and set(came) == set(old["came"]), "a job is missing"
    for key in told:
        assert came[key]["rules"] == old["came"][key]["rules"], f"{key}: the rules ran differently"
        tree = key.split()[0]
        if tree in (BROKEN, LATE, EARLIER) and old["told"][key]["error"] <= R.START:
            assert told[key]["failed"].split(":")[0] == {BROKEN: "IndexError", LATE: "TimeoutError", EARLIER: "MemoryError"}[tree], told[key]
            assert "told" not in told[key] and (tree == EARLIER or told[key]["T0"] == old["told"][key]["T0"])
        elif tree not in (BROKEN, LATE, EARLIER):
            assert told[key] == old["told"][key]
    return before, T.cases("look")


def pairs(d):
    return set(zip(d.tree, d.dose))


def main():
    before, now = forced()
    lost = now.failed != ""
    print(f"{lost.sum()} failed forecasts, the rules' passes as before in all {len(now)} cases")
    for k in (6, 7):                                             # lines 1 and 4: as many cases, each failed one a miss larger than any other, and the rival closer
        a, b = T.noisy(before, k), T.noisy(now, k)
        assert pairs(a) == pairs(b), "the asked cases aren't the same"
        assert np.isinf(T.miss(b[f"told{k}"], b[f"came{k}"])[b.failed != ""]).all() and (T.closer(b, k, T.fitted)[b.failed != ""] == 0).all()
        by_tree = lambda q: q.assign(v=T.closer(q, k, T.fitted)).groupby("tree").v.mean()
        x = by_tree(b[b.failed == ""]).reindex(b.tree.unique()).fillna(0)                        # these three trees fail at all doses or at none
        got = T.band(b, T.closer(b, k, T.fitted))[0]
        assert abs(x.mean() - got) < 1e-12, (x.mean(), got)
        print(f"line {1 if k == 6 else 4}: closer in {T.band(a, T.closer(a, k, T.fitted))[0]:.4f} before, {got:.4f} with {(b.failed != '').sum()} of {len(b)} cases failed")
    a, b = T.own(before), T.own(now, failed=True)                # line 6
    assert pairs(a) == pairs(b) and (b.failed != "").sum() == 3
    print("line 6 before:   ", T.natural(before)[1])
    print("line 6 with them:", T.natural(now)[1])
    assert T.natural(now)[1].endswith(f"failed {(b.failed != '').sum()}")
    for line in (T.calm, T.restless, T.spread, T.slow, T.whom_uc_helps):                         # the others leave them out
        assert line(now[~lost])[1].split(";")[-1] == line(now)[1].split(";")[-1]
    print("all passed")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
